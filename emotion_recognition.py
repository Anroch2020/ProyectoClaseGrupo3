"""Inferencia reutilizable con el checkpoint entrenado en FaceRecognition.ipynb."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parent
LABELS_ES = {"angry": "Enojo", "fear": "Miedo", "happy": "Felicidad",
             "sad": "Tristeza", "surprise": "Sorpresa"}


class EmotionCNN(nn.Module):
    """EmotionCNN-v1: conservar nombres y dimensiones del notebook entrenado."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in (16, 32, 64):
            layers.extend([
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                nn.MaxPool2d(2), nn.Dropout2d(0.1),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def resolve_checkpoint(checkpoint: str | Path | None = None) -> Path:
    if checkpoint is not None:
        path = Path(checkpoint).expanduser().resolve()
    else:
        index = ROOT / "models/latest.json"
        if not index.is_file():
            raise FileNotFoundError("No existe models/latest.json. Entrena y exporta el modelo en el notebook.")
        path = ROOT / json.loads(index.read_text(encoding="utf-8"))["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el checkpoint: {path}")
    return path


def preprocess_bgr(face: np.ndarray) -> torch.Tensor:
    """BGR uint8 -> RGB PIL LANCZOS 48×48 -> CHW float32 en [-1, 1]."""
    if face.dtype != np.uint8 or face.ndim != 3 or face.shape[2] != 3 or not face.size:
        raise ValueError("Se esperaba una imagen BGR uint8 no vacía con tres canales.")
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb).resize((48, 48), Image.Resampling.LANCZOS)
    array = np.array(image, dtype=np.uint8, copy=True).transpose(2, 0, 1).copy()
    return torch.from_numpy(array).float().div(127.5).sub(1.0)


@dataclass(frozen=True)
class FacePrediction:
    box: tuple[int, int, int, int]
    label: str
    score: float
    probabilities: tuple[float, ...]


class EmotionRecognizer:
    def __init__(self, checkpoint: str | Path | None = None, *, device: str = "cpu", threads: int = 4):
        if threads < 1:
            raise ValueError("threads debe ser positivo.")
        torch.set_num_threads(threads)
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(False)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA no está disponible; usa device='cpu'.")
        self.checkpoint_path = resolve_checkpoint(checkpoint)
        saved = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if saved.get("architecture") != "EmotionCNN-v1":
            raise ValueError("Arquitectura de checkpoint incompatible; se requiere EmotionCNN-v1.")
        mapping = saved["class_to_index"]
        if set(mapping) != set(LABELS_ES) or sorted(mapping.values()) != list(range(5)):
            raise ValueError("El checkpoint no contiene las cinco clases esperadas.")
        preprocessing = saved.get("preprocessing", {})
        if preprocessing != dict(mode="RGB", size=[48, 48], scale=127.5, offset=-1.0):
            raise ValueError("El preprocesamiento del checkpoint no coincide con RGB 48×48 en [-1, 1].")
        self.classes = sorted(mapping, key=mapping.get)
        self.model = EmotionCNN(len(self.classes)).to(self.device)
        self.model.load_state_dict(saved["model_state_dict"], strict=True)
        self.model.eval()
        cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(str(cascade))
        if self.detector.empty():
            raise RuntimeError(f"No se pudo cargar el detector de rostros: {cascade}")

    @torch.inference_mode()
    def predict_faces(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.empty((0, len(self.classes)), dtype=np.float32)
        batch = torch.stack([preprocess_bgr(crop) for crop in crops_bgr]).to(self.device)
        probabilities = self.model(batch).softmax(1).cpu().numpy()
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("El modelo produjo probabilidades no finitas.")
        return probabilities

    def analyze_frame(self, frame_bgr: np.ndarray) -> list[FacePrediction]:
        if frame_bgr.dtype != np.uint8 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or not frame_bgr.size:
            raise ValueError("El frame debe ser BGR uint8 y tener tres canales.")
        # La ecualización se usa sólo para detección; la CNN recibe el color original.
        gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        detected = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        height, width = frame_bgr.shape[:2]
        boxes, crops = [], []
        for x, y, w, h in detected:
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(width, int(x + w)), min(height, int(y + h))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append((x1, y1, x2 - x1, y2 - y1))
            crops.append(frame_bgr[y1:y2, x1:x2])
        probabilities = self.predict_faces(crops)
        return [FacePrediction(box, self.classes[int(p.argmax())], float(p.max()),
                               tuple(float(v) for v in p)) for box, p in zip(boxes, probabilities)]


def annotate_frame(frame: np.ndarray, predictions: list[FacePrediction], *,
                   min_score: float = 0.5, fps: float = 0.0) -> np.ndarray:
    """Devuelve una copia anotada; no modifica los píxeles usados por el modelo."""
    result = frame.copy()
    height, width = result.shape[:2]
    for prediction in predictions:
        x, y, w, h = prediction.box
        uncertain = prediction.score < min_score
        color = (0, 180, 255) if uncertain else (0, 220, 0)
        label = "Incierta" if uncertain else LABELS_ES[prediction.label]
        text = f"{label} | score {prediction.score:.2f}"
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = min(max(30, y - text_height - baseline - 6), max(0, height - text_height - baseline - 8))
        left = min(x, max(0, width - text_width - 8))
        cv2.rectangle(result, (left, top), (left + text_width + 8, top + text_height + baseline + 6), (20, 20, 20), -1)
        cv2.putText(result, text, (left + 4, top + text_height + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    cv2.rectangle(result, (0, 0), (width, 27), (20, 20, 20), -1)
    cv2.putText(result, f"Rostros: {len(predictions)} | FPS: {fps:.1f} | Q / ESC: salir", (8, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if not predictions:
        cv2.putText(result, "Sin rostros detectados", (12, min(55, height - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 1, cv2.LINE_AA)
    return result
