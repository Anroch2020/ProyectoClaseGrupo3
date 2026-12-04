"""Reconocimiento de expresiones por webcam, ventana local o salida de notebook."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2

from emotion_recognition import EmotionRecognizer, annotate_frame


def run_webcam(*, source: int | str = 0, checkpoint: str | Path | None = None,
               display_mode: str = "window", mirror: bool = True, min_score: float = 0.5,
               width: int = 640, max_frames: int | None = None, max_seconds: float | None = None,
               inference_every: int = 3, recognizer: EmotionRecognizer | None = None) -> dict:
    """Procesa frames sin grabarlos y libera la cámara al salir o interrumpir."""
    if display_mode not in {"window", "notebook", "none"}:
        raise ValueError("display_mode debe ser window, notebook o none.")
    if not 0 <= min_score <= 1 or width < 64:
        raise ValueError("min_score debe estar entre 0 y 1; width debe ser al menos 64.")
    if not isinstance(inference_every, int) or inference_every < 1:
        raise ValueError("inference_every debe ser un entero positivo.")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames debe ser positivo.")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds debe ser positivo.")
    if display_mode == "none" and max_frames is None and max_seconds is None:
        raise ValueError("El modo sin ventana necesita max_frames o max_seconds.")
    if display_mode == "window" and sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError("No hay escritorio gráfico. Usa display_mode='notebook' o --no-display --max-frames 30.")

    recognizer = recognizer or EmotionRecognizer(checkpoint)
    camera = isinstance(source, int) or str(source).startswith("/dev/video")
    capture = cv2.VideoCapture(source)
    window_name = "Reconocimiento de expresiones"
    window_open = False
    frames = total_faces = analyzed_frames = cnn_batches = 0
    predictions = []
    started = time.perf_counter()
    previous_time = started
    smoothed_fps = 0.0
    handle = None
    stop_reason = "limit"
    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"No se pudo abrir la cámara/video {source!r}. Comprueba la conexión, los permisos "
                "y que otra aplicación no la esté usando. Prueba --camera 1 o --camera /dev/video0."
            )
        if camera:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, round(width * 0.75))
        if display_mode == "window":
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            window_open = True
        elif display_mode == "notebook":
            from IPython.display import Image as NotebookImage, display
            handle = display("Esperando imágenes de la cámara...", display_id=True)
        print(f"Modelo: {recognizer.checkpoint_path}\nCámara/video: {source}. "
              "Salir: Q/ESC, cerrar ventana o interrumpir la celda.", flush=True)
        while True:
            if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                break
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                if camera or frames == 0:
                    raise RuntimeError("La cámara/video dejó de entregar imágenes válidas.")
                stop_reason = "end_of_video"
                break
            if frame.shape[1] > width:
                frame = cv2.resize(frame, (width, max(1, round(frame.shape[0] * width / frame.shape[1]))),
                                   interpolation=cv2.INTER_AREA)
            if mirror:
                frame = cv2.flip(frame, 1)
            if frames % inference_every == 0:
                predictions = recognizer.analyze_frame(frame)
                total_faces += len(predictions)
                analyzed_frames += 1
                cnn_batches += bool(predictions)
            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous_time, 1e-9)
            smoothed_fps = instant_fps if frames == 0 else 0.8 * smoothed_fps + 0.2 * instant_fps
            previous_time = now
            frames += 1
            if display_mode != "none":
                annotated = annotate_frame(frame, predictions, min_score=min_score, fps=smoothed_fps)
                if display_mode == "window":
                    cv2.imshow(window_name, annotated)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                        stop_reason = "key"
                        break
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        stop_reason = "window_closed"
                        break
                else:
                    ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not ok:
                        raise RuntimeError("No se pudo codificar el frame para el notebook.")
                    handle.update(NotebookImage(data=encoded.tobytes()))
            if max_frames is not None and frames >= max_frames:
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("Captura interrumpida.", flush=True)
    finally:
        capture.release()
        if handle is not None:
            handle.update("Captura finalizada; cámara liberada.")
        if window_open:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass
    elapsed = time.perf_counter() - started
    return dict(frames=frames, analyzed_frames=analyzed_frames, cnn_batches=cnn_batches,
                face_detections=total_faces, seconds=round(elapsed, 3),
                average_fps=round(frames / max(elapsed, 1e-9), 2), stop_reason=stop_reason)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--camera", default="0", help="Índice de cámara (0, 1...) o /dev/video0.")
    sources.add_argument("--video", type=Path, help="Archivo de video local en lugar de webcam.")
    parser.add_argument("--checkpoint", type=Path, help="Por defecto usa models/latest.json.")
    parser.add_argument("--min-score", type=float, default=0.5, help="Umbral visual de Incierta; softmax sin calibrar.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--inference-every", type=int, default=3, help="Analizar uno de cada N cuadros.")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--no-display", action="store_true", help="Comprobar captura sin abrir ventana.")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    source = str(args.video) if args.video else int(args.camera) if args.camera.isdecimal() else args.camera
    try:
        stats = run_webcam(source=source, checkpoint=args.checkpoint, min_score=args.min_score,
                           width=args.width, inference_every=args.inference_every, mirror=not args.no_mirror,
                           display_mode="none" if args.no_display else "window",
                           max_frames=args.max_frames, max_seconds=args.max_seconds)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
