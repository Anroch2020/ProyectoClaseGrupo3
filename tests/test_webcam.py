import csv
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from emotion_recognition import EmotionRecognizer, ROOT, annotate_frame, preprocess_bgr
from webcam import run_webcam


class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recognizer = EmotionRecognizer()

    def test_matches_predictions_exported_by_training_notebook(self):
        # Detecta errores de arquitectura, orden de clases, RGB/BGR y escalado.
        import json
        latest = json.loads((ROOT / "models/latest.json").read_text())
        with (ROOT / latest["reports"] / "test_predictions.csv").open() as file:
            selected = {}
            for row in csv.DictReader(file):
                selected.setdefault(row["label"], row)
                if len(selected) == 5:
                    break
        self.assertEqual(len(selected), 5)
        rows = list(selected.values())
        crops = [cv2.imread(str(ROOT / row["output"])) for row in rows]
        actual = self.recognizer.predict_faces(crops)
        expected = np.array([[float(row[f"prob_{label}"]) for label in self.recognizer.classes]
                             for row in rows])
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    def test_rgb_channels_and_normalization(self):
        frame = np.full((72, 53, 3), (0, 128, 255), dtype=np.uint8)
        tensor = preprocess_bgr(frame).numpy()
        self.assertEqual(tensor.shape, (3, 48, 48))
        np.testing.assert_allclose(tensor[:, 0, 0], [1.0, 128 / 127.5 - 1, -1.0], atol=1e-6)
        for invalid in [np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((48, 48), dtype=np.uint8),
                        np.zeros((48, 48, 3), dtype=np.float32)]:
            with self.assertRaises(ValueError):
                preprocess_bgr(invalid)

    def test_no_faces_and_multiple_faces_with_clipped_boxes(self):
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        detector = Mock()
        with patch.object(self.recognizer, "detector", detector):
            detector.detectMultiScale.return_value = []
            self.assertEqual(self.recognizer.analyze_frame(frame), [])
            detector.detectMultiScale.return_value = [(-5, -10, 60, 70), (90, 70, 60, 60)]
            faces = self.recognizer.analyze_frame(frame)
        self.assertEqual([p.box for p in faces], [(0, 0, 55, 60), (90, 70, 30, 30)])
        self.assertEqual(len(faces), 2)
        for prediction in faces:
            self.assertAlmostEqual(sum(prediction.probabilities), 1.0, places=5)
        drawn = annotate_frame(frame, faces)
        self.assertFalse(np.array_equal(frame, drawn))
        self.assertFalse(frame.any(), "La anotación no debe modificar el frame original.")


class CaptureLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.capture = Mock()
        self.capture.isOpened.return_value = True
        self.frame = np.zeros((100, 160, 3), dtype=np.uint8)
        self.recognizer = Mock(checkpoint_path=Path("test.pt"))
        self.recognizer.analyze_frame.return_value = []

    def test_release_on_success_and_frame_limit(self):
        self.capture.read.return_value = (True, self.frame)
        with patch("webcam.cv2.VideoCapture", return_value=self.capture):
            stats = run_webcam(recognizer=self.recognizer, display_mode="none", max_frames=3)
        self.assertEqual(stats["frames"], 3)
        self.assertEqual(self.capture.read.call_count, 3)
        self.capture.release.assert_called_once()

    def test_release_on_camera_or_inference_failure(self):
        for opened in [False, True]:
            with self.subTest(opened=opened):
                self.capture.reset_mock()
                self.capture.isOpened.return_value = opened
                self.capture.read.return_value = (True, self.frame)
                self.recognizer.analyze_frame.side_effect = RuntimeError("falló la inferencia")
                with patch("webcam.cv2.VideoCapture", return_value=self.capture):
                    with self.assertRaises(RuntimeError):
                        run_webcam(recognizer=self.recognizer, display_mode="none", max_frames=1)
                self.capture.release.assert_called_once()

    def test_video_end_and_disconnect_are_distinct(self):
        for source in ["test.avi", 0, "/dev/video0"]:
            self.capture.reset_mock()
            self.capture.read.side_effect = [(True, self.frame), (False, None)]
            with patch("webcam.cv2.VideoCapture", return_value=self.capture):
                if source == "test.avi":
                    stats = run_webcam(source=source, recognizer=self.recognizer,
                                       display_mode="none", max_frames=10)
                    self.assertEqual(stats["stop_reason"], "end_of_video")
                else:
                    with self.assertRaises(RuntimeError):
                        run_webcam(source=source, recognizer=self.recognizer,
                                   display_mode="none", max_frames=10)
            self.capture.release.assert_called_once()

    def test_release_when_interrupted(self):
        self.capture.read.side_effect = KeyboardInterrupt
        with patch("webcam.cv2.VideoCapture", return_value=self.capture):
            stats = run_webcam(recognizer=self.recognizer, display_mode="none", max_frames=1)
        self.assertEqual(stats["stop_reason"], "interrupted")
        self.capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
