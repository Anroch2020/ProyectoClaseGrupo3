import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_datasets import CLASSES, SOURCES, prepare


class PreparationTests(unittest.TestCase):
    def fixture(self, root):
        (root / "data/raw").mkdir(parents=True)
        number = 0
        samples = {}
        for source, filename in SOURCES.items():
            with ZipFile(root / "data/raw" / filename, "w") as archive:
                for label in (*CLASSES, "neutral", "disgust"):
                    if source == "human_emotions" and label in {"neutral", "disgust"}:
                        continue
                    for split in (("train", "test") if source == "fer2013" else ("Data",)):
                        for i in range(20):
                            number += 1
                            image = Image.new("RGB", (48, 48), (number % 256, number // 256, 100))
                            buffer = io.BytesIO()
                            image.save(buffer, format="PNG")
                            category = "Suprise" if source == "human_emotions" and label == "surprise" else label
                            archive.writestr(f"{split}/{category}/{i}.png", buffer.getvalue())
                            samples[(source, split, label, i)] = buffer.getvalue()
                if source == "human_emotions":
                    # Duplica una imagen oficial de test de FER dentro de Human.
                    archive.writestr("Data/angry/duplicate.png", samples[("fer2013", "test", "angry", 0)])
                    # Dos etiquetas distintas con los mismos píxeles se excluyen.
                    conflict = samples[("human_emotions", "Data", "happy", 0)]
                    archive.writestr("Data/sad/conflict.png", conflict)
                    archive.writestr("Data/angry/broken.png", b"invalid")

    def test_balance_duplicates_conflicts_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            roots = [Path(first), Path(second)]
            for root in roots:
                self.fixture(root)
                report = prepare(root)
                self.assertEqual(report["status_counts"]["duplicate"], 1)
                self.assertEqual(report["status_counts"]["conflicting_labels"], 2)
                self.assertEqual(report["status_counts"]["invalid_image"], 1)
                self.assertEqual(report["status_counts"]["excluded_class"], 80)
                self.assertEqual(report["split_totals"], {"train": 130, "val": 20, "test": 30})
                self.assertEqual(json.loads((root / "data/processed/class_to_index.json").read_text())["surprise"], 4)
                with self.assertRaises(FileExistsError):
                    prepare(root)
            self.assertEqual((roots[0] / "reports/manifest.csv").read_bytes(),
                             (roots[1] / "reports/manifest.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
