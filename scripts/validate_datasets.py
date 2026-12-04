"""Verifica integridad, balance y separación de los datos preparados."""

import csv
import json
from collections import Counter

from PIL import Image

from prepare_datasets import CLASSES, ROOT, SIZE, SOURCES, SPLITS, digest


def validate() -> None:
    report = json.loads((ROOT / "reports/dataset_summary.json").read_text())
    with (ROOT / "reports/manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    counts = Counter((r["split"], r["source"], r["label"]) for r in rows)
    hashes = set()
    paths = set()
    for row in rows:
        if row["sha256"] in hashes:
            raise ValueError(f"Imagen duplicada: {row['member']}")
        hashes.add(row["sha256"])
        paths.add(row["output"])
        if row["source"] == "fer2013":
            if (row["original_split"] == "test") != (row["split"] == "test"):
                raise ValueError(f"Se alteró la separación oficial FER: {row['member']}")
        with Image.open(ROOT / row["output"]) as image:
            image.load()
            if image.size != SIZE or image.mode != "RGB" or digest(image) != row["sha256"]:
                raise ValueError(f"Imagen incorrecta: {row['output']}")
    for split in SPLITS:
        for source in SOURCES:
            for label in CLASSES:
                if counts[(split, source, label)] != report["per_source_per_class"][split]:
                    raise ValueError(f"Balance incorrecto: {split}/{source}/{label}")
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / "data/processed").rglob("*.png")}
    if actual != paths or len(rows) != report["total_selected"]:
        raise ValueError("El manifiesto no coincide con las imágenes de salida")
    print(f"Validación correcta: {len(rows):,} imágenes, 5 clases, 2 fuentes, 3 particiones; sin duplicados exactos.")


if __name__ == "__main__":
    validate()
