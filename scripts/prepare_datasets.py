"""Prepara imágenes RGB y particiones balanceadas sin modificar los ZIP originales."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("angry", "fear", "happy", "sad", "surprise")
SOURCES = {"fer2013": "FER-2013.zip", "human_emotions": "Human_Face_Emotions.zip"}
SPLITS = ("train", "val", "test")
LABELS = {"suprise": "surprise", **{name: name for name in CLASSES}}
SIZE = (48, 48)


def decode(data: bytes) -> Image.Image:
    """Mismo formato y resolución de entrada; conserva el color disponible."""
    with Image.open(io.BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).convert("RGB").resize(
            SIZE, Image.Resampling.LANCZOS
        )


def digest(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def partition(rows: list[dict], source: str, rng: random.Random) -> dict:
    """FER conserva test oficial; Human se divide 70/15/15 por clase."""
    result = {}
    for label in CLASSES:
        candidates = sorted(
            (r for r in rows if r["source"] == source and r["label"] == label),
            key=lambda r: r["member"],
        )
        if source == "fer2013":
            train = [r for r in candidates if r["original_split"] == "train"]
            test = [r for r in candidates if r["original_split"] == "test"]
            rng.shuffle(train)
            n_val = int(len(train) * 0.2)
            groups = {"val": train[:n_val], "train": train[n_val:], "test": test}
        else:
            rng.shuffle(candidates)
            n_train = int(len(candidates) * 0.7)
            n_val = int(len(candidates) * 0.15)
            groups = {
                "train": candidates[:n_train],
                "val": candidates[n_train:n_train + n_val],
                "test": candidates[n_train + n_val:],
            }
        for split, group in groups.items():
            result[(split, source, label)] = group
    return result


def prepare(root: Path = ROOT, seed: int = 42) -> dict:
    output = root / "data/processed"
    if output.exists():
        raise FileExistsError(f"La salida ya existe: {output}. Usa otra raíz o renómbrala antes de regenerar.")
    inventory = []
    hashes = defaultdict(list)
    original = Counter()
    with ExitStack() as stack:
        archives = {
            source: stack.enter_context(ZipFile(root / "data/raw" / filename))
            for source, filename in SOURCES.items()
        }
        for source, archive in archives.items():
            for member in sorted(archive.namelist()):
                path = Path(member)
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue
                original_label = path.parent.name.lower()
                label = LABELS.get(original_label, original_label)
                original[(source, label)] += 1
                row = dict(source=source, member=member, label=label,
                           original_split=path.parts[0] if source == "fer2013" else "unsplit",
                           sha256="", status="excluded_class", split="", output="")
                inventory.append(row)
                if label not in CLASSES:
                    continue
                try:
                    image = decode(archive.read(member))
                    row["sha256"] = digest(image)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    row["status"] = "invalid_image"
                    row["error"] = str(error)
                    continue
                row["status"] = "candidate"
                hashes[row["sha256"]].append(row)
            print(f"Leído {source}: {sum(v for (s, _), v in original.items() if s == source):,} imágenes", flush=True)

        unique = []
        for group in hashes.values():
            if len({r["label"] for r in group}) > 1:
                for row in group:
                    row["status"] = "conflicting_labels"
                continue
            # Ante duplicados, priorizar FER test para evitar moverlo a entrenamiento.
            group.sort(key=lambda r: (
                0 if r["source"] == "fer2013" and r["original_split"] == "test"
                else 1 if r["source"] == "fer2013" else 2, r["member"]
            ))
            unique.append(group[0])
            for row in group[1:]:
                row["status"] = "duplicate"

        rng = random.Random(seed)
        buckets = {}
        for source in SOURCES:
            buckets.update(partition(unique, source, rng))
        targets = {
            split: min(len(buckets[(split, source, label)])
                       for source in SOURCES for label in CLASSES)
            for split in SPLITS
        }
        if min(targets.values()) == 0:
            raise ValueError(f"No hay suficientes imágenes para todas las categorías: {targets}")

        output.mkdir(parents=True)
        selected = []
        for (split, source, label), candidates in sorted(buckets.items()):
            rng.shuffle(candidates)
            for index, row in enumerate(candidates):
                row["split"] = split
                row["status"] = "not_selected_balance"
                if index >= targets[split]:
                    continue
                relative = Path(split) / label / f"{source}_{row['sha256']}.png"
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                decode(archives[source].read(row["member"])).save(target)
                row["status"] = "selected"
                row["output"] = (Path("data/processed") / relative).as_posix()
                selected.append(row)

    report_dir = root / "reports"
    report_dir.mkdir(exist_ok=True)
    fields = ["source", "member", "label", "original_split", "sha256", "status", "split", "output", "error"]
    for name, rows in (("inventory.csv", inventory), ("manifest.csv", selected)):
        with (report_dir / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    report = {
        "seed": seed, "classes": list(CLASSES),
        "class_to_index": {label: i for i, label in enumerate(CLASSES)},
        "image_size": list(SIZE), "image_mode": "RGB",
        "original_counts": {source: {label: n for (s, label), n in original.items() if s == source} for source in SOURCES},
        "status_counts": dict(Counter(r["status"] for r in inventory)),
        "per_source_per_class": targets,
        "split_totals": {s: targets[s] * len(CLASSES) * len(SOURCES) for s in SPLITS},
        "total_selected": len(selected),
        "deduplication": "SHA-256 de píxeles RGB 48x48; excluye grupos con etiquetas contradictorias; no detecta similitud ni identidad de personas.",
    }
    (report_dir / "dataset_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "class_to_index.json").write_text(json.dumps(report["class_to_index"], indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root.resolve(), args.seed), indent=2, ensure_ascii=False))
