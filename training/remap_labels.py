"""
Script untuk remap label CarDD (6 kategori) → 3 severity skripsi.

CarDD label index (berdasarkan dataset):
  0: dent
  1: scratch
  2: crack
  3: glass shatter
  4: lamp broken
  5: tire flat

Output severity mapping:
  0: ringan  (scratch)
  1: sedang  (dent, tire flat)
  2: berat   (crack, glass shatter, lamp broken)
"""

import os
from pathlib import Path

# Mapping: CarDD label name → severity index (0=ringan, 1=sedang, 2=berat)
CARDD_TO_SEVERITY = {
    "scratch":       0,  # ringan
    "dent":          1,  # sedang
    "tire flat":     1,  # sedang
    "crack":         2,  # berat
    "glass shatter": 2,  # berat
    "lamp broken":   2,  # berat
}

# Sesuaikan dengan urutan class di CarDD dataset.yaml
CARDD_CLASS_ORDER = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]

# Index mapping: CarDD class index → severity index
INDEX_MAP = {i: CARDD_TO_SEVERITY[name] for i, name in enumerate(CARDD_CLASS_ORDER)}


def remap_label_file(src_path: Path, dst_path: Path) -> None:
    """Remap satu file label YOLO (.txt)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    lines = src_path.read_text().strip().splitlines()
    new_lines = []
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        old_cls = int(parts[0])
        new_cls = INDEX_MAP.get(old_cls, -1)
        if new_cls == -1:
            continue  # skip class yang tidak dikenal
        new_lines.append(f"{new_cls} {' '.join(parts[1:])}")
    dst_path.write_text("\n".join(new_lines))


def remap_dataset(src_dir: str, dst_dir: str) -> None:
    """Remap semua label di dataset."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    label_files = list(src.rglob("*.txt"))
    print(f"Menemukan {len(label_files)} file label...")
    for lf in label_files:
        rel = lf.relative_to(src)
        remap_label_file(lf, dst / rel)
    print(f"Selesai. Output di: {dst}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Remap CarDD labels ke 3 severity")
    parser.add_argument("src", help="Direktori label CarDD asli")
    parser.add_argument("dst", help="Direktori output label yang sudah diremap")
    args = parser.parse_args()
    remap_dataset(args.src, args.dst)
