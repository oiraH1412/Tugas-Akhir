"""
Jalankan Step 3 manual setelah training dihentikan lebih awal (Ctrl+C).

Cara pakai:
  python save_model.py
  python save_model.py --run runs/detect/damage_detection-12  # tentukan folder run manual
"""

import argparse
import shutil
from pathlib import Path
from datetime import datetime


PREV_VERSIONS = {
    1: {"model": "n", "note": "default aug",         "map50": 0.636},
    2: {"model": "s", "note": "default aug",         "map50": 0.621},
    3: {"model": "n", "note": "augmentasi tambahan", "map50": 0.624},
    4: {"model": "n", "note": "weighted sampler",    "map50": 0.616},
}

OUTPUT_DIR = Path("../backend/app/ml/weights")


def _next_version(output_dir: Path) -> int:
    existing = list(output_dir.glob("damage_yolov8_v*.pt"))
    if not existing:
        return 1
    nums = []
    for p in existing:
        try:
            nums.append(int(p.stem.split("_v")[-1]))
        except ValueError:
            pass
    return max(nums) + 1 if nums else 1


def _latest_run() -> Path:
    runs = sorted(
        Path("../runs/detect").glob("damage_detection*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not runs:
        raise FileNotFoundError("Tidak ada folder run di runs/detect/")
    return runs[0]


def _read_best_metrics(run_dir: Path) -> dict:
    csv = run_dir / "results.csv"
    if not csv.exists():
        return {}
    import csv as csv_mod
    rows = []
    with open(csv) as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        return {}
    # Ambil baris dengan mAP50 tertinggi
    best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50(B)", 0) or 0))
    return {
        "precision": float(best_row.get("metrics/precision(B)", 0) or 0),
        "recall":    float(best_row.get("metrics/recall(B)", 0) or 0),
        "map50":     float(best_row.get("metrics/mAP50(B)", 0) or 0),
        "map50_95":  float(best_row.get("metrics/mAP50-95(B)", 0) or 0),
        "epoch":     best_row.get("epoch", "?").strip(),
    }


def save(run_dir: Path) -> None:
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        print(f"ERROR: best.pt tidak ditemukan di {run_dir}/weights/")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    version = _next_version(OUTPUT_DIR)
    dest_versioned = OUTPUT_DIR / f"damage_yolov8_v{version}.pt"
    dest_latest    = OUTPUT_DIR / "damage_yolov8.pt"

    results_dir = Path(f"results/v{version}")
    results_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy(best_weights, dest_versioned)
    shutil.copy(best_weights, dest_latest)
    print(f"\nModel tersimpan:")
    print(f"  {dest_versioned}")
    print(f"  {dest_latest}  (alias latest)")

    m = _read_best_metrics(run_dir)
    mp   = m.get("precision", 0)
    mr   = m.get("recall", 0)
    m50  = m.get("map50", 0)
    m95  = m.get("map50_95", 0)
    epoch = m.get("epoch", "?")

    prev_lines = "\n".join(
        f"  v{v:<3d} (YOLOv8{info['model']}, {info['note']}) : mAP50 = {info['map50']:.3f}"
        for v, info in sorted(PREV_VERSIONS.items())
    )
    all_maps = [info["map50"] for info in PREV_VERSIONS.values()] + [m50]
    best_marker = "  ← TERBAIK" if m50 == max(all_maps) else ""
    prev_lines += f"\n  v{version:<3d} (YOLOv8m, early stop ep {epoch})     : mAP50 = {m50:.3f}{best_marker}"

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content = f"""================================================================
MODEL INFO v{version} - DETEKSI KERUSAKAN KENDARAAN
================================================================

FILE MODEL   : {dest_versioned}
TANGGAL      : {now[:10]}
CATATAN      : Training dihentikan lebih awal (early stop manual)
Run folder   : {run_dir}

ARSITEKTUR
----------
Model       : YOLOv8m
Input Size  : 640x640 piksel

DATASET
-------
Nama        : CarDD (remapped ke 3 kelas)
  Ringan (0) : scratch
  Sedang (1) : dent, tire flat
  Berat  (2) : crack, glass shatter, lamp broken

HASIL VALIDASI (best.pt — epoch terbaik: {epoch})
------------------------
  Precision : {mp:.3f}
  Recall    : {mr:.3f}
  mAP50     : {m50:.3f}{best_marker}
  mAP50-95  : {m95:.3f}

PERBANDINGAN VERSI
------------------
{prev_lines}

================================================================
"""
    info_path = results_dir / f"model_info_v{version}.txt"
    info_path.write_text(content, encoding="utf-8")
    print(f"Model info tersimpan di: {info_path}")

    # Copy results.csv
    csv_src = run_dir / "results.csv"
    if csv_src.exists():
        shutil.copy(csv_src, results_dir / "results.csv")

    # Generate grafik
    from plot_results import generate_plots
    generate_plots(run_dir, results_dir, version)

    print(f"\nSemua hasil di: {results_dir}")
    print(f"Untuk deploy  : update YOLO_MODEL_PATH=app/ml/weights/damage_yolov8_v{version}.pt di .env")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="Path folder run (default: run terbaru)")
    args = p.parse_args()

    run_dir = Path(args.run) if args.run else _latest_run()
    print(f"Menggunakan run: {run_dir}")
    save(run_dir)
