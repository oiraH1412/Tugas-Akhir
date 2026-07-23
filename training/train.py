"""
Script training YOLOv8 dengan dataset CarDD yang sudah diremap.

Cara pakai (v5 — default optimal):
  python train.py --data ../Dataset/dataset.yaml --model m --epochs 200 --batch 16 --device 0

Flag lengkap:
  --model     [n|s|m|l|x]  ukuran model (default: n)
  --epochs    int           jumlah epoch (default: 200)
  --patience  int           early stopping (default: 50)
  --batch     int           batch size (default: 16)
  --lr0       float         learning rate awal (default: 0.001)
  --lrf       float         lr final multiplier (default: 0.1)
  --label-smoothing float   label smoothing (default: 0.1)
  --warmup-epochs int       warmup epochs (default: 5)
  --close-mosaic  int       nonaktifkan mosaic N epoch terakhir (default: 15)
  --mixup     float         mixup probability (default: 0.15)
  --copy-paste float        copy-paste probability (default: 0.1)
  --degrees   float         rotasi max derajat (default: 10.0)
  --flipud    float         vertical flip probability (default: 0.5)
  --weighted               aktifkan weighted sampler (default: off)
"""

import argparse
import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
import ultralytics.data.build as build


# ─── Weighted Sampler ────────────────────────────────────────────────────────

class YOLOWeightedDataset(YOLODataset):
    """Dataset dengan weighted sampling untuk mengatasi class imbalance."""

    def __init__(self, *args, mode="train", **kwargs):
        super().__init__(*args, **kwargs)
        self.train_mode = "train" in self.prefix
        self._count_instances()
        class_weights = np.sum(self.counts) / self.counts
        self.class_weights = np.array(class_weights)
        self.weights = self._calculate_weights()
        self.probabilities = self._calculate_probabilities()

    def _count_instances(self):
        self.counts = np.zeros(len(self.data["names"]), dtype=int)
        for label in self.labels:
            cls = label["cls"].reshape(-1).astype(int)
            for c in cls:
                self.counts[c] += 1
        self.counts = np.where(self.counts == 0, 1, self.counts)

    def _calculate_weights(self):
        weights = []
        for label in self.labels:
            cls = label["cls"].reshape(-1).astype(int)
            if cls.size == 0:
                weights.append(1.0)
            else:
                weights.append(float(np.mean(self.class_weights[cls])))
        return weights

    def _calculate_probabilities(self):
        total = sum(self.weights)
        return [w / total for w in self.weights]

    def __getitem__(self, index):
        if self.train_mode:
            index = np.random.choice(len(self.labels), p=self.probabilities)
        return self.transforms(self.get_image_and_label(index))


# ─── Helper: auto-detect versi berikutnya ────────────────────────────────────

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


# ─── Dataset summary ──────────────────────────────────────────────────────────

def print_dataset_summary(data_yaml: str, params: dict) -> None:
    import yaml
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    base   = Path(cfg.get("path", "."))
    splits = {"train": cfg.get("train", ""), "val": cfg.get("val", ""), "test": cfg.get("test", "")}
    names  = cfg.get("names", [])

    print("\n" + "=" * 62)
    print("RINCIAN DATASET")
    print("=" * 62)

    total_images = 0
    for split, img_rel in splits.items():
        img_dir = base / img_rel
        if not img_dir.exists():
            continue
        n = len(list(img_dir.glob("*.*")))
        total_images += n
        print(f"  {split:6s}: {n:5d} gambar")

    print(f"  {'total':6s}: {total_images:5d} gambar")
    print(f"\n  Kelas: {', '.join(f'{i}={n}' for i, n in enumerate(names))}")

    print("\n" + "=" * 62)
    print("PARAMETER TRAINING")
    print("=" * 62)
    for k, v in params.items():
        print(f"  {k:22s}: {v}")
    print("=" * 62 + "\n")


# ─── Model info writer ────────────────────────────────────────────────────────

def write_model_info(
    version: int,
    dest: Path,
    model_size: str,
    params: dict,
    results,
    start_dt: str,
    elapsed_str: str,
    prev_versions: dict,
    results_dir: Path = None,
    dataset_desc: str = "",
) -> None:
    metrics = results.results_dict if hasattr(results, "results_dict") else {}
    mp  = metrics.get("metrics/precision(B)", 0)
    mr  = metrics.get("metrics/recall(B)", 0)
    m50 = metrics.get("metrics/mAP50(B)", 0)
    m95 = metrics.get("metrics/mAP50-95(B)", 0)

    # Per-class — ultralytics simpan di results.box.maps (list per kelas)
    try:
        maps_per_class = results.box.maps  # [mAP50-95 per kelas]
    except Exception:
        maps_per_class = []

    prev_lines = "\n".join(
        f"  v{v:<3d} (YOLOv8{info['model']}, {info['note']}) : mAP50 = {info['map50']:.3f}"
        for v, info in sorted(prev_versions.items())
    )
    prev_lines += f"\n  v{version:<3d} (YOLOv8{model_size}, sesi ini)          : mAP50 = {m50:.3f}"

    best_marker = ""
    all_maps = [info["map50"] for info in prev_versions.values()] + [m50]
    if m50 == max(all_maps):
        best_marker = "  ← TERBAIK"

    content = f"""================================================================
MODEL INFO v{version} - DETEKSI KERUSAKAN KENDARAAN
================================================================

FILE MODEL   : {dest}
TANGGAL      : {start_dt[:10]}
MULAI        : {start_dt}

ARSITEKTUR
----------
Model       : YOLOv8{model_size}
Input Size  : {params['imgsz']}x{params['imgsz']} piksel

DATASET
-------
{dataset_desc}

PARAMETER TRAINING
------------------
Epochs      : {params['epochs']} (patience={params['patience']})
Batch size  : {params['batch']}
Image size  : {params['imgsz']}x{params['imgsz']}
Optimizer   : Auto (SGD)
LR awal     : {params['lr0']}
LR final    : {params['lrf']}
Warmup epoch: {params['warmup_epochs']}
Close mosaic: {params['close_mosaic']} epoch terakhir
Label smooth: {params['label_smoothing']}
Pretrained  : Ya (COCO)
Device      : CUDA

AUGMENTASI
----------
  mosaic        : 1.0 (default)
  fliplr        : 0.5 (default)
  flipud        : {params['flipud']}
  degrees       : {params['degrees']}
  mixup         : {params['mixup']}
  copy_paste    : {params['copy_paste']}
  hsv_h/s/v    : 0.015 / 0.7 / 0.4 (default)
  weighted_samp : {params['weighted']}

WAKTU TRAINING
--------------
  {elapsed_str}

HASIL VALIDASI (best.pt)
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
    out_dir   = results_dir if results_dir else dest.parent
    info_path = out_dir / f"model_info_v{version}.txt"
    info_path.write_text(content, encoding="utf-8")
    print(f"\nModel info tersimpan di: {info_path}")


# ─── Main training function ───────────────────────────────────────────────────

PREV_VERSIONS = {
    1: {"model": "n", "note": "default aug",                    "map50": 0.636},
    2: {"model": "s", "note": "default aug",                    "map50": 0.621},
    3: {"model": "n", "note": "augmentasi tambahan",            "map50": 0.624},
    4: {"model": "n", "note": "weighted sampler",               "map50": 0.616},
    5: {"model": "m", "note": "aug lengkap, early stop ep 109", "map50": 0.665},
    6: {"model": "s", "note": "weighted sampler + lr rendah",  "map50": 0.632},
}


def train(
    data_yaml: str,
    epochs: int    = 200,
    imgsz: int     = 640,
    batch: int     = 16,
    model_size: str = "n",
    output_dir: str = "../backend/app/ml/weights",
    device: str    = "0",
    patience: int  = 50,
    lr0: float     = 0.001,
    lrf: float     = 0.1,
    label_smoothing: float = 0.1,
    warmup_epochs: int     = 5,
    close_mosaic: int      = 15,
    mixup: float   = 0.15,
    copy_paste: float = 0.1,
    degrees: float = 10.0,
    flipud: float  = 0.5,
    weighted: bool = False,
) -> None:

    params = dict(
        model=model_size, epochs=epochs, imgsz=imgsz, batch=batch, patience=patience,
        lr0=lr0, lrf=lrf, label_smoothing=label_smoothing, warmup_epochs=warmup_epochs,
        close_mosaic=close_mosaic, mixup=mixup, copy_paste=copy_paste,
        degrees=degrees, flipud=flipud, weighted=weighted,
    )
    print_dataset_summary(data_yaml, params)

    # Step 1: setup
    step1_start = time.time()
    if weighted:
        build.YOLODataset = YOLOWeightedDataset
        print("[Step 1] Weighted sampler AKTIF\n")
    else:
        print("[Step 1] Weighted sampler OFF (default)\n")
    model = YOLO(f"yolov8{model_size}.pt")
    print(f"[Step 1 - Persiapan] Selesai dalam {time.time()-step1_start:.1f}s\n")

    # Step 2: training
    step2_start = time.time()
    start_dt    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name="damage_detection",
        patience=patience,
        save=True,
        device=device,
        lr0=lr0,
        lrf=lrf,
        label_smoothing=label_smoothing,
        warmup_epochs=warmup_epochs,
        close_mosaic=close_mosaic,
        mixup=mixup,
        copy_paste=copy_paste,
        degrees=degrees,
        flipud=flipud,
    )

    elapsed = time.time() - step2_start
    elapsed_str = f"{int(elapsed//3600)}j {int((elapsed%3600)//60)}m {int(elapsed%60)}d"
    print(f"\n[Step 2 - Training] Selesai dalam {elapsed_str} (mulai: {start_dt})")

    # Step 3: simpan model + hasil analisis
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        version        = _next_version(output)
        dest_versioned = output / f"damage_yolov8_v{version}.pt"
        dest_latest    = output / "damage_yolov8.pt"
        results_dir    = Path(f"results/v{version}")
        results_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy(best_weights, dest_versioned)
        shutil.copy(best_weights, dest_latest)
        print(f"\nModel tersimpan:")
        print(f"  {dest_versioned}")
        print(f"  {dest_latest}  (alias latest)")

        import yaml as _yaml
        with open(data_yaml) as _f:
            _cfg = _yaml.safe_load(_f)
        _names = _cfg.get("names", [])
        dataset_desc = f"Nama        : CarDD ({len(_names)} kelas" + (", tanpa remap)" if len(_names) > 3 else ", remapped)")
        dataset_desc += "\n" + "\n".join(f"  {i} {n}" for i, n in enumerate(_names))

        write_model_info(version, dest_versioned, model_size, params, results, start_dt, elapsed_str, PREV_VERSIONS, results_dir, dataset_desc)

        # Copy results.csv
        run_csv = Path(results.save_dir) / "results.csv"
        if run_csv.exists():
            shutil.copy(run_csv, results_dir / "results.csv")

        # Generate grafik
        from plot_results import generate_plots
        generate_plots(Path(results.save_dir), results_dir, version)

        print(f"\nSemua hasil di: {results_dir}")
        print(f"Untuk deploy  : update YOLO_MODEL_PATH=app/ml/weights/damage_yolov8_v{version}.pt di .env")
    else:
        print("Training selesai. Cek folder runs/ untuk weights.")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Training YOLOv8 untuk deteksi kerusakan kendaraan")
    p.add_argument("--data",    required=True,  help="Path ke dataset.yaml")
    p.add_argument("--model",   default="n",    choices=["n","s","m","l","x"])
    p.add_argument("--epochs",  type=int,   default=200)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--batch",   type=int,   default=16)
    p.add_argument("--patience",type=int,   default=50)
    p.add_argument("--lr0",     type=float, default=0.001)
    p.add_argument("--lrf",     type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.1, dest="label_smoothing")
    p.add_argument("--warmup-epochs",   type=int,   default=5,   dest="warmup_epochs")
    p.add_argument("--close-mosaic",    type=int,   default=15,  dest="close_mosaic")
    p.add_argument("--mixup",       type=float, default=0.15)
    p.add_argument("--copy-paste",  type=float, default=0.1,  dest="copy_paste")
    p.add_argument("--degrees",     type=float, default=10.0)
    p.add_argument("--flipud",      type=float, default=0.5)
    p.add_argument("--weighted",    action="store_true", default=False)
    p.add_argument("--output", default="../backend/app/ml/weights")
    p.add_argument("--device", default="0")
    args = p.parse_args()

    train(
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_size=args.model,
        output_dir=args.output,
        device=args.device,
        patience=args.patience,
        lr0=args.lr0,
        lrf=args.lrf,
        label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup_epochs,
        close_mosaic=args.close_mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        degrees=args.degrees,
        flipud=args.flipud,
        weighted=args.weighted,
    )
