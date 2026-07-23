"""
Generate grafik analisis training dari results.csv.

Cara pakai standalone:
  python plot_results.py
  python plot_results.py --run ../runs/detect/damage_detection-12 --out ../training/results/v5
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive, aman untuk background
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BEST_COLOR  = "#e74c3c"
TRAIN_COLOR = "#3498db"
VAL_COLOR   = "#2ecc71"


def _latest_run() -> Path:
    runs = sorted(
        Path("../runs/detect").glob("damage_detection*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not runs:
        raise FileNotFoundError("Tidak ada folder run di runs/detect/")
    return runs[0]


def generate_plots(run_dir: Path, out_dir: Path, version: int) -> Path:
    """Generate grafik analisis dan simpan ke out_dir. Return path file grafik."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        print(f"WARN: results.csv tidak ditemukan di {run_dir}, skip grafik.")
        return None

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Fitness checkpoint asli YOLOv8 (bukan cuma mAP50 tertinggi): lihat
    # ultralytics/utils/metrics.py fitness() = 0.1*mAP50 + 0.9*mAP50-95.
    fitness = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]
    best_idx = fitness.idxmax()
    best_ep  = df.loc[best_idx, "epoch"]
    best_map = df.loc[best_idx, "metrics/mAP50(B)"]

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        f"Analisis Training v{version} — YOLOv8  |  Best epoch: {int(best_ep)}  |  mAP50: {best_map:.3f}",
        fontsize=14, fontweight="bold"
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    def vline(ax):
        ax.axvline(best_ep, color=BEST_COLOR, linestyle="--", linewidth=1.2, alpha=0.7, label=f"Best ep {int(best_ep)}")

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(df["epoch"], df["train/box_loss"], color=TRAIN_COLOR, label="Train")
    ax.plot(df["epoch"], df["val/box_loss"],   color=VAL_COLOR,   label="Val")
    vline(ax); ax.set_title("Box Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(df["epoch"], df["train/cls_loss"], color=TRAIN_COLOR, label="Train")
    ax.plot(df["epoch"], df["val/cls_loss"],   color=VAL_COLOR,   label="Val")
    vline(ax); ax.set_title("Class Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(df["epoch"], df["train/dfl_loss"], color=TRAIN_COLOR, label="Train")
    ax.plot(df["epoch"], df["val/dfl_loss"],   color=VAL_COLOR,   label="Val")
    vline(ax); ax.set_title("DFL Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(df["epoch"], df["metrics/precision(B)"], color=TRAIN_COLOR, label="Precision")
    ax.plot(df["epoch"], df["metrics/recall(B)"],    color=VAL_COLOR,   label="Recall")
    vline(ax); ax.set_title("Precision & Recall"); ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(df["epoch"], df["metrics/mAP50(B)"], color="#9b59b6", linewidth=2)
    vline(ax); ax.set_title("mAP50"); ax.set_xlabel("Epoch"); ax.set_ylim(0, 1)
    ax.annotate(f"{best_map:.3f}",
                xy=(best_ep, best_map),
                xytext=(best_ep + 3, best_map - 0.05),
                arrowprops=dict(arrowstyle="->", color=BEST_COLOR),
                color=BEST_COLOR, fontsize=9)

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], color="#e67e22", linewidth=2)
    vline(ax); ax.set_title("mAP50-95"); ax.set_xlabel("Epoch"); ax.set_ylim(0, 1)

    total_train = df["train/box_loss"] + df["train/cls_loss"] + df["train/dfl_loss"]
    total_val   = df["val/box_loss"]   + df["val/cls_loss"]   + df["val/dfl_loss"]

    ax = fig.add_subplot(gs[2, 0])
    ax.plot(df["epoch"], total_train, color=TRAIN_COLOR, label="Train")
    ax.plot(df["epoch"], total_val,   color=VAL_COLOR,   label="Val")
    vline(ax); ax.set_title("Total Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(df["epoch"], df["lr/pg0"], color=TRAIN_COLOR)
    ax.set_title("Learning Rate"); ax.set_xlabel("Epoch")
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    ax = fig.add_subplot(gs[2, 2])
    gap = total_val - total_train
    ax.plot(df["epoch"], gap, color="#e74c3c")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    vline(ax); ax.set_title("Overfitting Gap\n(Val Loss − Train Loss)"); ax.set_xlabel("Epoch")

    out_path = out_dir / f"analysis_v{version}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik tersimpan di: {out_path}")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",     default=None, help="Path folder run (default: terbaru)")
    p.add_argument("--out",     default=None, help="Folder output grafik (default: training/results/vX)")
    p.add_argument("--version", type=int, default=None, help="Nomor versi (default: auto dari folder run)")
    args = p.parse_args()

    run_dir = Path(args.run) if args.run else _latest_run()
    print(f"Menggunakan run: {run_dir}")

    # Auto-detect version dari nama folder jika tidak di-set
    version = args.version
    if version is None:
        results_base = Path("results")
        existing = [int(d.name[1:]) for d in results_base.glob("v*") if d.name[1:].isdigit()] if results_base.exists() else []
        version = max(existing) if existing else 1

    out_dir = Path(args.out) if args.out else Path(f"results/v{version}")
    out_dir.mkdir(parents=True, exist_ok=True)

    generate_plots(run_dir, out_dir, version)
