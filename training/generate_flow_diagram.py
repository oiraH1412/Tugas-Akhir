"""
Generate diagram alur webapp (redesign rapi) dan alur training.
Output: training/results/diagrams/
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

OUT_DIR = Path("results/diagrams")
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_USER    = "#2980b9"
C_FRONT   = "#27ae60"
C_N8N     = "#16a085"
C_BACK    = "#d35400"
C_MODEL   = "#c0392b"
C_DB      = "#8e44ad"
C_EMAIL   = "#2471a3"
C_DATASET = "#e67e22"
C_SCRIPT  = "#2980b9"
C_OUTPUT  = "#1e8449"
C_GRAY    = "#7f8c8d"
C_ARROW   = "#5d6d7e"


def box(ax, x, y, w, h, title, subtitle, color, fontsize=9):
    r = FancyBboxPatch((x - w/2, y - h/2), w, h,
                       boxstyle="round,pad=0.03",
                       facecolor=color, edgecolor="white",
                       linewidth=2, alpha=0.93, zorder=3)
    ax.add_patch(r)
    if subtitle:
        ax.text(x, y + h*0.13, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="white", zorder=4)
        ax.text(x, y - h*0.22, subtitle, ha="center", va="center",
                fontsize=7.2, color="white", alpha=0.88, zorder=4)
    else:
        ax.text(x, y, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="white", zorder=4)


def harrow(ax, x1, x2, y, label="", color=C_ARROW):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=1.6, mutation_scale=13), zorder=2)
    if label:
        mx = (x1 + x2) / 2
        ax.text(mx, y + 0.07, label, ha="center", va="bottom",
                fontsize=7, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                          ec=color, alpha=0.85, lw=0.8), zorder=5)


def varrow(ax, x, y1, y2, label="", color=C_ARROW, side="right"):
    ax.annotate("", xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=1.6, mutation_scale=13), zorder=2)
    if label:
        dx = 0.12 if side == "right" else -0.12
        my = (y1 + y2) / 2
        ax.text(x + dx, my, label, ha="left" if side == "right" else "right",
                va="center", fontsize=7, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                          ec=color, alpha=0.85, lw=0.8), zorder=5)


def divider(ax, y, label, color="#bdc3c7"):
    ax.axhline(y, xmin=0.01, xmax=0.99, color=color,
               linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)
    ax.text(0.18, y + 0.07, label, fontsize=7.5, color=color,
            fontweight="bold", va="bottom")


# ═══════════════════════════════════════════════════════════════════
# DIAGRAM 1 — Web App (swimlane vertikal)
# ═══════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(15, 9))
ax.set_xlim(0, 15); ax.set_ylim(0, 9)
ax.axis("off")
fig.patch.set_facecolor("#f0f3f4")
ax.set_facecolor("#f0f3f4")

# ── Header ──────────────────────────────────────────────────────────
ax.text(7.5, 8.65, "Alur Web App — Deteksi Kerusakan Kendaraan",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#1a252f")
ax.text(7.5, 8.3, "Sistem berbasis microservice: Frontend · n8n · Backend · YOLOv8 · PostgreSQL",
        ha="center", va="center", fontsize=9, color="#566573")

# ── Swimlane headers ─────────────────────────────────────────────────
lane_colors = [C_USER, C_FRONT, C_N8N, C_BACK, C_MODEL, C_DB]
lane_labels = ["Pengguna", "Frontend\n(Streamlit)", "n8n\nWebhook", "Backend\n(FastAPI)", "Model\nYOLOv8", "Database\n(PostgreSQL)"]
lane_x      = [1.2, 3.2, 5.2, 7.5, 10.0, 12.8]
lane_w      = [1.6, 1.8, 1.8, 2.2, 2.2, 2.2]

for x, label, color, w in zip(lane_x, lane_labels, lane_colors, lane_w):
    r = FancyBboxPatch((x - w/2, 7.6), w, 0.55,
                       boxstyle="round,pad=0.02",
                       facecolor=color, edgecolor="white", linewidth=1.5, zorder=3)
    ax.add_patch(r)
    ax.text(x, 7.875, label, ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="white", zorder=4)

# ── Swimlane vertical lines ──────────────────────────────────────────
for x in [2.1, 4.1, 6.1, 8.6, 11.1]:
    ax.axvline(x, ymin=0.01, ymax=0.83, color="#d5d8dc",
               linewidth=0.8, linestyle="-", alpha=0.7, zorder=1)

# ── FLOW ①: Upload & Deteksi ────────────────────────────────────────
divider(ax, 7.35, "① Upload & Deteksi")

box(ax, 1.2, 6.7, 1.5, 0.6, "Upload Gambar", "atau Video", C_USER)
box(ax, 3.2, 6.7, 1.7, 0.6, "Encode Base64", "kirim ke n8n", C_FRONT)
box(ax, 5.2, 6.7, 1.7, 0.6, "Webhook", "/damage-detection", C_N8N)
box(ax, 7.5, 6.7, 2.0, 0.6, "POST /inference", "terima JSON+base64", C_BACK)
box(ax, 10.0, 6.7, 2.0, 0.6, "Prediksi", "YOLOv8 inference", C_MODEL)

harrow(ax, 1.95, 2.3, 6.7, "upload")
harrow(ax, 4.1, 4.3, 6.7, "JSON+b64")
harrow(ax, 6.1, 6.5, 6.7, "forward")
harrow(ax, 8.5, 9.0, 6.7, "predict(img)")

# ── FLOW ②: Simpan & Kembalikan ─────────────────────────────────────
divider(ax, 6.15, "② Simpan & Kembalikan Hasil")

box(ax, 10.0, 5.55, 2.0, 0.6, "Hasil Deteksi", "bbox · kelas · conf", C_MODEL)
box(ax, 12.8, 5.55, 2.0, 0.6, "Simpan History", "tabel inference_history", C_DB)
box(ax, 7.5,  5.55, 2.0, 0.6, "Response JSON", "detections[]", C_BACK)
box(ax, 3.2,  5.55, 1.7, 0.6, "Tampilkan Hasil", "gambar + anotasi", C_FRONT)

varrow(ax, 10.0, 6.4, 5.85, "hasil", C_MODEL)
harrow(ax, 11.0, 11.8, 5.55, "simpan")
harrow(ax, 9.0, 8.5, 5.55, "return JSON")
harrow(ax, 6.5, 6.1, 5.55, "")
harrow(ax, 4.1, 2.85, 5.55, "render")

# ── FLOW ③: Kirim Email ──────────────────────────────────────────────
divider(ax, 5.05, "③ Kirim Laporan via Email")

box(ax, 1.2,  4.4, 1.5, 0.6, "Klik Kirim", "Email trigger", C_USER)
box(ax, 3.2,  4.4, 1.7, 0.6, "POST /email/send", "request ke backend", C_FRONT)
box(ax, 7.5,  4.4, 2.0, 0.6, "Email Service", "build HTML + embed img", C_BACK)
box(ax, 12.8, 4.4, 2.0, 0.6, "GET /history/", "ambil data riwayat", C_DB)
box(ax, 10.0, 4.4, 2.0, 0.6, "Kirim Email", "smtplib → Gmail", C_EMAIL)

harrow(ax, 1.95, 2.3, 4.4, "klik")
harrow(ax, 4.1, 6.5, 4.4, "")
harrow(ax, 11.8, 11.0, 4.4, "data history")
harrow(ax, 9.0, 8.5, 4.4, "")
varrow(ax, 10.0, 5.25, 4.7, "", C_EMAIL)

# Email output
box(ax, 1.2, 3.3, 1.5, 0.6, "Email Diterima", "laporan kerusakan", C_EMAIL)
ax.annotate("", xy=(1.2, 3.6), xytext=(1.2, 4.1),
            arrowprops=dict(arrowstyle="-|>", color=C_EMAIL, lw=1.6,
                            mutation_scale=13), zorder=2)
ax.text(1.45, 3.85, "terkirim", fontsize=7, color=C_EMAIL,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=C_EMAIL,
                  alpha=0.85, lw=0.8), zorder=5)

# ── FLOW ④: Lihat History ────────────────────────────────────────────
divider(ax, 3.0, "④ Tab History")

box(ax, 1.2,  2.3, 1.5, 0.6, "Buka Tab", "History", C_USER)
box(ax, 3.2,  2.3, 1.7, 0.6, "GET /history/", "request list", C_FRONT)
box(ax, 7.5,  2.3, 2.0, 0.6, "GET /history/", "query DB", C_BACK)
box(ax, 12.8, 2.3, 2.0, 0.6, "Query", "inference_history", C_DB)

harrow(ax, 1.95, 2.3, 2.3, "")
harrow(ax, 4.1, 6.5, 2.3, "")
harrow(ax, 11.8, 8.5, 2.3, "hasil query")
harrow(ax, 6.5, 4.1, 2.05, "tampilkan list")

# ── Legend ──────────────────────────────────────────────────────────
legend_items = [
    (C_USER,  "Pengguna"),
    (C_FRONT, "Frontend"),
    (C_N8N,   "n8n"),
    (C_BACK,  "Backend"),
    (C_MODEL, "YOLOv8"),
    (C_DB,    "Database"),
    (C_EMAIL, "Email"),
]
for i, (color, label) in enumerate(legend_items):
    rx = 0.3 + i * 2.15
    r = FancyBboxPatch((rx, 0.15), 0.35, 0.35,
                       boxstyle="round,pad=0.02",
                       facecolor=color, edgecolor="white", linewidth=1, zorder=3)
    ax.add_patch(r)
    ax.text(rx + 0.45, 0.33, label, va="center", fontsize=7.5, color="#2c3e50")

plt.tight_layout(pad=0.5)
out1 = OUT_DIR / "alur_webapp.png"
plt.savefig(out1, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Diagram webapp: {out1}")


# ═══════════════════════════════════════════════════════════════════
# DIAGRAM 2 — Training (tidak berubah, sudah bagus)
# ═══════════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(14, 5.5))
ax2.set_xlim(0, 14); ax2.set_ylim(0, 5.5)
ax2.axis("off")
fig2.patch.set_facecolor("#f0f3f4")
ax2.set_facecolor("#f0f3f4")

ax2.text(7.0, 5.15, "Alur Training Model YOLOv8 — Deteksi Kerusakan Kendaraan",
         ha="center", fontsize=13, fontweight="bold", color="#1a252f")
ax2.text(7.0, 4.75, "Dari dataset mentah hingga model siap deploy",
         ha="center", fontsize=9, color="#566573")

nodes = [
    (1.3,  3.0, "Dataset CarDD",   C_DATASET, "Kaggle · 6 kelas · ~4000 img"),
    (3.5,  3.0, "remap_labels.py", C_SCRIPT,  "6 kelas → 3 tingkat keparahan"),
    (5.9,  3.0, "train.py",        C_SCRIPT,  "YOLOv8 + augmentasi + CUDA"),
    (8.3,  3.0, "best.pt",         C_MODEL,   "Bobot epoch terbaik"),
    (10.7, 3.0, "save_model.py",   C_SCRIPT,  "Versioning + model_info"),
    (13.0, 3.0, "Backend",         C_OUTPUT,  "weights/damage_yolov8_vX.pt"),
]

BW, BH = 2.0, 0.85
for i, (x, y, title, color, sub) in enumerate(nodes):
    r = FancyBboxPatch((x - BW/2, y - BH/2), BW, BH,
                       boxstyle="round,pad=0.04",
                       facecolor=color, edgecolor="white", linewidth=2, zorder=3)
    ax2.add_patch(r)
    ax2.text(x, y + 0.12, title, ha="center", va="center",
             fontsize=9, fontweight="bold", color="white", zorder=4)
    ax2.text(x, y - 0.17, sub, ha="center", va="center",
             fontsize=7.2, color="white", alpha=0.88, zorder=4)
    step = ["①","②","③","④","⑤","⑥"][i]
    ax2.text(x, y + BH/2 + 0.12, step, ha="center", fontsize=11,
             color=color, fontweight="bold")

for i in range(len(nodes) - 1):
    x1 = nodes[i][0] + BW/2 + 0.05
    x2 = nodes[i+1][0] - BW/2 - 0.05
    ax2.annotate("", xy=(x2, 3.0), xytext=(x1, 3.0),
                 arrowprops=dict(arrowstyle="-|>", color=C_ARROW,
                                 lw=1.8, mutation_scale=14), zorder=2)

# Side: Kaggle source
r = FancyBboxPatch((0.3, 4.0), 2.0, 0.55,
                   boxstyle="round,pad=0.03",
                   facecolor=C_GRAY, edgecolor="white", linewidth=1.5, zorder=3)
ax2.add_patch(r)
ax2.text(1.3, 4.275, "Download dari Kaggle", ha="center", va="center",
         fontsize=8, fontweight="bold", color="white", zorder=4)
ax2.annotate("", xy=(1.3, 3.43), xytext=(1.3, 4.0),
             arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=1.5,
                             mutation_scale=12), zorder=2)

# Side outputs dari train.py
r2 = FancyBboxPatch((4.9, 1.1), 2.0, 0.65,
                    boxstyle="round,pad=0.03",
                    facecolor=C_OUTPUT, edgecolor="white", linewidth=1.5, zorder=3)
ax2.add_patch(r2)
ax2.text(5.9, 1.425, "results/vX/", ha="center", va="center",
         fontsize=8.5, fontweight="bold", color="white", zorder=4)
ax2.text(5.9, 1.175, "model_info · analysis.png · results.csv",
         ha="center", va="center", fontsize=7, color="white", alpha=0.88, zorder=4)
ax2.annotate("", xy=(5.9, 1.75), xytext=(5.9, 2.58),
             arrowprops=dict(arrowstyle="-|>", color=C_OUTPUT, lw=1.5,
                             mutation_scale=12), zorder=2)
ax2.text(6.1, 2.15, "auto-save", fontsize=7, color=C_OUTPUT,
         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=C_OUTPUT,
                   alpha=0.85, lw=0.8))

# Side: plot_results
r3 = FancyBboxPatch((7.3, 1.1), 2.0, 0.65,
                    boxstyle="round,pad=0.03",
                    facecolor=C_SCRIPT, edgecolor="white", linewidth=1.5, zorder=3)
ax2.add_patch(r3)
ax2.text(8.3, 1.425, "plot_results.py", ha="center", va="center",
         fontsize=8.5, fontweight="bold", color="white", zorder=4)
ax2.text(8.3, 1.175, "9-panel grafik analisis training",
         ha="center", va="center", fontsize=7, color="white", alpha=0.88, zorder=4)
ax2.annotate("", xy=(8.3, 1.75), xytext=(8.3, 2.58),
             arrowprops=dict(arrowstyle="-|>", color=C_SCRIPT, lw=1.5,
                             mutation_scale=12), zorder=2)
ax2.text(8.5, 2.15, "results.csv", fontsize=7, color=C_SCRIPT,
         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=C_SCRIPT,
                   alpha=0.85, lw=0.8))

plt.tight_layout(pad=0.5)
out2 = OUT_DIR / "alur_training.png"
plt.savefig(out2, dpi=160, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.close()
print(f"Diagram training: {out2}")
print(f"\nSelesai! Semua diagram di: {OUT_DIR}")
