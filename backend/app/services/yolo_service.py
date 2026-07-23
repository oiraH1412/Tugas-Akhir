import base64
import os
from io import BytesIO
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.schemas.damage import BoundingBox, DamageFinding

IOU_DEDUP_THRESHOLD = float(os.getenv("VIDEO_SEGMENT_IOU_THRESHOLD", "0.45"))

# Mapping label CarDD → severity skripsi. Keterangan mengikuti definisi
# tingkat keparahan yang sudah dituliskan sendiri di Bab 2 SkripsiV6 (dampak
# perbaikan yang dibutuhkan), bukan istilah baru.
SEVERITY_MAP: dict[str, tuple[str, str]] = {
    # 6-class CarDD original
    "scratch":       ("ringan", "Cukup pengecatan ulang, tanpa ganti komponen"),
    "dent":          ("sedang", "Perlu penanganan mekanis — panel beating atau ganti ban"),
    "crack":         ("berat",  "Memerlukan penggantian panel/komponen secara penuh"),
    "glass shatter": ("berat",  "Memerlukan penggantian panel/komponen secara penuh"),
    "lamp broken":   ("berat",  "Memerlukan penggantian panel/komponen secara penuh"),
    "tire flat":     ("sedang", "Perlu penanganan mekanis — panel beating atau ganti ban"),
    # 3-class remapped (model v4/v5 — label IS the severity)
    "ringan":        ("ringan", "Cukup pengecatan ulang, tanpa ganti komponen"),
    "sedang":        ("sedang", "Perlu penanganan mekanis — panel beating atau ganti ban"),
    "berat":         ("berat",  "Memerlukan penggantian panel/komponen secara penuh"),
}

# Model v5 hanya mengklasifikasikan 3 tingkat keparahan, bukan jenis kerusakan
# spesifik — info jenis asli (mis. penyok vs ban kempes, keduanya "sedang")
# sudah hilang di level model, tidak bisa dibedakan lagi. Kategori di bawah
# SENGAJA menyebut semua kemungkinan asal (dipisah "/"), bukan memilih satu
# nama seolah itu hasil identifikasi pasti. Dipakai sebagai fallback untuk
# model 3-kelas lama (v1-v6); model 6-kelas (v7+) pakai DAMAGE_TYPE_LABEL.
DAMAGE_CATEGORY_MAP: dict[str, str] = {
    "ringan": "Goresan Cat",
    "sedang": "Penyok / Ban Kempes",
    "berat":  "Kerusakan Struktural",
}

# Model v7+ mendeteksi 6 jenis kerusakan asli CarDD (bukan hasil remap) —
# nama spesifik ditampilkan langsung, severity tetap diturunkan dari SEVERITY_MAP.
DAMAGE_TYPE_LABEL: dict[str, str] = {
    "scratch":       "Goresan",
    "dent":          "Penyok",
    "crack":         "Retak",
    "glass shatter": "Kaca Pecah",
    "lamp broken":   "Lampu Pecah",
    "tire flat":     "Ban Kempes",
}

_model: YOLO | None = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        model_path = os.getenv("YOLO_MODEL_PATH", "app/ml/weights/yolov8n.pt")
        _model = YOLO(model_path)
    return _model


def _map_severity(label: str) -> tuple[str, str]:
    label_lower = label.lower()
    for key, value in SEVERITY_MAP.items():
        if key in label_lower:
            return value
    # Default: tidak diketahui → ringan
    return ("ringan", "Kerusakan minor")


def _iou(box1: BoundingBox, box2: BoundingBox) -> float:
    x1_min, y1_min = box1.x, box1.y
    x1_max, y1_max = box1.x + box1.width, box1.y + box1.height
    x2_min, y2_min = box2.x, box2.y
    x2_max, y2_max = box2.x + box2.width, box2.y + box2.height
    inter_w = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
    inter_h = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
    inter_area = inter_w * inter_h
    area1 = max(0.0, box1.width) * max(0.0, box1.height)
    area2 = max(0.0, box2.width) * max(0.0, box2.height)
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def _dedup_by_type(findings: list[DamageFinding]) -> list[DamageFinding]:
    """Per damage_type, ambil finding dengan confidence tertinggi (dedup DALAM 1 frame/segmen)."""
    seen: dict[str, DamageFinding] = {}
    for f in findings:
        if f.damage_type not in seen or f.confidence > seen[f.damage_type].confidence:
            seen[f.damage_type] = f
    return list(seen.values())


def _annotate_image(image_np: np.ndarray, findings: list[DamageFinding]) -> str:
    """Gambar bounding box pada image, return base64."""
    img = image_np.copy()
    color_map = {
        "ringan": (0, 255, 0),    # hijau
        "sedang": (0, 165, 255),  # oranye
        "berat":  (0, 0, 255),    # merah
    }

    for f in findings:
        bb = f.bbox
        x1 = int(bb.x)
        y1 = int(bb.y)
        x2 = int(bb.x + bb.width)
        y2 = int(bb.y + bb.height)
        color = color_map.get(f.severity, (255, 255, 255))

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label_text = f"{f.damage_type} [{f.severity}] {f.confidence:.0%}"
        cv2.putText(img, label_text, (x1, max(y1 - 8, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Encode ke base64
    _, buffer = cv2.imencode(".jpg", img)
    return base64.b64encode(buffer).decode("utf-8")


def run_inference_on_frame(
    image_np: np.ndarray,
) -> tuple[list[DamageFinding], str]:
    """Jalankan YOLOv8 pada satu frame, return (findings, annotated_base64)."""
    model = get_model()
    confidence = float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.4"))

    results = model(image_np, conf=confidence, verbose=False)
    findings: list[DamageFinding] = []

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls_id = int(box.cls[0])
            raw_label = model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            severity, severity_label = _map_severity(raw_label)
            damage_type = DAMAGE_TYPE_LABEL.get(raw_label.lower(), DAMAGE_CATEGORY_MAP.get(severity, raw_label))
            findings.append(DamageFinding(
                damage_type=damage_type,
                severity=severity,
                severity_label=severity_label,
                confidence=conf,
                bbox=BoundingBox(
                    x=x1, y=y1,
                    width=x2 - x1,
                    height=y2 - y1,
                ),
            ))

    annotated = _annotate_image(image_np, findings)
    return findings, annotated


def run_inference_image(image_bytes: bytes) -> tuple[list[DamageFinding], str]:
    """Inference pada satu gambar."""
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return run_inference_on_frame(img)


def run_inference_video(video_bytes: bytes) -> list[tuple[list[DamageFinding], str]]:
    """
    Video dibagi per segmen waktu (VIDEO_SEGMENT_SECONDS) supaya walkaround
    yang berpindah sisi kendaraan menghasilkan beberapa 'shot', bukan 1 frame
    terbaik untuk seluruh video. Tiap segmen: sampling + pilih frame terbanyak
    temuan (logika lama, di-scope per segmen) + dedup dalam-segmen per
    damage_type. Lintas segmen BERDEKATAN: dedup IOU (damage_type sama + overlap
    tinggi terhadap segmen sebelumnya = kerusakan yang sama, bukan duplikat).
    Segmen tanpa temuan (setelah dedup) di-skip.
    """
    import tempfile

    frame_interval = int(os.getenv("VIDEO_FRAME_INTERVAL", "30"))
    segment_seconds = float(os.getenv("VIDEO_SEGMENT_SECONDS", "3.0"))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0:
            fps = 30.0  # fallback bila metadata FPS tidak terbaca
        frames_per_segment = max(1, int(round(fps * segment_seconds)))

        segment_best_frame: np.ndarray | None = None
        segment_best_count = 0
        segment_best_findings: list[DamageFinding] = []
        kept_segments: list[tuple[list[DamageFinding], str]] = []
        frame_idx = 0

        def _flush_segment():
            nonlocal segment_best_frame, segment_best_count, segment_best_findings
            if segment_best_frame is not None:
                deduped = _dedup_by_type(segment_best_findings)
                if kept_segments:
                    prev_findings, prev_annotated = kept_segments[-1]
                    still_new: list[DamageFinding] = []
                    updated_prev = list(prev_findings)
                    for curr in deduped:
                        matched_idx = None
                        if curr.bbox is not None:
                            for i, prev in enumerate(updated_prev):
                                if prev.bbox is None or prev.damage_type != curr.damage_type:
                                    continue
                                if _iou(curr.bbox, prev.bbox) >= IOU_DEDUP_THRESHOLD:
                                    matched_idx = i
                                    break
                        if matched_idx is None:
                            still_new.append(curr)
                        elif curr.confidence > updated_prev[matched_idx].confidence:
                            updated_prev[matched_idx] = curr  # confidence lebih tinggi, perbarui
                    if updated_prev != prev_findings:
                        kept_segments[-1] = (updated_prev, prev_annotated)
                    deduped = still_new
                if deduped:
                    annotated = _annotate_image(segment_best_frame, deduped)
                    kept_segments.append((deduped, annotated))
            segment_best_frame = None
            segment_best_count = 0
            segment_best_findings = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx > 0 and frame_idx % frames_per_segment == 0:
                _flush_segment()
            if frame_idx % frame_interval == 0:
                findings, _ = run_inference_on_frame(frame)
                if len(findings) > segment_best_count:
                    segment_best_count = len(findings)
                    segment_best_frame = frame
                    segment_best_findings = findings
            frame_idx += 1

        _flush_segment()  # segmen terakhir (video pendek < 1 segmen otomatis degradasi ke perilaku lama)
        cap.release()
    finally:
        os.unlink(tmp_path)

    return kept_segments
