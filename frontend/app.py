import base64
import os
from io import BytesIO

import httpx
import pandas as pd
import streamlit as st
from PIL import Image

N8N_WEBHOOK_DETECT  = os.getenv("N8N_WEBHOOK_DETECT",  "http://localhost:5678/webhook/wf01DetectKendaraan/webhook/detect")
N8N_WEBHOOK_PDF     = os.getenv("N8N_WEBHOOK_PDF",     "http://localhost:5678/webhook/wf02GeneratePdfRprt/webhook/generate-pdf")
N8N_WEBHOOK_REPORT  = os.getenv("N8N_WEBHOOK_REPORT",  "http://localhost:5678/webhook/wf03SendReportEmail/webhook/send-report")
N8N_WEBHOOK_HISTORY = os.getenv("N8N_WEBHOOK_HISTORY", "http://localhost:5678/webhook/wf04HistoryRiwayat/webhook/history")

MAX_PHOTOS = 6

st.set_page_config(
    page_title="Deteksi Kerusakan Kendaraan",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 Deteksi Kerusakan Kendaraan")
st.caption("Upload foto (bisa lebih dari satu) atau video kendaraan untuk mendeteksi kerusakan secara otomatis menggunakan YOLOv8")

# --- Sidebar ---
with st.sidebar:
    st.header("Pengaturan")
    vehicle_info = st.text_input("Info Kendaraan (opsional)", placeholder="Contoh: Toyota Avanza 2020")
    st.divider()
    st.caption("Tingkat Kerusakan:")
    st.markdown("🟢 **Ringan** — Lecet, perbaiki cat")
    st.markdown("🟠 **Sedang** — Penyok, perlu dibalikkan")
    st.markdown("🔴 **Berat** — Pecah, ganti panel")


def _show_image_gallery(images_b64: list[str], labels: list[str] | None = None):
    """Tampilkan galeri gambar teranotasi, wrap tiap 4 kolom."""
    if not images_b64:
        return
    for row_start in range(0, len(images_b64), 4):
        row_images = images_b64[row_start:row_start + 4]
        cols = st.columns(len(row_images))
        for i, (col, img_b64) in enumerate(zip(cols, row_images)):
            idx = row_start + i
            caption = labels[idx] if labels else f"#{idx + 1}"
            with col:
                img_data = base64.b64decode(img_b64)
                st.image(Image.open(BytesIO(img_data)), caption=caption, use_column_width=True)


# ── TABS ──────────────────────────────────────────────────────────────────────
tab_deteksi, tab_history = st.tabs(["📋 Deteksi", "🕐 History"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB DETEKSI
# ══════════════════════════════════════════════════════════════════════════════
with tab_deteksi:
    upload_mode = st.radio(
        "Jenis Input",
        options=["📷 Foto (bisa lebih dari satu)", "🎥 Video"],
        horizontal=True,
    )
    is_photo_mode = upload_mode.startswith("📷")

    uploaded_files = []
    if is_photo_mode:
        photo_files = st.file_uploader(
            "Upload Foto Kendaraan",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            help=f"Format didukung: JPG, PNG, WEBP. Maksimal {MAX_PHOTOS} foto per submission.",
        )
        if photo_files:
            if len(photo_files) > MAX_PHOTOS:
                st.warning(f"Maksimal {MAX_PHOTOS} foto — hanya {MAX_PHOTOS} foto pertama yang dipakai.")
                photo_files = photo_files[:MAX_PHOTOS]
            uploaded_files = photo_files
    else:
        video_file = st.file_uploader(
            "Upload Video Kendaraan",
            type=["mp4", "avi", "mov"],
            accept_multiple_files=False,
            help="Format didukung: MP4, AVI, MOV. Video akan dibagi per segmen waktu agar kerusakan di berbagai sisi kendaraan terdeteksi.",
        )
        if video_file is not None:
            uploaded_files = [video_file]

    if uploaded_files:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Input")
            if is_photo_mode:
                _show_image_gallery(
                    [base64.b64encode(f.getvalue()).decode("utf-8") for f in uploaded_files],
                    labels=[f.name for f in uploaded_files],
                )
            else:
                st.video(uploaded_files[0])

        if st.button("🔍 Analisis Kerusakan", type="primary", use_container_width=True):
            with st.spinner("Menganalisis kerusakan..."):
                try:
                    resp = httpx.post(N8N_WEBHOOK_DETECT, json={
                        "files_base64": [base64.b64encode(f.getvalue()).decode("utf-8") for f in uploaded_files],
                        "filenames": [f.name for f in uploaded_files],
                        "content_types": [f.type for f in uploaded_files],
                        "vehicle_info": vehicle_info,
                        "email": "",
                    }, timeout=600)
                    resp.raise_for_status()
                    data = resp.json()
                except httpx.HTTPStatusError as e:
                    st.error(f"Error dari server: {e.response.status_code} — {e.response.text}")
                    st.stop()
                except Exception as e:
                    st.error(f"Gagal terhubung ke server: {e}")
                    st.stop()

            st.session_state["last_findings"]        = data.get("findings", [])
            st.session_state["last_annotated_images"] = data.get("annotated_images", [])
            st.session_state["last_source_type"]      = data.get("source_type", "")
            st.session_state["last_vehicle_info"]     = vehicle_info

        # ── Tampilkan hasil jika ada ──────────────────────────────────────────
        findings          = st.session_state.get("last_findings", [])
        annotated_images  = st.session_state.get("last_annotated_images", [])
        result_source_type = st.session_state.get("last_source_type", "")
        saved_vehicle     = st.session_state.get("last_vehicle_info", "")

        if annotated_images:
            with col2:
                st.subheader(f"Hasil Deteksi ({len(annotated_images)} " + ("foto" if result_source_type == "image" else "segmen") + ")")
                labels = [
                    (f"Foto {i + 1}" if result_source_type == "image" else f"Segmen Video {i + 1}")
                    for i in range(len(annotated_images))
                ]
                _show_image_gallery(annotated_images, labels=labels)

            st.divider()
            st.subheader(f"Temuan Kerusakan ({len(findings)} item)")

            if not findings:
                st.success("Tidak ada kerusakan terdeteksi.")
            else:
                df = pd.DataFrame([
                    {
                        "No": i + 1,
                        "Jenis Kerusakan": f["damage_type"].title(),
                        "Skor Keyakinan": f"{f['confidence']:.0%}",
                    }
                    for i, f in enumerate(findings)
                ])
                st.dataframe(df, use_container_width=True, hide_index=True)

            st.divider()

            # ── Export & Email ────────────────────────────────────────────────
            col_pdf, col_email = st.columns(2)

            with col_pdf:
                st.subheader("Export PDF")
                if st.button("📄 Generate PDF", use_container_width=True):
                    with st.spinner("Membuat laporan PDF..."):
                        try:
                            pdf_resp = httpx.post(
                                N8N_WEBHOOK_PDF,
                                json={
                                    "findings": findings,
                                    "annotated_images": annotated_images,
                                    "vehicle_info": saved_vehicle,
                                    "source_type": result_source_type,
                                },
                                timeout=300,
                            )
                            pdf_resp.raise_for_status()
                            pdf_bytes = base64.b64decode(pdf_resp.json()["pdf_base64"])
                            st.download_button(
                                label="⬇️ Download Laporan PDF",
                                data=pdf_bytes,
                                file_name="laporan_kerusakan.pdf",
                                mime="application/pdf",
                                use_container_width=True,
                            )
                        except Exception as e:
                            st.error(f"Gagal generate PDF: {e}")

            with col_email:
                st.subheader("Kirim ke Email")
                email_input = st.text_input(
                    "Alamat email penerima",
                    placeholder="nama@gmail.com",
                    key="email_send_input",
                )
                if st.button("📧 Kirim Laporan ke Email", use_container_width=True):
                    if not email_input:
                        st.warning("Masukkan alamat email terlebih dahulu.")
                    else:
                        with st.spinner(f"Mengirim ke {email_input}..."):
                            try:
                                email_resp = httpx.post(
                                    N8N_WEBHOOK_REPORT,
                                    json={
                                        "to_email": email_input,
                                        "findings": findings,
                                        "vehicle_info": saved_vehicle,
                                        "annotated_images": annotated_images,
                                        "source_type": result_source_type,
                                    },
                                    timeout=300,
                                )
                                email_resp.raise_for_status()
                                st.success(f"✅ Email berhasil dikirim ke {email_input}")
                            except httpx.HTTPStatusError as e:
                                st.error(f"Gagal: {e.response.text}")
                            except Exception as e:
                                st.error(f"Gagal mengirim email: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB HISTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.subheader("Riwayat Deteksi")

    if st.button("🔄 Refresh", key="refresh_history"):
        st.rerun()

    try:
        hist_resp = httpx.get(N8N_WEBHOOK_HISTORY, timeout=10)
        hist_resp.raise_for_status()
        data = hist_resp.json()
        records = data.get("records", data) if isinstance(data, dict) else data
    except Exception as e:
        st.error(f"Gagal memuat history: {e}")
        records = []

    if not records:
        st.info("Belum ada riwayat deteksi.")
    else:
        for rec in records:
            group_key   = rec.get("batch_id") or f"row-{rec.get('id', '')}"
            created     = rec["created_at"][:16].replace("T", " ")
            kendaraan   = rec["vehicle_info"] or "—"
            total       = rec["total_findings"]
            shot_count  = rec.get("shot_count", 1)
            shot_label  = f" | {shot_count} gambar" if shot_count and shot_count > 1 else ""

            with st.expander(f"🕐 {created}  |  {kendaraan}  |  {total} temuan{shot_label}"):
                col_img, col_detail = st.columns([1, 1])

                rec_images = rec.get("annotated_images")
                if rec_images is None:
                    single_img = rec.get("annotated_image")
                    rec_images = [single_img] if single_img else []

                with col_img:
                    _show_image_gallery(rec_images)

                with col_detail:
                    st.markdown(f"**Tipe:** {rec['source_type'].title()}")
                    rec_findings = rec.get("findings", [])
                    if rec_findings:
                        df = pd.DataFrame([
                            {
                                "Jenis": f["damage_type"].title(),
                                "Kepercayaan": f"{f['confidence']:.0%}",
                            }
                            for f in rec_findings
                        ])
                        st.dataframe(df, use_container_width=True, hide_index=True)

                # Aksi: PDF & Email
                act_pdf, act_email = st.columns(2)

                with act_pdf:
                    if st.button("📄 Generate PDF", key=f"pdf_{group_key}"):
                        with st.spinner("Membuat PDF..."):
                            try:
                                pdf_resp = httpx.post(
                                    N8N_WEBHOOK_PDF,
                                    json={
                                        "findings": rec_findings,
                                        "annotated_images": rec_images,
                                        "vehicle_info": rec.get("vehicle_info") or "",
                                        "source_type": rec.get("source_type"),
                                    },
                                    timeout=300,
                                )
                                pdf_resp.raise_for_status()
                                pdf_bytes = base64.b64decode(pdf_resp.json()["pdf_base64"])
                                st.download_button(
                                    label="⬇️ Download PDF",
                                    data=pdf_bytes,
                                    file_name=f"laporan_{group_key}.pdf",
                                    mime="application/pdf",
                                    key=f"dl_{group_key}",
                                )
                            except Exception as e:
                                st.error(f"Gagal generate PDF: {e}")

                with act_email:
                    hist_email = st.text_input(
                        "Email penerima",
                        placeholder="nama@gmail.com",
                        key=f"email_hist_{group_key}",
                    )
                    if st.button("📧 Kirim Email", key=f"send_{group_key}"):
                        if not hist_email:
                            st.warning("Masukkan email.")
                        else:
                            with st.spinner("Mengirim..."):
                                try:
                                    er = httpx.post(
                                        N8N_WEBHOOK_REPORT,
                                        json={
                                            "to_email": hist_email,
                                            "findings": rec_findings,
                                            "vehicle_info": rec.get("vehicle_info") or "",
                                            "annotated_images": rec_images,
                                            "source_type": rec.get("source_type"),
                                        },
                                        timeout=300,
                                    )
                                    er.raise_for_status()
                                    st.success(f"✅ Terkirim ke {hist_email}")
                                except Exception as e:
                                    st.error(f"Gagal: {e}")
