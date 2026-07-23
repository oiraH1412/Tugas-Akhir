import base64
import os
import smtplib
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")


def _build_html(findings: list, vehicle_info: str, has_image: bool) -> str:
    total  = len(findings)
    ringan = sum(1 for f in findings if f.get("severity") == "ringan")
    sedang = sum(1 for f in findings if f.get("severity") == "sedang")
    berat  = sum(1 for f in findings if f.get("severity") == "berat")

    image_block = ""
    if has_image:
        image_block = """
<h3 style="margin-top:24px">Gambar Hasil Deteksi</h3>
<img src="cid:annotated_img"
     style="max-width:100%;border:1px solid #ddd;border-radius:4px;margin-bottom:8px"
     alt="Hasil deteksi">"""

    if findings:
        rows = "".join(
            f"""<tr>
              <td style="padding:7px 10px;border:1px solid #ddd">{f.get('damage_type','').title()}</td>
              <td style="padding:7px 10px;border:1px solid #ddd">{f.get('severity','').upper()}</td>
              <td style="padding:7px 10px;border:1px solid #ddd">{f.get('severity_label','')}</td>
              <td style="padding:7px 10px;border:1px solid #ddd">{f.get('confidence', 0):.0%}</td>
            </tr>"""
            for f in findings
        )
        detail_table = f"""
<h3 style="margin-top:20px">Detail Kerusakan</h3>
<table style="width:100%;border-collapse:collapse">
  <tr style="background:#f1f3f4">
    <th style="padding:7px 10px;text-align:left;border:1px solid #ddd">Jenis</th>
    <th style="padding:7px 10px;text-align:left;border:1px solid #ddd">Tingkat</th>
    <th style="padding:7px 10px;text-align:left;border:1px solid #ddd">Keterangan</th>
    <th style="padding:7px 10px;text-align:left;border:1px solid #ddd">Kepercayaan</th>
  </tr>
  {rows}
</table>"""
    else:
        detail_table = "<p style='color:green'>&#10003; Tidak ada kerusakan terdeteksi pada kendaraan.</p>"

    return f"""<!DOCTYPE html>
<html><body style="font-family:Arial,sans-serif;max-width:640px;margin:0 auto;color:#333;padding:20px">

<h2 style="color:#1a73e8;border-bottom:2px solid #1a73e8;padding-bottom:8px">
  &#128663; Laporan Deteksi Kerusakan Kendaraan
</h2>

<table style="width:100%;border-collapse:collapse;margin-bottom:16px">
  <tr style="background:#f1f3f4">
    <th style="padding:8px 10px;text-align:left;border:1px solid #ddd">Keterangan</th>
    <th style="padding:8px 10px;text-align:left;border:1px solid #ddd">Nilai</th>
  </tr>
  <tr>
    <td style="padding:7px 10px;border:1px solid #ddd">Info Kendaraan</td>
    <td style="padding:7px 10px;border:1px solid #ddd">{vehicle_info or '-'}</td>
  </tr>
  <tr>
    <td style="padding:7px 10px;border:1px solid #ddd">Total Temuan</td>
    <td style="padding:7px 10px;border:1px solid #ddd"><strong>{total}</strong></td>
  </tr>
  <tr>
    <td style="padding:7px 10px;border:1px solid #ddd">&#128994; Ringan</td>
    <td style="padding:7px 10px;border:1px solid #ddd">{ringan}</td>
  </tr>
  <tr>
    <td style="padding:7px 10px;border:1px solid #ddd">&#128992; Sedang</td>
    <td style="padding:7px 10px;border:1px solid #ddd">{sedang}</td>
  </tr>
  <tr>
    <td style="padding:7px 10px;border:1px solid #ddd">&#128308; Berat</td>
    <td style="padding:7px 10px;border:1px solid #ddd">{berat}</td>
  </tr>
</table>

{image_block}

{detail_table}

<p style="margin-top:24px;color:#888;font-size:12px;border-top:1px solid #eee;padding-top:12px">
  Email ini dikirim dari sistem deteksi kerusakan kendaraan.
</p>
</body></html>"""


def send_report(
    to_email: str,
    findings: list,
    vehicle_info: str,
    annotated_image: str = "",
) -> None:
    if not SMTP_USER or not SMTP_PASSWORD:
        raise ValueError("Konfigurasi SMTP belum diset (SMTP_USER / SMTP_PASSWORD).")

    has_image = bool(annotated_image)
    html = _build_html(findings, vehicle_info, has_image)

    # Struktur: related > alternative > html  +  image attachment
    msg_root = MIMEMultipart("related")
    msg_root["Subject"] = "Laporan Deteksi Kerusakan Kendaraan"
    msg_root["From"] = SMTP_USER
    msg_root["To"] = to_email

    msg_alt = MIMEMultipart("alternative")
    msg_alt.attach(MIMEText(html, "html", "utf-8"))
    msg_root.attach(msg_alt)

    if has_image:
        img_bytes = base64.b64decode(annotated_image)
        img_part = MIMEImage(img_bytes, _subtype="jpeg")
        img_part.add_header("Content-ID", "<annotated_img>")
        img_part.add_header("Content-Disposition", "inline", filename="hasil_deteksi.jpg")
        msg_root.attach(img_part)

    with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
        server.ehlo()
        server.starttls()
        server.login(SMTP_USER, SMTP_PASSWORD)
        server.sendmail(SMTP_USER, to_email, msg_root.as_string())
