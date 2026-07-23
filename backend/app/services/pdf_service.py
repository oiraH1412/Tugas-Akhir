import base64
from datetime import datetime

from weasyprint import HTML

from app.schemas.damage import DamageFinding


def _image_section_label(index: int, total: int, source_type: str | None) -> str:
    if total == 1:
        return "Gambar Teranotasi"
    if source_type == "image":
        return f"Foto {index}"
    if source_type == "video":
        return f"Segmen Video {index}"
    return f"Gambar {index}"


def generate_pdf(
    findings: list[DamageFinding],
    annotated_images: list[str],
    vehicle_info: str = "",
    source_type: str | None = None,
) -> bytes:
    """Generate PDF laporan kerusakan, return bytes."""
    now = datetime.now().strftime("%d %B %Y, %H:%M")

    rows = ""
    for i, f in enumerate(findings, start=1):
        rows += f"""
        <tr>
            <td>{i}</td>
            <td>{f.damage_type.title()}</td>
            <td style="text-align:center">{f.confidence:.0%}</td>
        </tr>
        """

    non_empty_images = [img for img in annotated_images if img]
    image_sections = ""
    for i, img_b64 in enumerate(non_empty_images, start=1):
        label = _image_section_label(i, len(non_empty_images), source_type)
        image_sections += f"""
        <div class="image-section">
            <h2>{label}</h2>
            <img src="data:image/jpeg;base64,{img_b64}" style="max-width:100%; border-radius:6px">
        </div>
        """

    html_content = f"""
    <!DOCTYPE html>
    <html lang="id">
    <head>
    <meta charset="UTF-8">
    <style>
        body {{ font-family: Arial, sans-serif; padding: 32px; color: #333; }}
        h1 {{ color: #1a1a2e; font-size: 22px; margin-bottom: 4px; }}
        .meta {{ color: #666; font-size: 13px; margin-bottom: 24px; }}
        .vehicle-info {{ background: #f0f4ff; padding: 12px 16px; border-radius: 6px;
                         margin-bottom: 24px; font-size: 14px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 16px; }}
        th {{ background: #1a1a2e; color: white; padding: 10px 12px; text-align: left; }}
        td {{ padding: 9px 12px; border-bottom: 1px solid #ddd; }}
        tr:last-child td {{ border-bottom: none; }}
        .image-section {{ margin-top: 32px; }}
        .image-section h2 {{ font-size: 15px; color: #444; margin-bottom: 12px; }}
        .summary {{ margin-top: 24px; font-size: 13px; color: #555; }}
    </style>
    </head>
    <body>
        <h1>Laporan Deteksi Kerusakan Kendaraan</h1>
        <div class="meta">Tanggal: {now} &nbsp;|&nbsp; Total temuan: {len(findings)}</div>

        {"<div class='vehicle-info'><b>Info Kendaraan:</b> " + vehicle_info + "</div>" if vehicle_info else ""}

        <table>
            <thead>
                <tr>
                    <th>#</th>
                    <th>Jenis Kerusakan</th>
                    <th>Kepercayaan</th>
                </tr>
            </thead>
            <tbody>
                {rows if rows else "<tr><td colspan='3' style='text-align:center'>Tidak ada kerusakan terdeteksi</td></tr>"}
            </tbody>
        </table>

        {image_sections}
    </body>
    </html>
    """

    return HTML(string=html_content).write_pdf()
