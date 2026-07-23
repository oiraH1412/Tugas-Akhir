import base64

from fastapi import APIRouter
from fastapi.responses import Response

from app.schemas.damage import PDFRequest
from app.services.pdf_service import generate_pdf

router = APIRouter()


@router.post("/generate")
def generate_report_pdf(request: PDFRequest):
    pdf_bytes = generate_pdf(
        findings=request.findings,
        annotated_images=request.annotated_images,
        vehicle_info=request.vehicle_info,
        source_type=request.source_type,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=laporan_kerusakan.pdf"},
    )


@router.post("/generate-b64")
def generate_report_pdf_b64(request: PDFRequest):
    pdf_bytes = generate_pdf(
        findings=request.findings,
        annotated_images=request.annotated_images,
        vehicle_info=request.vehicle_info,
        source_type=request.source_type,
    )
    return {"pdf_base64": base64.b64encode(pdf_bytes).decode("utf-8")}
