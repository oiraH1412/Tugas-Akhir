import base64
import logging
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile

from app import db
from app.schemas.damage import (
    ALLOWED_IMAGE_TYPES,
    ALLOWED_VIDEO_TYPES,
    Base64InferenceRequest,
    InferenceResponse,
)
from app.services import yolo_service

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/", response_model=InferenceResponse)
async def run_inference(file: UploadFile = File(...)):
    """Endpoint langsung dari Streamlit (multipart/form-data) — tetap single-file."""
    content_type = file.content_type or ""
    file_bytes = await file.read()
    return _process([file_bytes], [content_type])


@router.post("/base64", response_model=InferenceResponse)
async def run_inference_base64(request: Base64InferenceRequest):
    """Endpoint dari n8n (JSON + base64) — mendukung multi-foto atau 1 video."""
    try:
        files_bytes = [base64.b64decode(b) for b in request.files_base64]
    except Exception:
        raise HTTPException(status_code=400, detail="File base64 tidak valid.")
    return _process(
        files_bytes,
        request.content_types,
        vehicle_info=request.vehicle_info,
        email=request.email,
    )


def _process(
    files_bytes: list[bytes],
    content_types: list[str],
    vehicle_info: str = "",
    email: str = "",
) -> InferenceResponse:
    is_video = any(ct in ALLOWED_VIDEO_TYPES for ct in content_types)
    is_image = all(ct in ALLOWED_IMAGE_TYPES for ct in content_types)

    if is_video:
        if len(files_bytes) != 1:
            raise HTTPException(status_code=400, detail="Video hanya boleh diunggah satu per submission.")
        shots = yolo_service.run_inference_video(files_bytes[0])
        source_type = "video"
    elif is_image:
        shots = [yolo_service.run_inference_image(fb) for fb in files_bytes]
        source_type = "image"
    else:
        raise HTTPException(
            status_code=415,
            detail=f"Tipe file tidak didukung atau campuran tidak valid: {content_types}.",
        )

    batch_id = str(uuid.uuid4())
    for findings, annotated in shots:
        try:
            db.save_history(
                findings=[f.model_dump() for f in findings],
                annotated_image=annotated,
                vehicle_info=vehicle_info,
                email=email,
                source_type=source_type,
                batch_id=batch_id,
            )
        except Exception as e:
            logger.warning("Gagal menyimpan history: %s", e)

    combined_findings = [f for findings, _ in shots for f in findings]
    combined_annotated = [annotated for _, annotated in shots]
    return InferenceResponse(
        findings=combined_findings,
        annotated_images=combined_annotated,
        total_findings=len(combined_findings),
        source_type=source_type,
    )
