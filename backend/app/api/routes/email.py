from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr

from app.schemas.damage import DamageFinding
from app.services import email_service

router = APIRouter()


class EmailRequest(BaseModel):
    to_email: EmailStr
    findings: list[DamageFinding]
    vehicle_info: str = ""
    annotated_image: str = ""


@router.post("/send")
def send_email(req: EmailRequest):
    try:
        findings_dicts = [f.model_dump() for f in req.findings]
        email_service.send_report(
            to_email=str(req.to_email),
            findings=findings_dicts,
            vehicle_info=req.vehicle_info,
            annotated_image=req.annotated_image,
        )
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal mengirim email: {e}")
    return {"status": "ok", "message": f"Email berhasil dikirim ke {req.to_email}"}
