from datetime import datetime
from pydantic import BaseModel, Field, model_validator
from typing import Literal

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/avi", "video/mov", "video/quicktime", "video/x-msvideo"}


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class DamageFinding(BaseModel):
    damage_type: str = Field(description="Jenis kerusakan spesifik (mis. 'Ban Kempes', 'Goresan') hasil deteksi model 6-kelas (v7+); severity diturunkan darinya. Model 3-kelas lama (v1-v6) hanya menghasilkan kategori berdasarkan severity (mis. 'Penyok / Ban Kempes')")
    severity: Literal["ringan", "sedang", "berat"] = Field(description="Tingkat keparahan kerusakan")
    severity_label: str = Field(description="Label deskriptif tingkat kerusakan")
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox | None = None


class Base64InferenceRequest(BaseModel):
    files_base64: list[str]
    filenames: list[str]
    content_types: list[str]
    vehicle_info: str = ""
    email: str = ""

    @model_validator(mode="after")
    def _validate_batch(self) -> "Base64InferenceRequest":
        n = len(self.files_base64)
        if n == 0:
            raise ValueError("files_base64 tidak boleh kosong.")
        if not (len(self.filenames) == n and len(self.content_types) == n):
            raise ValueError("files_base64, filenames, dan content_types harus punya panjang yang sama.")
        has_video = any(ct in ALLOWED_VIDEO_TYPES for ct in self.content_types)
        if has_video and n > 1:
            raise ValueError("Video hanya boleh diunggah satu per submission.")
        return self


class InferenceResponse(BaseModel):
    findings: list[DamageFinding]
    annotated_images: list[str] = Field(description="Gambar teranotasi dalam format base64, satu per foto/segmen video")
    total_findings: int
    source_type: Literal["image", "video"]


class PDFRequest(BaseModel):
    findings: list[DamageFinding]
    annotated_images: list[str] = Field(description="Gambar teranotasi base64 untuk disertakan di PDF")
    vehicle_info: str = Field(default="", description="Info kendaraan opsional")
    source_type: Literal["image", "video"] | None = None


class HistoryItem(BaseModel):
    id: int
    created_at: datetime
    vehicle_info: str | None
    email: str | None
    source_type: str
    total_findings: int
    findings: list[DamageFinding]
    annotated_image: str
    severity_ringan: int
    severity_sedang: int
    severity_berat: int
    batch_id: str | None = None


class HistoryGroup(BaseModel):
    batch_id: str
    created_at: datetime
    vehicle_info: str | None
    email: str | None
    source_type: str
    total_findings: int
    findings: list[DamageFinding]
    annotated_images: list[str]
    severity_ringan: int
    severity_sedang: int
    severity_berat: int
    shot_count: int
