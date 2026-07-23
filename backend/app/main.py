import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import db
from app.api.routes import email, health, history, inference, pdf

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        db.init_table()
        logger.info("Tabel inference_history siap.")
    except Exception as e:
        logger.warning("Gagal init DB: %s", e)
    yield


app = FastAPI(
    title="Vehicle Damage Detection API",
    description="API untuk deteksi kerusakan kendaraan menggunakan YOLOv8",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(inference.router, prefix="/inference", tags=["Inference"])
app.include_router(pdf.router, prefix="/pdf", tags=["PDF"])
app.include_router(history.router, prefix="/history", tags=["History"])
app.include_router(email.router, prefix="/email", tags=["Email"])
