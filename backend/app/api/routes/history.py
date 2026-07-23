from fastapi import APIRouter, HTTPException

from app import db
from app.schemas.damage import HistoryGroup, HistoryItem

router = APIRouter()


@router.get("/", response_model=list[HistoryGroup])
def get_history(limit: int = 50):
    groups = db.get_history_grouped(limit=min(limit, 100))
    return groups


@router.get("/{record_id}", response_model=HistoryItem)
def get_history_item(record_id: int):
    row = db.get_history_by_id(record_id)
    if not row:
        raise HTTPException(status_code=404, detail="Record tidak ditemukan.")
    return row
