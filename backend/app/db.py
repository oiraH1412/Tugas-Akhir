import json
import os

import psycopg2
import psycopg2.extras

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://n8n:changeme@postgres:5432/n8n")


def get_conn():
    return psycopg2.connect(DATABASE_URL)


def init_table():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS inference_history (
                    id              SERIAL PRIMARY KEY,
                    created_at      TIMESTAMPTZ DEFAULT NOW(),
                    vehicle_info    TEXT,
                    email           TEXT,
                    source_type     TEXT,
                    total_findings  INTEGER,
                    findings        JSONB,
                    annotated_image TEXT,
                    severity_ringan INTEGER,
                    severity_sedang INTEGER,
                    severity_berat  INTEGER,
                    batch_id        TEXT
                )
            """)
            cur.execute("ALTER TABLE inference_history ADD COLUMN IF NOT EXISTS batch_id TEXT")
        conn.commit()


def save_history(
    findings: list, annotated_image: str, vehicle_info: str, email: str, source_type: str,
    batch_id: str | None = None,
) -> int:
    ringan = sum(1 for f in findings if f.get("severity") == "ringan")
    sedang = sum(1 for f in findings if f.get("severity") == "sedang")
    berat  = sum(1 for f in findings if f.get("severity") == "berat")

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO inference_history
                    (vehicle_info, email, source_type, total_findings, findings,
                     annotated_image, severity_ringan, severity_sedang, severity_berat, batch_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    vehicle_info or None,
                    email or None,
                    source_type,
                    len(findings),
                    json.dumps(findings),
                    annotated_image,
                    ringan, sedang, berat,
                    batch_id,
                ),
            )
            record_id = cur.fetchone()[0]
        conn.commit()
    return record_id


def get_history(limit: int = 50) -> list[dict]:
    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, created_at, vehicle_info, email, source_type,
                       total_findings, findings, annotated_image,
                       severity_ringan, severity_sedang, severity_berat, batch_id
                FROM inference_history
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
    return [dict(r) for r in rows]


def get_history_by_id(record_id: int) -> dict | None:
    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, created_at, vehicle_info, email, source_type,
                       total_findings, findings, annotated_image,
                       severity_ringan, severity_sedang, severity_berat, batch_id
                FROM inference_history
                WHERE id = %s
                """,
                (record_id,),
            )
            row = cur.fetchone()
    return dict(row) if row else None


def get_history_grouped(limit: int = 50) -> list[dict]:
    """Kelompokkan baris `inference_history` per `batch_id` (1 batch = 1 submission
    multi-foto/multi-segmen). Baris lama tanpa `batch_id` jadi grup tunggal sendiri."""
    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, created_at, vehicle_info, email, source_type,
                       total_findings, findings, annotated_image,
                       severity_ringan, severity_sedang, severity_berat, batch_id
                FROM inference_history
                ORDER BY created_at DESC
                """
            )
            rows = [dict(r) for r in cur.fetchall()]

    groups: dict[str, dict] = {}
    for row in rows:
        key = row["batch_id"] or f"row-{row['id']}"
        group = groups.get(key)
        if group is None:
            # Rows arrive newest-first, so the first row seen for a key already
            # carries that group's most recent created_at/vehicle_info/email.
            group = {
                "batch_id": key,
                "created_at": row["created_at"],
                "vehicle_info": row["vehicle_info"],
                "email": row["email"],
                "source_type": row["source_type"],
                "total_findings": 0,
                "findings": [],
                "annotated_images": [],
                "severity_ringan": 0,
                "severity_sedang": 0,
                "severity_berat": 0,
                "shot_count": 0,
            }
            groups[key] = group
        group["total_findings"] += row["total_findings"]
        group["findings"].extend(row["findings"])
        group["annotated_images"].append(row["annotated_image"])
        group["severity_ringan"] += row["severity_ringan"]
        group["severity_sedang"] += row["severity_sedang"]
        group["severity_berat"] += row["severity_berat"]
        group["shot_count"] += 1

    ordered = sorted(groups.values(), key=lambda g: g["created_at"], reverse=True)
    return ordered[:limit]
