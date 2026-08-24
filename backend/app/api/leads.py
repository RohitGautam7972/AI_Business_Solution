"""
Lead Capture API Endpoint with Supabase & Local JSON Backup Storage.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter
from app.schemas import LeadRequest, LeadResponse

router = APIRouter(prefix="/api/v1/leads", tags=["leads"])


def _save_locally(record: dict) -> None:
    """Backup lead save to backend/leads.local.json."""
    _LOCAL_LEADS_FILE = Path(__file__).resolve().parent.parent.parent / "leads.local.json"
    existing = []
    if _LOCAL_LEADS_FILE.exists():
        try:
            existing = json.loads(_LOCAL_LEADS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            existing = []
    existing.append(record)
    _LOCAL_LEADS_FILE.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def _save_to_supabase(record: dict) -> None:
    from supabase import create_client

    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_KEY"]

    client = create_client(url, key)
    res = client.table("leads").insert(record).execute()
    print(f"--- [DEBUG] Supabase Lead Insert Response: {res} ---")


@router.post("", response_model=LeadResponse)
async def leads_endpoint(payload: LeadRequest) -> LeadResponse:
    lead_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)

    record = payload.model_dump(mode="json")
    record["id"] = lead_id
    record["received_at"] = now.isoformat()

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    print("\n--- [DEBUG] Incoming Lead Submission ---")
    print(f"SUPABASE_URL present: {bool(supabase_url)}")
    print(f"SUPABASE_KEY present: {bool(supabase_key)}")

    storage = "local"
    error_msg = None

    if supabase_url and supabase_key:
        try:
            _save_to_supabase(record)
            storage = "supabase"
            print("--- [DEBUG] Successfully written to Supabase! ---")
        except Exception as exc:
            print(f"--- [DEBUG ERROR] Supabase write failed: {exc} ---")
            _save_locally(record)
            storage = "local"
            error_msg = str(exc)
    else:
        print("--- [DEBUG] Missing Supabase keys in environment. Saving locally... ---")
        _save_locally(record)

    return LeadResponse(
        id=lead_id,
        received=True,
        storage=storage,
        received_at=now,
        error_message=error_msg,
    )
