"""Append-only audit log for handover events.

Kept separate from the general structured trace log (observability/logger.py)
so handover history specifically — who routed to whom, why, and with what
context — can be inspected/exported independently, e.g. for a compliance
review of routing decisions, without filtering through every other event
type.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from models.schemas import HandoverPayload

AUDIT_PATH = Path(__file__).parent.parent / "data" / "handover_audit.jsonl"


def record_handover(payload: HandoverPayload) -> None:
    AUDIT_PATH.parent.mkdir(exist_ok=True)
    with AUDIT_PATH.open("a") as f:
        f.write(payload.model_dump_json() + "\n")


def read_audit_log(conversation_id: Optional[str] = None) -> list[dict]:
    if not AUDIT_PATH.exists():
        return []
    records = []
    with AUDIT_PATH.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if conversation_id is None or record.get("conversation_id") == conversation_id:
                records.append(record)
    return records
