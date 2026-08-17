"""Persona-aware source registry — configuration provision for 'which
process/persona should consume information from a given source link'.

Generalizes what was previously a single hardcoded root path per source
type (orchestrator.py's old fixed dict) into any number of independently
addable registrations, editable through the UI without touching code. Each
registration names a source_type, a location (a filesystem path today, or a
real ADO/Confluence/Git URL to be filled in persona by persona later), and
which personas' agents are meant to draw from it.

Registering a source here is configuration, not yet ingestion: a location
that resolves to a real local path under this process's reach is something
the existing mock connectors could already read; a real http(s) URL is
accepted and stored — so the configuration work can happen now, ahead of
credentials/access — but is only actually pulled into the pipeline once a
live connector (a real Confluence/ADO/Git REST API client) exists for that
source_type. `status` reflects that distinction honestly rather than
implying every registered link is already live.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

from pipeline.config import settings

_REGISTRY_PATH = settings.data_dir / "source_registry.json"

SOURCE_TYPES = ["ado", "confluence", "git", "db_schema", "swagger", "plantuml", "runbook", "logs", "product_catalog"]
PERSONAS = ["ba", "architect", "designer", "developer", "tester", "sre", "pm"]


def _load() -> list[dict]:
    if not _REGISTRY_PATH.exists():
        return []
    return json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))


def _save(entries: list[dict]) -> None:
    _REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    _REGISTRY_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _status_for(location: str) -> dict:
    is_local = bool(location) and Path(location).exists()
    return {
        "is_local_path": is_local,
        "status": "active — local path, picked up on the next pipeline run" if is_local
                   else "configured — pending a live connector for this source_type (URL not yet fetched)",
    }


def list_sources(persona: Optional[str] = None) -> list[dict]:
    entries = _load()
    if persona:
        entries = [e for e in entries if persona in (e.get("target_personas") or [])]
    return entries


def add_source(source_type: str, name: str, location: str, target_personas: list[str],
                scope: str = "", notes: str = "") -> dict:
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"source_type must be one of {SOURCE_TYPES}")
    bad_personas = set(target_personas) - set(PERSONAS)
    if bad_personas:
        raise ValueError(f"unknown persona(s): {sorted(bad_personas)}")

    entries = _load()
    entry = {
        "id": f"src-{uuid.uuid4().hex[:10]}",
        "source_type": source_type, "name": name, "location": location, "scope": scope,
        "target_personas": target_personas, "notes": notes, "enabled": True,
        **_status_for(location),
    }
    entries.append(entry)
    _save(entries)
    return entry


def update_source(source_id: str, **fields) -> Optional[dict]:
    entries = _load()
    for e in entries:
        if e["id"] == source_id:
            e.update(fields)
            if "location" in fields:
                e.update(_status_for(e["location"]))
            _save(entries)
            return e
    return None


def delete_source(source_id: str) -> bool:
    entries = _load()
    kept = [e for e in entries if e["id"] != source_id]
    if len(kept) == len(entries):
        return False
    _save(kept)
    return True
