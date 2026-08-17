"""Runtime-editable policy configuration — the 'configuration screen' request:
per-persona context retrieval settings (required/optional/excluded viewpoints,
token budget, graph-enrichment hops, freshness, and the optional chapter
`sections`) are policy-as-code YAML (pipeline/serving/policies/*.yaml) already;
this makes them editable through the API/UI without hand-editing files or
restarting the server, while staying the exact same YAML files the CLI/API/
MCP retrieval path reads — one source of truth, now with two ways to edit it.
"""
from __future__ import annotations

from typing import Optional

import yaml

from pipeline.serving import kb_cache
from pipeline.serving.context_builder import _POLICIES, _POLICIES_DIR, load_policies


def list_policies() -> list[dict]:
    return [dict(p) for p in _POLICIES.values()]


def get_policy(intent: str) -> Optional[dict]:
    p = _POLICIES.get(intent)
    return dict(p) if p else None


def save_policy(intent: str, data: dict) -> dict:
    """Writes back to the intent's own YAML file, reloads `_POLICIES` in
    place (mutating the same dict object every importer already holds a
    reference to — reassigning the name wouldn't propagate), and bumps
    kb_cache so no previously-cached bundle is served under a policy that
    no longer applies."""
    if data.get("intent") != intent:
        raise ValueError("payload 'intent' must match the path intent")
    path = _POLICIES_DIR / f"{intent}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no policy file for intent={intent!r}")

    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    fresh = load_policies()
    _POLICIES.clear()
    _POLICIES.update(fresh)
    kb_cache.bump_version(f"policy:{intent}")
    return dict(_POLICIES[intent])
