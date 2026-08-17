"""Process-local, in-memory cache for context bundles and hot graph
traversals — the "lightning fast / in-memory" path for VS Code agents that
re-query overlapping context within a coding session (a chain-of-thought
loop re-asking near-identical questions, or re-walking the same dependency
tree a few hops at a time). A cache hit returns in microseconds with zero
Elasticsearch/Neo4j/Ollama round-trips; a miss falls through to the real
pipeline exactly as before.

Keyed on a monotonically increasing kb_version so any new approval or
promotion invalidates every previously cached entry for free — correctness
(agents never see stale-because-cached knowledge) beats a longer cache
lifetime. A short wall-clock TTL is still applied underneath that as a
safety net for long-lived processes between approvals.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Optional

_lock = threading.Lock()
_version = 0
_store: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()

_MAX_ENTRIES = 1000
_TTL_SECONDS = 900  # 15 minutes


def bump_version(reason: str = "") -> int:
    """Call whenever approved/promoted knowledge changes — a new narrative
    approval, a structured/telemetry re-index, or a staging->prod promote.
    Clears the whole cache rather than trying to invalidate selectively,
    since a single approval can affect graph enrichment and product-overlay
    resolution for queries that don't obviously mention it."""
    global _version
    with _lock:
        _version += 1
        _store.clear()
        return _version


def current_version() -> int:
    with _lock:
        return _version


def make_key(*parts: Any) -> str:
    return "|".join(str(p) for p in parts)


def get(key: str) -> Optional[Any]:
    with _lock:
        entry = _store.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if time.time() - stored_at > _TTL_SECONDS:
            del _store[key]
            return None
        _store.move_to_end(key)
        return value


def put(key: str, value: Any) -> None:
    with _lock:
        _store[key] = (time.time(), value)
        _store.move_to_end(key)
        while len(_store) > _MAX_ENTRIES:
            _store.popitem(last=False)


def stats() -> dict:
    with _lock:
        return {"entries": len(_store), "kb_version": _version, "ttl_seconds": _TTL_SECONDS}
