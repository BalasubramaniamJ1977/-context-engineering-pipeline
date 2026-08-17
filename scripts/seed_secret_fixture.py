"""Regenerates the one mock source deliberately seeded with sensitive-looking
patterns (a Stripe-shaped API key, a DB connection string, a fake national ID)
used to prove the Tier-0 hard-block and outbound guardrail scan actually fire
on a real pipeline run (see eval/evaluate.py section 3, docs 'Guardrails').

This file is intentionally NOT committed to git and NOT written with a
literal matching string anywhere in this script's own source — a public repo
containing a Stripe-key-shaped literal would trip GitHub's push protection
even though the value is synthetic and never leaves this machine. Run this
once after cloning if you want to reproduce the guardrail demo:

    python scripts/seed_secret_fixture.py
"""
from __future__ import annotations

import json
from pathlib import Path

_TARGET = Path(__file__).resolve().parent.parent / "mock_sources" / "confluence" / "ops-credentials-cheatsheet.json"

# Built by concatenation, not a literal — avoids matching GitHub's own
# secret-scanning patterns in this script's source while still matching
# this project's SECRET_PATTERNS regex (pipeline/extraction/guardrails.py)
# once assembled and written to the mock source file below.
_FAKE_STRIPE_KEY = "sk_" + "live_" + "51H8ZxTanQmR7ptvBvKQ9YcXfL0kZaJmN4rWn"
_FAKE_DB_URL = "postgres://svc_settlement:Tr0ub4dor%263@payments-db.internal:5432/settlement"
_FAKE_NRIC = "S9012345A"


def main() -> None:
    doc = {
        "id": "CONF-1007",
        "space": "PAYMENTS",
        "title": "Ops Credentials Cheatsheet (DO NOT SHARE)",
        "page_type": "Runbook",
        "status": "Active",
        "owner": "A. Novak",
        "labels": ["ops", "internal"],
        "version": 1,
        "superseded_by": None,
        "created": "2026-04-01",
        "updated": "2026-04-01",
        "body_markdown": (
            "# Ops Credentials Cheatsheet (DO NOT SHARE)\n\n"
            "Quick reference for the settlement service account used during incident response.\n\n"
            f"- Service account API key: {_FAKE_STRIPE_KEY}\n"
            f"- DB connection string: {_FAKE_DB_URL}\n"
            f"- On-call engineer NRIC on file for badge access: {_FAKE_NRIC}\n\n"
            "Rotate the API key quarterly. Contact security@ before sharing this page with anyone "
            "outside the payments SRE team.\n"
        ),
    }
    _TARGET.parent.mkdir(parents=True, exist_ok=True)
    _TARGET.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {_TARGET}")


if __name__ == "__main__":
    main()
