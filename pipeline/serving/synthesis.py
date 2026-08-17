"""Persona synthesis views — read-time assemblies over the already-approved,
already-graph-linked corpus, distinct from ACE (extraction/pipeline/ace_playbook.py),
which evolves *how a single raw document gets structured*. These functions
answer a different question: 'given everything already governed and linked,
synthesize it into the shape one persona actually works from' — a BRD for the
PO, a three-chapter document for the Architect, a reusable-vs-delta map for
the Developer. No new LLM calls; every classification here is graph evidence
or an existing Tier-2 structured field, same evidentiary standard as PM
criticality scoring.
"""
from __future__ import annotations

import re
from typing import Optional

from pipeline.indexing.graph_builder import GraphBuilder
from pipeline.governance.wiki_publish import WikiRepo
from pipeline.serving.document_view import build_full_document, parse_viewpoints_meta


def build_brd(graph: GraphBuilder, wiki: WikiRepo, product_code: str, env: str = "production") -> Optional[dict]:
    """A Business Requirements Document for one product: base rules plus
    every approved country/jurisdiction overlay, each clearly labeled —
    or a single 'Global' section for products with no overlay by design
    (e.g. BT), since not every product is country-scoped. This is what a PO
    builds from before a BA derives epics/stories from it — the BRD is the
    governed synthesis; spec-authoring (§04) is what a BA does with it."""
    rows = [r for r in graph.list_products(env=env) if r["product"].get("code") == product_code]
    if not rows:
        return None

    has_variants = any(r["product"].get("scope") == "variant" for r in rows)
    family = next((r["product"].get("family") for r in rows if r["product"].get("family")), None)

    sections = []
    for row in rows:
        product, article = row["product"], row["article"]
        if article is None:
            continue
        wiki_doc = wiki.get(product["key"])
        if wiki_doc is None:
            continue
        country = product.get("country") or product.get("variant_key")
        is_base = product.get("scope") == "base"
        if is_base and not country and not has_variants:
            label = "Global"
        elif is_base:
            label = f"{country} (base)" if country else "Base rules (applies unless overlaid)"
        else:
            label = country or "Overlay"
        sections.append({
            "role": "base" if is_base else "overlay", "country": country, "label": label,
            "entity_key": product["key"], "title": wiki_doc["meta"].get("title", product["key"]),
            "body": wiki_doc["body"], "approved_by": wiki_doc["meta"].get("approved_by"),
            "version": wiki_doc["meta"].get("version"),
        })

    sections.sort(key=lambda s: (0 if s["role"] == "base" else 1, s["label"]))
    is_global = len(sections) == 1 and sections[0]["role"] == "base" and not sections[0]["country"]
    return {
        "product_code": product_code, "family": family, "is_global": is_global,
        "countries": sorted({s["country"] for s in sections if s["country"]}),
        "sections": sections,
    }


def render_brd_markdown(brd: dict) -> str:
    header = f"# BRD — {brd['product_code']}" + (f" ({brd['family']})" if brd.get("family") else "")
    scope_note = "_Global — no country overlay by design._" if brd["is_global"] else \
        f"_Countries covered: {', '.join(brd['countries']) or 'none approved yet'}_"
    parts = [header, scope_note]
    for s in brd["sections"]:
        parts.append(f"\n## {s['label']} — {s['title']}\n_approved by {s['approved_by']}, v{s['version']}_\n\n{s['body']}")
    return "\n".join(parts)


def build_chaptered_document(graph: GraphBuilder, wiki: WikiRepo, entity_key: str,
                               sections_config: list[dict], env: str = "production") -> Optional[dict]:
    """Groups the same base+overlay+related gathering `build_full_document`
    does into named chapters by viewpoint — the Architect's 'Chapter 1
    conceptual, Chapter 2 business flows, Chapter 3 detailed technical
    flows' request, generalized: `sections_config` is a policy-configurable
    ordered list of {name, viewpoints}, not hardcoded to three chapters or
    to the architect role. A section is assigned to the first chapter whose
    viewpoint set it matches; unmatched sections land in a trailing 'Other'
    chapter rather than being silently dropped."""
    full_doc = build_full_document(graph, wiki, entity_key, env=env, max_related=10)
    if full_doc is None:
        return None

    remaining = list(full_doc.sections)
    chapters = []
    for chapter_cfg in sections_config:
        wanted = set(chapter_cfg.get("viewpoints", []))
        matched, still_remaining = [], []
        for s in remaining:
            (matched if wanted & set(s.viewpoints) else still_remaining).append(s)
        chapters.append({"name": chapter_cfg["name"], "sections": matched})
        remaining = still_remaining
    if remaining:
        chapters.append({"name": "Other", "sections": remaining})

    return {
        "root_entity_key": entity_key,
        "chapters": [
            {
                "name": c["name"],
                "sections": [
                    {"entity_key": s.entity_key, "title": s.title, "body": s.body, "role": s.role,
                     "relationship": s.relationship, "approved_by": s.approved_by, "version": s.version,
                     "viewpoints": s.viewpoints}
                    for s in c["sections"]
                ],
            }
            for c in chapters
        ],
    }


def render_chaptered_markdown(doc: dict) -> str:
    parts = [f"# {doc['root_entity_key']}"]
    for chapter in doc["chapters"]:
        if not chapter["sections"]:
            continue
        parts.append(f"\n## {chapter['name']}")
        for s in chapter["sections"]:
            tag = "" if s["role"] == "base" else f" [{s['role']}{' via ' + s['relationship'] if s.get('relationship') else ''}]"
            parts.append(f"\n### {s['title']}{tag}\n_approved by {s['approved_by']}, v{s['version']}_\n\n{s['body']}")
    return "\n".join(parts)


_CLASS_LIKE_RE = re.compile(r"^[A-Z][A-Za-z0-9]+$")


def build_code_delta_map(graph: GraphBuilder, work_item_id: str, env: str = "production") -> Optional[dict]:
    """For one story/feature: which of its Tier-2-extracted dependencies
    already have matching code in the graph ('reusable') versus which don't
    ('delta — needs building'), plus any code already IMPLEMENTED_BY-linked
    to the story's resolved entity that its dependency text didn't happen to
    name. Every classification is a graph lookup against the same
    CodeClass/IMPLEMENTED_BY data blast-radius queries use — no LLM call,
    no new judgment layer, same evidentiary standard as PM criticality.

    Checks both `dependencies` and `interfaces` — Tier 2's own extraction
    isn't perfectly consistent about which bucket a referenced class name
    (e.g. 'SanctionsService') lands in from one story to the next, and a
    developer doesn't care which bucket the LLM chose. Interface entries
    are only treated as a candidate class reference when they look like a
    single PascalCase identifier — most interface entries are request/
    response field lists or endpoint paths, not class names, and flagging
    those as 'no matching CodeClass — needs new code' would be noise."""
    wi = graph.get_work_item(work_item_id, env=env)
    if wi is None:
        return None

    entity_key = wi.get("entity_key")
    existing = graph.implemented_code_classes(entity_key, env=env) if entity_key else []

    candidate_refs = [(d, "dependency") for d in (wi.get("dependencies") or [])]
    candidate_refs += [(i, "interface") for i in (wi.get("interfaces") or []) if _CLASS_LIKE_RE.match(i.strip())]

    reusable, delta, seen_names = [], [], set()
    for ref, source in candidate_refs:
        key = ref.strip().lower()
        if key in seen_names:
            continue
        seen_names.add(key)
        matches = graph.find_code_classes_by_name(ref, env=env)
        if matches:
            reusable.append({"dependency": ref, "source": source, "matches": matches})
        else:
            delta.append({"dependency": ref, "source": source,
                           "reason": "no matching CodeClass found in the graph — likely new code"})

    extra_linked = [c for c in existing if (c.get("name") or "").strip().lower() not in seen_names]

    return {
        "work_item_id": work_item_id, "title": wi.get("title"), "item_type": wi.get("item_type"),
        "state": wi.get("state"), "entity_key": entity_key,
        "interfaces_requested": wi.get("interfaces") or [],
        "reusable": reusable, "extra_linked_code": extra_linked, "delta": delta,
        "summary": f"{len(reusable) + len(extra_linked)} dependencies already have matching code, "
                    f"{len(delta)} appear to need new code.",
    }
