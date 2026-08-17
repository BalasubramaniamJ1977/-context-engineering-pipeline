"""Lightweight FastAPI review console — the four screens from KNOW-PIPE §07
(source config, run console, review queue, wiki explorer) as one small
JSON API + a vanilla-JS single page, not a React SPA. Functional and real:
every endpoint calls the same pipeline/ modules the CLI and MCP server use,
so there is exactly one implementation of every pipeline behavior.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipeline.governance.review_store import ReviewStore, SegregationOfDutiesError
from pipeline.governance.wiki_publish import WikiRepo
from pipeline.indexing import es_index
from pipeline.indexing.graph_builder import GraphBuilder
from pipeline.models import ObjectStatus, ReviewDecisionAction, RunMode
from pipeline.orchestrator import approve_and_publish, refresh_conflict_check, run_pipeline
from pipeline.serving import kb_cache
from pipeline.serving.context_builder import ContextBuilder
from pipeline.serving.coverage import capability_matrix, persona_coverage, product_country_matrix, role_intents_and_viewpoints
from pipeline.serving.document_view import build_full_document
from pipeline.serving.prioritization import rank_entities

app = FastAPI(title="Context Engineering Pipeline")

STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- sources ---

@app.get("/api/sources")
def list_sources():
    from pipeline.connectors import CONNECTOR_REGISTRY
    from pipeline.orchestrator import _source_root
    out = []
    for source_type in CONNECTOR_REGISTRY:
        try:
            root = _source_root(source_type)
            conn = CONNECTOR_REGISTRY[source_type](connector_id=f"{source_type}-1", name=source_type, root=root)
            items = list(conn.list_items())
            out.append({"type": source_type, "root": str(root), "item_count": len(items), "connected": conn.connect()})
        except Exception as e:
            out.append({"type": source_type, "error": str(e)})
    return out


@app.get("/api/sources/registry")
def sources_registry_list(persona: str = None):
    from pipeline.source_registry import list_sources as _list
    return _list(persona=persona)


@app.get("/api/sources/registry/meta")
def sources_registry_meta():
    from pipeline.source_registry import PERSONAS, SOURCE_TYPES
    return {"source_types": SOURCE_TYPES, "personas": PERSONAS}


@app.post("/api/sources/registry")
def sources_registry_add(data: dict = Body(...)):
    from pipeline.source_registry import add_source
    try:
        return add_source(
            source_type=data.get("source_type"), name=data.get("name", ""),
            location=data.get("location", ""), target_personas=data.get("target_personas") or [],
            scope=data.get("scope", ""), notes=data.get("notes", ""),
        )
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.put("/api/sources/registry/{source_id}")
def sources_registry_update(source_id: str, data: dict = Body(...)):
    from pipeline.source_registry import update_source
    entry = update_source(source_id, **data)
    if entry is None:
        raise HTTPException(404, "no source registration with this id")
    return entry


@app.delete("/api/sources/registry/{source_id}")
def sources_registry_delete(source_id: str):
    from pipeline.source_registry import delete_source
    if not delete_source(source_id):
        raise HTTPException(404, "no source registration with this id")
    return {"deleted": source_id}


# --- pipeline runs ---

class RunRequest(BaseModel):
    mode: str = "full"
    reset: bool = False


@app.post("/api/runs")
def start_run(req: RunRequest):
    mode = RunMode.ISOLATED if req.mode == "isolated" else RunMode.FULL
    run = run_pipeline(mode=mode, reset=req.reset)
    return run.model_dump()


@app.get("/api/runs")
def list_runs():
    from pipeline.config import settings
    runs_dir = settings.data_dir / "runs"
    if not runs_dir.exists():
        return []
    out = []
    for p in sorted(runs_dir.glob("*.json"), reverse=True):
        out.append(__import__("json").loads(p.read_text(encoding="utf-8")))
    return out


# --- review queue ---

@app.get("/api/review")
def review_queue(status: str = "pending_review"):
    store = ReviewStore()
    items = store.list_candidates(status=ObjectStatus(status))
    out = []
    for c in items:
        conflicts = store.conflicts_for(c.id)
        out.append({
            "id": c.id, "title": c.title, "source_type": c.source_type.value,
            "gate_verdict": c.gate_verdict.value if c.gate_verdict else None,
            "entity_key": c.canonical_entity_key, "drift_flag": c.drift_flag,
            "near_duplicate_of": c.near_duplicate_of,
            "conflict_severity": max((x.severity for x in conflicts), default=None),
        })
    return out


@app.get("/api/review/{candidate_id}")
def review_detail(candidate_id: str):
    store = ReviewStore()
    obj = store.get_candidate(candidate_id)
    if obj is None:
        raise HTTPException(404, "not found")
    conflict = refresh_conflict_check(candidate_id)
    canonical = None
    if obj.canonical_entity_key:
        canonical = WikiRepo().get(obj.canonical_entity_key)
    return {
        "candidate": obj.model_dump(),
        "conflict": conflict.model_dump() if conflict else None,
        "canonical": canonical,
        "audit_log": store.audit_log(candidate_id),
    }


class DecisionRequest(BaseModel):
    reviewer: str
    action: str  # approve | reject | request_changes
    note: str = ""


@app.post("/api/review/{candidate_id}/decide")
def review_decide(candidate_id: str, req: DecisionRequest):
    try:
        result = approve_and_publish(candidate_id, reviewer=req.reviewer,
                                       action=ReviewDecisionAction(req.action), note=req.note)
    except SegregationOfDutiesError as e:
        raise HTTPException(400, str(e))
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))
    return result


# --- wiki ---

@app.get("/api/wiki")
def wiki_list():
    return WikiRepo().list_articles()


@app.get("/api/document/{entity_key}")
def full_document(entity_key: str):
    """Base article + everything that extends or relates to it, merged
    into one document — the answer to 'give me the whole picture for this
    entity', not a chunk list."""
    graph = GraphBuilder()
    try:
        doc = build_full_document(graph, WikiRepo(), entity_key)
    finally:
        graph.close()
    if doc is None:
        raise HTTPException(404, "no canonical article for this entity_key")
    return {
        "root_entity_key": doc.root_entity_key,
        "sections": [
            {"role": s.role, "entity_key": s.entity_key, "title": s.title, "body": s.body,
             "approved_by": s.approved_by, "version": s.version, "relationship": s.relationship}
            for s in doc.sections
        ],
        "merged_markdown": doc.merged_markdown,
    }


@app.get("/api/brd/{product_code}")
def brd(product_code: str, env: str = "production"):
    """PO-facing Business Requirements Document for one product — base
    rules plus every approved country/jurisdiction overlay, or a single
    Global section for products with no overlay by design (e.g. BT)."""
    from pipeline.serving.synthesis import build_brd, render_brd_markdown
    graph = GraphBuilder()
    try:
        doc = build_brd(graph, WikiRepo(), product_code, env=env)
    finally:
        graph.close()
    if doc is None:
        raise HTTPException(404, "no approved product content for this product_code")
    doc["markdown"] = render_brd_markdown(doc)
    return doc


@app.get("/api/chapters/{entity_key}")
def chapters(entity_key: str, intent: str = "architecture-review", env: str = "production"):
    """Architect-facing chaptered document — the same base+overlay+related
    gathering as /api/document, regrouped into named chapters by viewpoint
    per the given intent's policy `sections` config (defaults to
    architecture-review's Chapter 1/2/3 split)."""
    from pipeline.serving.context_builder import _POLICIES
    from pipeline.serving.synthesis import build_chaptered_document, render_chaptered_markdown
    policy = _POLICIES.get(intent)
    if policy is None:
        raise HTTPException(404, f"no policy for intent={intent!r}")
    sections_config = policy.get("sections")
    if not sections_config:
        raise HTTPException(400, f"policy {intent!r} has no 'sections' configured for chaptering")
    graph = GraphBuilder()
    try:
        doc = build_chaptered_document(graph, WikiRepo(), entity_key, sections_config, env=env)
    finally:
        graph.close()
    if doc is None:
        raise HTTPException(404, "no canonical article for this entity_key")
    doc["markdown"] = render_chaptered_markdown(doc)
    return doc


@app.get("/api/code-delta/{work_item_id}")
def code_delta(work_item_id: str, env: str = "production"):
    """Developer-facing reusable-vs-delta map: which of a story/feature's
    extracted dependencies already have matching code in the graph versus
    which appear to need new code — graph evidence, no LLM judgment call."""
    from pipeline.serving.synthesis import build_code_delta_map
    graph = GraphBuilder()
    try:
        result = build_code_delta_map(graph, work_item_id, env=env)
    finally:
        graph.close()
    if result is None:
        raise HTTPException(404, "no WorkItem with this id")
    return result


@app.get("/api/wiki/{entity_key}")
def wiki_get(entity_key: str):
    article = WikiRepo().get(entity_key)
    if article is None:
        raise HTTPException(404, "not found")
    article["history"] = WikiRepo().history(entity_key)
    return article


# --- context / query (same path the MCP server uses) ---

class QueryRequest(BaseModel):
    query: str
    agent_role: str
    intent: str | None = None
    top_k: int = 12
    session_id: str | None = None


@app.post("/api/context")
def get_context(req: QueryRequest):
    cb = ContextBuilder(env="production")
    try:
        bundle = cb.build(req.query, agent_role=req.agent_role, intent=req.intent, top_k=req.top_k,
                           session_id=req.session_id)
    finally:
        cb.close()
    return {
        "intent": bundle.intent, "intent_confidence": bundle.intent_confidence,
        "tokens_used": bundle.tokens_used, "token_budget": bundle.token_budget,
        "guardrail_clean": bundle.guardrail_clean, "guardrail_hits": bundle.guardrail_hits,
        "session_id": bundle.session_id,
        "items": [
            {"id": i.id, "title": i.title, "score": i.score, "source_type": i.source_type,
             "viewpoints": i.viewpoints, "entity_key": i.entity_key, "tag": i.tag, "provenance": i.provenance,
             "text": i.text, "already_seen": i.already_seen}
            for i in bundle.items
        ],
        "graph_notes": bundle.graph_notes,
        "assembled_text": bundle.assembled_text,
    }


@app.get("/api/session/{session_id}")
def get_session_summary(session_id: str):
    from pipeline.serving.session_memory import load_session_summary
    summary = load_session_summary(session_id)
    if summary is None:
        raise HTTPException(404, "session not found")
    return summary


# --- dependency / context trees ---

@app.get("/api/graph/roots")
def graph_roots():
    graph = GraphBuilder()
    try:
        return graph.list_roots()
    finally:
        graph.close()


@app.get("/api/graph/tree")
def graph_tree(label: str, key: str, depth: int = 3):
    graph = GraphBuilder()
    try:
        key_prop = "name" if label in ("Component",) else GraphBuilder._KEY_PROP_BY_LABEL.get(label, "key")
        return graph.dependency_tree(label, key_prop, key, max_depth=depth)
    finally:
        graph.close()


# --- coverage: persona document mapping + product/country matrix ---

@app.get("/api/coverage/personas")
def coverage_personas():
    from pipeline.config import settings
    client = es_index.get_client()
    return persona_coverage(client, settings.es_index_prod)


@app.get("/api/coverage/products")
def coverage_products():
    graph = GraphBuilder()
    try:
        return product_country_matrix(graph)
    finally:
        graph.close()


@app.get("/api/coverage/capabilities")
def coverage_capabilities():
    graph = GraphBuilder()
    try:
        return capability_matrix(graph)
    finally:
        graph.close()


# --- knowledge base browser: every entry, regardless of type or review status ---

@app.get("/api/kb/entries")
def kb_entries(text: str = None, source_type: str = None, doc_type: str = None,
                 product_code: str = None, product_country: str = None, persona: str = None,
                 page: int = 0, page_size: int = 25, env: str = "production"):
    """The full knowledge-base inventory, segregable by persona x product x
    country at once — persona resolves to its governed viewpoint set (the
    same mapping the coverage dashboard and context builder use), combined
    with an exact product_code/product_country filter so 'what does the
    Developer persona have for RTGS x India' is one call, not a manual
    cross-reference between the Wiki tab and the coverage matrix."""
    from pipeline.config import settings
    client = es_index.get_client()
    index_name = settings.es_index_prod if env == "production" else settings.es_index_staging
    filters = {}
    if source_type:
        filters["source_type"] = source_type
    if doc_type:
        filters["doc_type"] = doc_type
    if product_code:
        filters["product_code"] = product_code
    if product_country:
        filters["product_country"] = product_country
    persona_viewpoints: list[str] = []
    if persona:
        _, viewpoints = role_intents_and_viewpoints(persona)
        persona_viewpoints = sorted(viewpoints)
        if persona_viewpoints:
            filters["viewpoints"] = persona_viewpoints
    result = es_index.list_all(client, index_name, filters=filters or None, text=text, page=page, page_size=page_size)
    result["persona_viewpoints"] = persona_viewpoints
    return result


@app.get("/api/kb/cache-stats")
def kb_cache_stats():
    return kb_cache.stats()


@app.get("/api/config/meta")
def config_meta():
    """Everything the configuration screen needs to render its form
    controls — viewpoint/role/intent vocabularies straight from the model
    enums, so the UI never hand-duplicates them."""
    from pipeline.models import AgentRole, Intent, Viewpoint
    return {
        "viewpoints": [v.value for v in Viewpoint],
        "roles": [r.value for r in AgentRole],
        "intents": [i.value for i in Intent],
    }


@app.get("/api/config/policies")
def config_policies_list():
    from pipeline.serving.policy_admin import list_policies
    return list_policies()


@app.get("/api/config/policies/{intent}")
def config_policy_get(intent: str):
    from pipeline.serving.policy_admin import get_policy
    policy = get_policy(intent)
    if policy is None:
        raise HTTPException(404, f"no policy for intent={intent!r}")
    return policy


@app.put("/api/config/policies/{intent}")
def config_policy_save(intent: str, data: dict = Body(...)):
    from pipeline.serving.policy_admin import save_policy
    try:
        return save_policy(intent, data)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/kb/entries/{doc_id}")
def kb_entry_detail(doc_id: str, env: str = "production"):
    from pipeline.config import settings
    client = es_index.get_client()
    index_name = settings.es_index_prod if env == "production" else settings.es_index_staging
    doc = es_index.get_doc(client, index_name, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="not found")
    return doc


# --- PM prioritization ---

@app.get("/api/prioritize")
def prioritize():
    store = ReviewStore()
    graph = GraphBuilder()
    from pipeline.extraction.entity_resolution import Glossary
    glossary = Glossary()
    entity_keys = {c.canonical_entity_key for c in store.list_candidates() if c.canonical_entity_key}
    entities = [
        {"entity_key": k, "label": glossary.label(k) or k, "component_name": graph.implemented_by_name(k)}
        for k in entity_keys
    ]
    ranked = rank_entities(graph, entities)
    graph.close()
    return [s.model_dump() for s in ranked]
