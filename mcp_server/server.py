#!/usr/bin/env python
"""MCP stdio server — the literal 'usable by VS Code SDLC agents' delivery
mechanism. VS Code's agent mode is a native MCP client (Context-Engineering
-Platform-Design Layer 03): register this server once in .vscode/mcp.json
and every one of the seven personas (BA, Architect, Designer, Developer,
Tester, SRE, PM) can call get_context, search_knowledge, graph_neighbors,
and prioritize_backlog as tools during a live coding session — no bespoke
IDE plugin, and it's the same ContextBuilder the CLI and FastAPI console use,
so behavior is identical across every surface.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.mcpserver import MCPServer

from pipeline.extraction.entity_resolution import Glossary
from pipeline.governance.wiki_publish import WikiRepo
from pipeline.indexing.graph_builder import GraphBuilder
from pipeline.serving import kb_cache
from pipeline.serving.context_builder import ContextBuilder
from pipeline.serving.coverage import role_intents_and_viewpoints
from pipeline.serving.document_view import build_full_document
from pipeline.serving.prioritization import compute_criticality

mcp = MCPServer(
    name="context-engineering-pipeline",
    title="Context Engineering Pipeline",
    description=(
        "Governed knowledge context for SDLC agents (BA, Architect, Designer, Developer, "
        "Tester, SRE, PM) — hybrid retrieval + GraphRAG over an approved, maker-checker-gated "
        "knowledge base. Runs entirely local (Neo4j + Elasticsearch + Ollama), no data leaves "
        "the machine."
    ),
    version="1.0.0",
)

VALID_ROLES = ("ba", "architect", "designer", "developer", "tester", "sre", "pm")


@mcp.tool()
def get_context(query: str, agent_role: str, intent: str | None = None, top_k: int = 12,
                 session_id: str | None = None) -> dict:
    """Assembles the minimum, sufficient, provenance-tagged context bundle for one task.

    Runs the full pipeline: intent classification -> policy-as-code planning ->
    hybrid (BM25 + dense) retrieval with Reciprocal Rank Fusion -> knowledge-graph
    enrichment (blast radius / product base+overlay resolution) -> token-budgeted
    assembly -> outbound guardrail scan. This is the one call every agent persona
    should make instead of querying the vector index directly.

    Args:
        query: the task in natural language, e.g. "implement sanctions screening validation"
        agent_role: one of ba, architect, designer, developer, tester, sre, pm
        intent: optional explicit intent (spec-authoring, code-generation, test-generation,
            architecture-review, code-review, impact-analysis, defect-triage,
            incident-response, interface-design, prioritization). Auto-classified if omitted.
        top_k: how many hybrid-retrieval candidates to fuse before ranking (default 12)
        session_id: optional — pass the same id across multiple calls in one agentic task
            (e.g. "read spec" -> "implement" -> "write tests") so content already delivered
            earlier in the session is referenced instead of re-sent, freeing token budget
            for genuinely new context on each subsequent call. Omit for a one-shot query.
    """
    if agent_role not in VALID_ROLES:
        return {"error": f"agent_role must be one of {VALID_ROLES}"}
    cb = ContextBuilder(env="production")
    try:
        bundle = cb.build(query, agent_role=agent_role, intent=intent, top_k=top_k, session_id=session_id)
    finally:
        cb.close()
    return {
        "intent": bundle.intent,
        "intent_confidence": bundle.intent_confidence,
        "tokens_used": bundle.tokens_used,
        "token_budget": bundle.token_budget,
        "guardrail_clean": bundle.guardrail_clean,
        "guardrail_hits": bundle.guardrail_hits,
        "session_id": bundle.session_id,
        "context": bundle.assembled_text,
        "sources": [
            {"title": i.title, "source_type": i.source_type, "entity_key": i.entity_key,
             "tag": i.tag, "score": round(i.score, 4), "provenance": i.provenance}
            for i in bundle.items
        ],
        "graph_notes": bundle.graph_notes,
        # in-memory fast path: True means this call was served from the
        # process-local cache with zero ES/Neo4j/Ollama round-trips (a
        # repeat or near-identical query within kb_version's lifetime)
        "from_cache": bundle.from_cache,
        "build_ms": bundle.build_ms,
    }


@mcp.tool()
def search_knowledge(query: str, viewpoint: str | None = None, size: int = 10) -> dict:
    """Direct hybrid search (BM25 + dense, RRF-fused) over the governed knowledge
    base, without intent planning or graph enrichment — for when an agent wants raw
    search results rather than a full assembled context bundle.

    Args:
        query: free-text search query
        viewpoint: optional filter, one of business_process, business_domain,
            technical_implementation, data_model, api_integration, architecture_structure,
            interface_design, operational_procedure, observability_incident, regulatory_product
        size: max results (default 10)
    """
    from pipeline.indexing import es_index
    from pipeline.indexing.embeddings import get_default_cache
    from pipeline.serving.hybrid_retrieval import reciprocal_rank_fusion

    client = es_index.get_client()
    idx = es_index.index_name_for("production")
    filters = {"viewpoints": [viewpoint]} if viewpoint else None
    cache = get_default_cache()
    vector, _, _ = cache.get_or_embed(query)
    bm25_hits = es_index.search_bm25(client, idx, query, filters=filters, size=size)
    dense_hits = es_index.search_dense(client, idx, vector, filters=filters, k=size)
    fused = reciprocal_rank_fusion(bm25_hits, dense_hits)
    return {
        "results": [
            {"id": h.id, "title": h.source.get("title"), "source_type": h.source.get("source_type"),
             "entity_key": h.source.get("entity_key"), "fused_score": round(h.fused_score, 4),
             "summary": h.source.get("summary")}
            for h in fused[:size]
        ]
    }


@mcp.tool()
def graph_neighbors(entity_key_or_class: str, node_label: str = "Entity", hops: int = 2) -> dict:
    """Knowledge-graph traversal — blast radius / impact analysis. Given a node
    (an Entity key like 'payments.sanctions_screening', a CodeClass key like
    'payments-core:PaymentDispatcher', or a Component name), returns everything
    within N hops: dependent code, database tables it reads/writes, architecture
    components, incident signatures, and related work items.

    Args:
        entity_key_or_class: the node's key (Entity.key, CodeClass.key) or name (Component.name)
        node_label: Entity | CodeClass | Component | Product | DbTable (default Entity)
        hops: traversal depth, bounded to 1-4 (default 2)
    """
    graph = GraphBuilder()
    try:
        key_prop = "name" if node_label == "Component" else "key"
        neighbors = graph.neighbors(node_label, key_prop, entity_key_or_class, hops=hops, env="production")
    finally:
        graph.close()
    return {
        "start": entity_key_or_class,
        "neighbors": [
            {"labels": n["labels"], "distance": n["distance"], "node": n["node"]}
            for n in neighbors
        ],
    }


@mcp.tool()
def get_full_document(entity_key: str) -> dict:
    """Merges an entity's base canonical article with everything that
    extends or relates to it into one persona-readable document — e.g.
    'products.rtgs' returns the RTGS base rules plus every approved country
    overlay (India, UK...) as one document, not separate chunks the agent
    has to stitch together itself.

    Args:
        entity_key: the canonical entity key, e.g. 'products.rtgs', 'payments.settlement'
    """
    graph = GraphBuilder()
    try:
        doc = build_full_document(graph, WikiRepo(), entity_key)
    finally:
        graph.close()
    if doc is None:
        return {"error": f"no canonical article for entity_key={entity_key!r}"}
    return {
        "root_entity_key": doc.root_entity_key,
        "sections": [
            {"role": s.role, "entity_key": s.entity_key, "title": s.title,
             "approved_by": s.approved_by, "version": s.version, "relationship": s.relationship}
            for s in doc.sections
        ],
        "merged_markdown": doc.merged_markdown,
    }


@mcp.tool()
def prioritize_backlog() -> dict:
    """PM-facing prioritization: ranks every known business entity by a
    criticality score composed from graph blast radius, incident frequency,
    regulatory/product linkage, and open work-item count — all evidence already
    in the knowledge graph, never hand-asserted. Use this to answer 'what should
    we work on first' from the same governed knowledge base every other agent reads.
    """
    graph = GraphBuilder()
    try:
        glossary = Glossary()
        wiki = WikiRepo()
        entity_keys = {a.get("entity_key") for a in wiki.list_articles() if a.get("entity_key")}
        scores = []
        for key in entity_keys:
            component = graph.implemented_by_name(key)
            scores.append(compute_criticality(graph, key, glossary.label(key) or key, component))
        scores.sort(key=lambda s: -s.score)
    finally:
        graph.close()
    return {"ranked": [s.model_dump() for s in scores]}


@mcp.tool()
def build_brd(product_code: str) -> dict:
    """PO tool — synthesizes a Business Requirements Document for one
    product from every approved Confluence-sourced article about it: base
    rules plus every approved country/jurisdiction overlay (e.g. RTGS ->
    India + UK), or a single Global section for products with no overlay
    by design (e.g. BT). This is what a PO builds from before a BA derives
    epics/stories/features via get_context(intent="spec-authoring").

    Args:
        product_code: e.g. "RTGS", "BT", "FAST-SG"
    """
    from pipeline.governance.wiki_publish import WikiRepo
    from pipeline.serving.synthesis import build_brd as _build_brd, render_brd_markdown
    graph = GraphBuilder()
    try:
        doc = _build_brd(graph, WikiRepo(), product_code, env="production")
    finally:
        graph.close()
    if doc is None:
        return {"error": f"no approved product content for product_code={product_code!r}"}
    doc["markdown"] = render_brd_markdown(doc)
    return doc


@mcp.tool()
def get_chaptered_document(entity_key: str, intent: str = "architecture-review") -> dict:
    """Architect tool — the same base+overlay+related gathering as
    get_full_document, but regrouped into named chapters by viewpoint
    (default: Chapter 1 conceptual change, Chapter 2 business flows,
    Chapter 3 detailed technical flows), per the given intent policy's
    `sections` config in pipeline/serving/policies/.

    Args:
        entity_key: the canonical entity key, e.g. 'payments.settlement'
        intent: which policy's 'sections' config defines the chapters (default architecture-review)
    """
    from pipeline.governance.wiki_publish import WikiRepo
    from pipeline.serving.context_builder import _POLICIES
    from pipeline.serving.synthesis import build_chaptered_document, render_chaptered_markdown
    policy = _POLICIES.get(intent)
    if policy is None or not policy.get("sections"):
        return {"error": f"policy {intent!r} has no 'sections' configured for chaptering"}
    graph = GraphBuilder()
    try:
        doc = build_chaptered_document(graph, WikiRepo(), entity_key, policy["sections"], env="production")
    finally:
        graph.close()
    if doc is None:
        return {"error": f"no canonical article for entity_key={entity_key!r}"}
    doc["markdown"] = render_chaptered_markdown(doc)
    return doc


@mcp.tool()
def code_delta_map(work_item_id: str) -> dict:
    """Developer tool — for one story/feature, which of its extracted
    dependencies already have matching code in the graph ('reusable') versus
    which appear to need new code ('delta'). Graph evidence only (matching
    against existing CodeClass nodes), no LLM judgment call, same
    evidentiary standard as prioritize_backlog's criticality scoring.

    Args:
        work_item_id: the ADO work item id, e.g. a story or feature id
    """
    from pipeline.serving.synthesis import build_code_delta_map
    graph = GraphBuilder()
    try:
        result = build_code_delta_map(graph, work_item_id, env="production")
    finally:
        graph.close()
    if result is None:
        return {"error": f"no WorkItem with id={work_item_id!r}"}
    return result


@mcp.tool()
def browse_knowledge_base(persona: str | None = None, product_code: str | None = None,
                            product_country: str | None = None, source_type: str | None = None,
                            text: str | None = None, page: int = 0, page_size: int = 25) -> dict:
    """Full knowledge-base inventory — every entry, not just what's relevant to
    one query. Includes human-reviewed narrative articles *and* auto-indexed
    structured/telemetry objects (Git classes, DB tables, Swagger endpoints,
    product catalog, log signatures) that never go through review. Filterable
    by persona (resolves to that persona's governed viewpoint set), product
    code, and country all at once, e.g. "everything the Developer persona has
    for RTGS x India".

    Args:
        persona: optional, one of ba, architect, designer, developer, tester, sre, pm
        product_code: optional exact product code filter, e.g. "RTGS"
        product_country: optional exact country filter, e.g. "IN"
        source_type: optional, one of ado, confluence, git, db_schema, swagger,
            plantuml, runbook, logs, product_catalog
        text: optional free-text filter
        page: zero-based page index
        page_size: results per page (default 25)
    """
    from pipeline.config import settings
    from pipeline.indexing import es_index

    if persona is not None and persona not in VALID_ROLES:
        return {"error": f"persona must be one of {VALID_ROLES}"}
    client = es_index.get_client()
    filters: dict = {}
    if source_type:
        filters["source_type"] = source_type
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
    result = es_index.list_all(client, settings.es_index_prod, filters=filters or None,
                                 text=text, page=page, page_size=page_size)
    result["persona_viewpoints"] = persona_viewpoints
    return result


@mcp.tool()
def cache_stats() -> dict:
    """In-memory context cache status — entry count and the current
    kb_version (bumped, and the cache cleared, on every new approval or
    promotion, so cached bundles are never served after knowledge changes)."""
    return kb_cache.stats()


if __name__ == "__main__":
    mcp.run()
