"""Semantic RAG retrieval with metadata filtering and explicit source attribution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from knowledge_base.ingestion import get_chroma_collection, ingest_knowledge_directory

DYNAMIC_DOC_TYPES = {"diagnostic_report", "experiment_result", "hypothesis", "research_report"}


def ensure_knowledge_base_populated(
    docs_dir: str | Path = "knowledge_base/documents",
    chroma_dir: str | Path = "artifacts/chroma_db",
    collection_name: str = "fraud_knowledge_base",
    prefer_offline_hash: bool | None = None,
) -> None:
    """Ensure curated documents are indexed in ChromaDB (even if dynamic memory already exists)."""
    col = get_chroma_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        prefer_offline_hash=prefer_offline_hash,
    )
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        return

    if col.count() == 0:
        ingest_knowledge_directory(
            docs_dir=docs_dir,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            prefer_offline_hash=prefer_offline_hash,
        )
        return

    expected_stems = {p.stem for p in docs_path.glob("*.md")} | {p.stem for p in docs_path.glob("*.txt")}
    if expected_stems:
        existing = col.get(include=["metadatas"])
        existing_sources = {
            str((m or {}).get("source_id", ""))
            for m in (existing.get("metadatas") or [])
        }
        if not (expected_stems & existing_sources):
            ingest_knowledge_directory(
                docs_dir=docs_dir,
                chroma_dir=chroma_dir,
                collection_name=collection_name,
                prefer_offline_hash=prefer_offline_hash,
            )


def search_knowledge_base(
    query: str,
    top_k: int = 4,
    topic: str | None = None,
    doc_type: str | None = None,
    chroma_dir: str | Path = "artifacts/chroma_db",
    collection_name: str = "fraud_knowledge_base",
    prefer_offline_hash: bool | None = None,
    exclude_historical_memory: bool = False,
) -> list[dict[str, Any]]:
    """Query ChromaDB semantically with optional metadata filters and source citations."""
    ensure_knowledge_base_populated(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        prefer_offline_hash=prefer_offline_hash,
    )
    col = get_chroma_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        prefer_offline_hash=prefer_offline_hash,
    )
    total_docs = col.count()
    if total_docs == 0:
        return []

    where_clauses: list[dict[str, Any]] = []
    if topic:
        where_clauses.append({"topic": topic})
    elif exclude_historical_memory and not doc_type:
        where_clauses.append({"topic": {"$ne": "historical_memory"}})
    if doc_type:
        where_clauses.append({"doc_type": doc_type})

    where: dict[str, Any] | None = None
    if len(where_clauses) == 1:
        where = where_clauses[0]
    elif len(where_clauses) > 1:
        where = {"$and": where_clauses}

    if where is not None:
        matching_ids = col.get(where=where, include=[]).get("ids") or []
        available = len(matching_ids)
    else:
        available = total_docs

    if available == 0:
        return []

    fetch_k = min(max(top_k * 3, top_k), available) if exclude_historical_memory else min(top_k, available)
    res = col.query(
        query_texts=[query],
        n_results=fetch_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    hits: list[dict[str, Any]] = []
    for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
        meta = meta or {}
        src_id = str(meta.get("source_id", chunk_id))
        d_type = str(meta.get("doc_type", ""))
        d_topic = str(meta.get("topic", ""))
        if exclude_historical_memory and (
            d_topic == "historical_memory"
            or d_type in DYNAMIC_DOC_TYPES
            or src_id.startswith(("diag_", "exp_"))
        ):
            continue

        similarity = round(max(0.0, 1.0 - float(dist)), 4)
        hits.append(
            {
                "chunk_id": chunk_id,
                "source_id": src_id,
                "title": meta.get("title", ""),
                "topic": d_topic,
                "doc_type": d_type,
                "similarity": similarity,
                "content": doc_text,
            }
        )
        if len(hits) >= top_k:
            break
    return hits


def list_indexed_documents(
    chroma_dir: str | Path = "artifacts/chroma_db",
    collection_name: str = "fraud_knowledge_base",
    prefer_offline_hash: bool | None = None,
) -> list[dict[str, Any]]:
    """List distinct indexed source documents in the ChromaDB knowledge base."""
    ensure_knowledge_base_populated(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        prefer_offline_hash=prefer_offline_hash,
    )
    col = get_chroma_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        prefer_offline_hash=prefer_offline_hash,
    )
    data = col.get(include=["metadatas"])
    seen: dict[str, dict[str, Any]] = {}
    for meta in data.get("metadatas") or []:
        meta = meta or {}
        sid = str(meta.get("source_id", "unknown"))
        if sid not in seen:
            seen[sid] = {
                "source_id": sid,
                "title": meta.get("title", sid),
                "topic": meta.get("topic", ""),
                "doc_type": meta.get("doc_type", ""),
                "chunks": 1,
            }
        else:
            seen[sid]["chunks"] += 1
    return sorted(seen.values(), key=lambda d: d["source_id"])