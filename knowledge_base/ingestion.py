"""Document loading, recursive text chunking, and persistent ChromaDB ingestion."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from knowledge_base.embeddings import get_embedding_function

logger = logging.getLogger(__name__)

TOPIC_HINTS: dict[str, str] = {
    "01_app_fraud": "app_fraud",
    "02_invoice_fraud": "invoice_bec",
    "03_bank_impersonation": "impersonation_romance",
    "04_xgboost": "xgboost_modeling",
    "05_account_beneficiary": "behaviour_graph",
    "06_isolation_forest": "anomaly_calibration",
    "07_concept_drift": "drift_monitoring",
    "08_cost_sensitive": "governance_thresholds",
}


def _infer_topic(filename: str) -> str:
    lower = filename.lower()
    for prefix, topic in TOPIC_HINTS.items():
        if prefix in lower:
            return topic
    return "general_fraud_research"


def get_chroma_collection(
    chroma_dir: str | Path = "artifacts/chroma_db",
    collection_name: str = "fraud_knowledge_base",
    embedding_model: str = "all-MiniLM-L6-v2",
    prefer_offline_hash: bool | None = None,
) -> chromadb.Collection:
    """Open or create a persistent ChromaDB collection with configured embeddings."""
    path = Path(chroma_dir)
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    emb_fn = get_embedding_function(
        model_name=embedding_model,
        prefer_offline_hash=prefer_offline_hash,
    )
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_knowledge_directory(
    docs_dir: str | Path = "knowledge_base/documents",
    chroma_dir: str | Path = "artifacts/chroma_db",
    collection_name: str = "fraud_knowledge_base",
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    embedding_model: str = "all-MiniLM-L6-v2",
    prefer_offline_hash: bool | None = None,
) -> dict[str, Any]:
    """Load markdown/text documents, chunk recursively, and upsert into ChromaDB."""
    src_path = Path(docs_dir)
    if not src_path.exists():
        raise FileNotFoundError(f"Knowledge documents directory not found: {src_path}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )

    collection = get_chroma_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        embedding_model=embedding_model,
        prefer_offline_hash=prefer_offline_hash,
    )

    doc_files = sorted(
        [p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for file_path in doc_files:
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        first_line = text.splitlines()[0].lstrip("# ").strip()
        source_id = file_path.stem
        topic = _infer_topic(file_path.name)
        chunks = splitter.split_text(text)

        for idx, chunk in enumerate(chunks):
            ids.append(f"{source_id}__chunk_{idx:03d}")
            documents.append(chunk)
            metadatas.append(
                {
                    "source_id": source_id,
                    "filename": file_path.name,
                    "title": first_line[:160],
                    "topic": topic,
                    "doc_type": "curated_research",
                    "chunk_index": idx,
                }
            )

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    logger.info(
        "Ingested %d documents (%d chunks) into ChromaDB collection '%s'",
        len(doc_files),
        len(ids),
        collection_name,
    )
    return {
        "documents_processed": len(doc_files),
        "chunks_upserted": len(ids),
        "collection_name": collection_name,
        "chroma_dir": str(chroma_dir),
    }


def ingest_dynamic_record(
    record_id: str,
    text: str,
    doc_type: str,
    topic: str = "historical_memory",
    extra_metadata: dict[str, Any] | None = None,
    chroma_dir: str | Path = "artifacts/chroma_db",
    collection_name: str = "fraud_knowledge_base",
    prefer_offline_hash: bool | None = None,
) -> str:
    """Store a diagnostic report, experiment summary, or custom document in ChromaDB."""
    collection = get_chroma_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        prefer_offline_hash=prefer_offline_hash,
    )
    meta: dict[str, Any] = {
        "source_id": record_id,
        "filename": f"{record_id}.md",
        "title": record_id,
        "topic": topic,
        "doc_type": doc_type,
        "chunk_index": 0,
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta[k] = v

    collection.upsert(ids=[record_id], documents=[text], metadatas=[meta])
    return record_id
