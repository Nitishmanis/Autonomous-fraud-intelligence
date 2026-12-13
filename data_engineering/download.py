"""Reproducible acquisition of the SynSEPA dataset from Hugging Face Hub."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "EpiphanyTech/SynSEPA"
DEFAULT_LICENSE = "CC-BY-4.0"
DEFAULT_SOURCE_URL = "https://huggingface.co/datasets/EpiphanyTech/SynSEPA"


@dataclass
class DownloadedFileRecord:
    """Metadata and integrity checksum for a downloaded dataset artifact."""

    filename: str
    local_path: str
    role: str
    size_bytes: int
    sha256: str


@dataclass
class DatasetManifest:
    """Provenance record for the downloaded SynSEPA dataset."""

    repo_id: str
    revision: str
    license: str
    source_url: str
    downloaded_at_utc: str
    files: list[DownloadedFileRecord]


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _classify_repo_file(filename: str) -> str | None:
    """Identify whether a Hugging Face repo file is transactions, accounts, or other data."""
    lower = filename.lower()
    if not (lower.endswith(".csv") or lower.endswith(".parquet")):
        return None
    if "account" in lower:
        return "accounts"
    if "synsep" in lower or "transaction" in lower or "txn" in lower or "dataset" in lower:
        return "transactions"
    return "other_tabular"


def download_synsepa(
    raw_dir: str | Path = "data/raw",
    repo_id: str = DEFAULT_REPO_ID,
    token: str | None = None,
    force_download: bool = False,
) -> DatasetManifest:
    """Download SynSEPA transactions and account metadata from Hugging Face Hub.

    Files are cached locally inside ``raw_dir`` and recorded with commit revision,
    license, source URL, and SHA-256 checksums in ``dataset_manifest.json``.
    """
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_path / "dataset_manifest.json"

    if manifest_path.exists() and not force_download:
        existing = load_manifest(manifest_path)
        if all(Path(f.local_path).exists() for f in existing.files):
            logger.info("Using cached SynSEPA files from %s (revision %s)", raw_path, existing.revision)
            return existing

    api = HfApi(token=token)
    dataset_info = api.dataset_info(repo_id=repo_id)
    revision = dataset_info.sha or "main"
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)

    downloaded_records: list[DownloadedFileRecord] = []
    for repo_file in repo_files:
        role = _classify_repo_file(repo_file)
        if role is None:
            continue

        logger.info("Downloading %s (%s) from %s@%s", repo_file, role, repo_id, revision)
        cached_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=repo_file,
                repo_type="dataset",
                revision=revision,
                local_dir=str(raw_path),
                token=token,
                force_download=force_download,
            )
        )
        downloaded_records.append(
            DownloadedFileRecord(
                filename=repo_file,
                local_path=str(cached_path),
                role=role,
                size_bytes=cached_path.stat().st_size,
                sha256=compute_sha256(cached_path),
            )
        )

    if not any(r.role == "transactions" for r in downloaded_records):
        other_tabular = [r for r in downloaded_records if r.role == "other_tabular"]
        if other_tabular:
            largest = max(other_tabular, key=lambda r: r.size_bytes)
            largest.role = "transactions"
        else:
            raise FileNotFoundError(
                f"No transaction dataset file found in {repo_id}. Repo files: {repo_files}"
            )

    manifest = DatasetManifest(
        repo_id=repo_id,
        revision=revision,
        license=DEFAULT_LICENSE,
        source_url=DEFAULT_SOURCE_URL,
        downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
        files=downloaded_records,
    )
    manifest_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    logger.info("Saved SynSEPA dataset manifest to %s", manifest_path)
    return manifest


def load_manifest(manifest_path: str | Path = "data/raw/dataset_manifest.json") -> DatasetManifest:
    """Load an existing dataset manifest JSON file."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    files = [DownloadedFileRecord(**entry) for entry in raw["files"]]
    return DatasetManifest(
        repo_id=raw["repo_id"],
        revision=raw["revision"],
        license=raw["license"],
        source_url=raw["source_url"],
        downloaded_at_utc=raw["downloaded_at_utc"],
        files=files,
    )


def resolve_raw_file_paths(manifest: DatasetManifest) -> dict[str, Path]:
    """Return resolved local paths keyed by role ('transactions', 'accounts')."""
    resolved: dict[str, Path] = {}
    for record in manifest.files:
        if record.role in {"transactions", "accounts"} and record.role not in resolved:
            resolved[record.role] = Path(record.local_path)
    return resolved


def manifest_to_dict(manifest: DatasetManifest) -> dict[str, Any]:
    """Serialize DatasetManifest to a plain dictionary."""
    return asdict(manifest)
