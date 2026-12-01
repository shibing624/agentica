#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download AgentIF-OneDay dataset and attachments from Hugging Face.

Stores files under ``evaluation/data/agentif_oneday/`` (gitignored):
  - data.jsonl
  - Attachments/Questions/<filename>
  - Attachments/Reference_answer/<filename>
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "evaluation" / "data" / "agentif_oneday"
HF_REPO_ID = "xbench/AgentIF-OneDay"


def hf_base_url() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _hf_headers() -> Dict[str, str]:
    headers = {"User-Agent": "agentica-benchmark/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _raw_file_url(rel_path: str) -> str:
    quoted = quote(rel_path.lstrip("/"), safe="/")
    return f"{hf_base_url()}/datasets/{HF_REPO_ID}/resolve/main/{quoted}"


def _tree_api_url(rel_dir: str) -> str:
    quoted = quote(rel_dir.lstrip("/"), safe="/")
    return f"{hf_base_url()}/api/datasets/{HF_REPO_ID}/tree/main/{quoted}"


def download_hf_file(rel_path: str, dest: Path, *, timeout: int = 120) -> Tuple[str, bool, int]:
    """Download one file from Hugging Face unless already present and non-empty.

    Returns ``(rel_path, downloaded_now, size_bytes)``.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return rel_path, False, dest.stat().st_size

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = Request(_raw_file_url(rel_path), headers=_hf_headers())
    with urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)
    return rel_path, True, dest.stat().st_size


def list_hf_dir(rel_dir: str, *, timeout: int = 60) -> List[Dict]:
    """List files in a Hugging Face dataset subdirectory via the tree API."""
    req = Request(_tree_api_url(rel_dir), headers=_hf_headers())
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _convert_upstream_filename(filename: str) -> str:
    """Match upstream AgentIF-OneDay dot-to-underscore filename convention."""
    if not filename or "." not in filename:
        return filename
    stem, ext = filename.rsplit(".", 1)
    if ext and "." not in ext:
        return f"{stem.replace('.', '_')}.{ext}"
    return filename.replace(".", "_")


def _resolve_remote_paths(
    wanted_filenames: Iterable[str],
    remote_entries: Sequence[Dict],
) -> List[str]:
    by_name = {
        Path(entry["path"]).name: entry["path"]
        for entry in remote_entries
        if entry.get("type") == "file" and entry.get("path")
    }
    resolved: List[str] = []
    seen: Set[str] = set()
    for name in wanted_filenames:
        candidate = by_name.get(name) or by_name.get(_convert_upstream_filename(name))
        if candidate and candidate not in seen:
            seen.add(candidate)
            resolved.append(candidate)
    return resolved


def ensure_data_jsonl(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Ensure ``data.jsonl`` exists locally and return its path."""
    dest = data_dir / "data.jsonl"
    download_hf_file("data.jsonl", dest)
    return dest


def load_raw_questions(data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict]:
    jsonl_path = ensure_data_jsonl(data_dir)
    rows: List[Dict] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def download_agentif_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    question_ids: Optional[Sequence[str]] = None,
    include_reference_attachments: bool = True,
    workers: int = 6,
) -> Dict[str, int]:
    """Download ``data.jsonl`` and required attachments into ``data_dir``."""
    rows = load_raw_questions(data_dir)
    if question_ids:
        wanted_ids = set(question_ids)
        rows = [r for r in rows if r.get("question_id") in wanted_ids]

    q_names: List[str] = []
    ref_names: List[str] = []
    for row in rows:
        q_names.extend(row.get("attachment_filenames") or [])
        if include_reference_attachments:
            ref_names.extend(row.get("reference_answer_attachment_filenames") or [])

    remote_paths: List[str] = []
    if q_names:
        q_tree = list_hf_dir("Attachments/Questions")
        remote_paths.extend(_resolve_remote_paths(q_names, q_tree))
    if ref_names:
        ref_tree = list_hf_dir("Attachments/Reference_answer")
        remote_paths.extend(_resolve_remote_paths(ref_names, ref_tree))

    downloaded = 0
    skipped = 0
    failed = 0
    total_bytes = 0

    if remote_paths:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                pool.submit(download_hf_file, rel_path, data_dir / rel_path): rel_path
                for rel_path in remote_paths
            }
            for fut in as_completed(futures):
                rel_path = futures[fut]
                try:
                    _, did_download, size = fut.result()
                    total_bytes += size
                    if did_download:
                        downloaded += 1
                    else:
                        skipped += 1
                except Exception as exc:
                    failed += 1
                    print(f"[WARN] Failed to download {rel_path}: {exc}")

    return {
        "questions": len(rows),
        "attachments_targeted": len(remote_paths),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AgentIF-OneDay dataset from Hugging Face")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--question-ids",
        default="",
        help="Comma-separated question_ids to download attachments for (empty = all)",
    )
    parser.add_argument("--no-reference", action="store_true", help="Skip Reference_answer attachments")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    qids = [x.strip() for x in args.question_ids.split(",") if x.strip()] or None
    stats = download_agentif_dataset(
        args.data_dir,
        question_ids=qids,
        include_reference_attachments=not args.no_reference,
        workers=args.workers,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
