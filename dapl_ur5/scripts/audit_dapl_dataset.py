#!/usr/bin/env python3
"""Audit a Hugging Face/local DAPL dataset without downloading large assets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dapl_ur5.dataset_contract import audit_file_listing, validate_npz_record  # noqa: E402


DEFAULT_REPO = "Steve3zz/DAPL-dataset"


def fetch_huggingface_metadata(repo_id: str) -> dict:
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    request = Request(url, headers={"User-Agent": "dapl-ur5-dataset-audit/0.1"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def audit_metadata(metadata: dict) -> dict:
    file_names = [item["rfilename"] for item in metadata.get("siblings", [])]
    report = audit_file_listing(file_names).as_dict()
    report.update(
        {
            "source": "HUGGING_FACE_API_METADATA_ONLY",
            "repo_id": metadata.get("id"),
            "sha": metadata.get("sha"),
            "last_modified": metadata.get("lastModified"),
            "private": metadata.get("private"),
            "gated": metadata.get("gated"),
            "used_storage_bytes": metadata.get("usedStorage"),
            "large_files_downloaded": False,
        }
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--metadata-json", type=Path)
    source.add_argument("--local-root", type=Path)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--transition-npz", type=Path)
    parser.add_argument("--require-ur5-policy", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.local_root is not None:
        names = [str(path.relative_to(args.local_root)) for path in args.local_root.rglob("*") if path.is_file()]
        report = audit_file_listing(names).as_dict()
        report["source"] = str(args.local_root.resolve())
    else:
        if args.metadata_json is not None:
            metadata = json.loads(args.metadata_json.read_text(encoding="utf-8"))
        else:
            metadata = fetch_huggingface_metadata(args.repo_id)
        report = audit_metadata(metadata)

    if args.transition_npz is not None:
        report["transition_validation"] = validate_npz_record(
            args.transition_npz,
            require_policy=args.require_ur5_policy,
        )

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
