#!/usr/bin/env python3
"""
Download h5ad assets from a CELLxGENE Discover collection.

Examples:
  # List HLCA datasets
  python scripts/download_cellxgene_collection.py \
    --collection 6f6d381a-7701-4781-935c-db10d30de293 \
    --list

  # Download HLCA dataset whose title contains "core"
  python scripts/download_cellxgene_collection.py \
    --collection 6f6d381a-7701-4781-935c-db10d30de293 \
    --keyword core \
    --out data/hlca

  # List Tabula Sapiens datasets
  python scripts/download_cellxgene_collection.py \
    --collection e5f58829-1a66-40b5-a624-9046778e74f5 \
    --list

  # Download Tabula Sapiens skin dataset if title contains "skin"
  python scripts/download_cellxgene_collection.py \
    --collection e5f58829-1a66-40b5-a624-9046778e74f5 \
    --keyword skin \
    --out data/tabula_sapiens
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import requests


API = "https://api.cellxgene.cziscience.com/curation/v1/collections/{collection_id}"


def safe_name(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def get_collection(collection_id: str) -> dict[str, Any]:
    url = API.format(collection_id=collection_id)
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def get_h5ad_asset(dataset: dict[str, Any]) -> dict[str, Any] | None:
    for asset in dataset.get("assets", []):
        filetype = str(asset.get("filetype", "")).lower()
        if filetype == "h5ad":
            return asset
    return None


def list_datasets(collection: dict[str, Any]) -> None:
    print(f"Collection: {collection.get('name', '')}")
    print(f"Collection ID: {collection.get('collection_id', '')}")
    print()

    for i, ds in enumerate(collection.get("datasets", []), start=1):
        title = ds.get("title", "")
        dataset_id = ds.get("dataset_id", "")
        cell_count = ds.get("cell_count", "NA")
        asset = get_h5ad_asset(ds)
        has_h5ad = asset is not None

        print(f"[{i}] {title}")
        print(f"    dataset_id: {dataset_id}")
        print(f"    cell_count: {cell_count}")
        print(f"    h5ad: {has_h5ad}")
        print()


def download_file(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    headers = {}
    mode = "wb"
    existing = out_path.stat().st_size if out_path.exists() else 0

    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"Resuming from {existing} bytes")

    with requests.get(url, stream=True, headers=headers, timeout=60) as r:
        if r.status_code not in (200, 206):
            r.raise_for_status()

        total = r.headers.get("Content-Length")
        print(f"Downloading to: {out_path}")
        print(f"Content-Length: {total}")

        with open(out_path, mode) as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", required=True, help="CELLxGENE collection ID")
    parser.add_argument("--keyword", default=None, help="Download datasets whose title contains this keyword")
    parser.add_argument("--out", default="data/cellxgene_downloads", help="Output directory")
    parser.add_argument("--list", action="store_true", help="Only list datasets")
    args = parser.parse_args()

    collection = get_collection(args.collection)

    if args.list:
        list_datasets(collection)
        return

    if not args.keyword:
        print("ERROR: provide --keyword or use --list first.", file=sys.stderr)
        sys.exit(1)

    keyword = args.keyword.lower()
    outdir = Path(args.out)

    matched = []
    for ds in collection.get("datasets", []):
        title = ds.get("title", "")
        if keyword in title.lower():
            matched.append(ds)

    if not matched:
        print(f"No dataset title matched keyword: {args.keyword}", file=sys.stderr)
        list_datasets(collection)
        sys.exit(1)

    for ds in matched:
        title = ds.get("title", "")
        dataset_id = ds.get("dataset_id", "")
        asset = get_h5ad_asset(ds)

        if asset is None:
            print(f"Skipping {title}: no h5ad asset")
            continue

        url = asset.get("url")
        if not url:
            print(f"Skipping {title}: h5ad asset has no URL")
            continue

        fname = f"{safe_name(title)}__{dataset_id}.h5ad"
        out_path = outdir / fname

        print(f"\nDataset: {title}")
        print(f"Dataset ID: {dataset_id}")
        download_file(url, out_path)


if __name__ == "__main__":
    main()