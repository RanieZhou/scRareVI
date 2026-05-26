#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import requests


API = "https://api.cellxgene.cziscience.com/curation/v1/collections/{collection_id}"


def safe_name(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", required=True)
    parser.add_argument("--keyword", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    collection_url = API.format(collection_id=args.collection)
    data = requests.get(collection_url, timeout=60).json()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    matched = [
        ds for ds in data["datasets"]
        if args.keyword.lower() in ds.get("title", "").lower()
    ]

    if not matched:
        raise RuntimeError(f"No dataset matched keyword: {args.keyword}")

    for ds in matched:
        title = ds.get("title", "")
        dataset_id = ds.get("dataset_id", "")

        h5ad_assets = [
            asset for asset in ds.get("assets", [])
            if asset.get("filetype", "").lower() == "h5ad"
        ]

        if not h5ad_assets:
            print(f"No h5ad asset for {title}")
            continue

        url = h5ad_assets[0]["url"]

        if args.name:
            filename = args.name
        else:
            filename = f"{safe_name(title)}__{dataset_id}.h5ad"

        print(f"Dataset: {title}")
        print(f"Dataset ID: {dataset_id}")
        print(f"Output: {outdir / filename}")

        cmd = [
            "aria2c",
            "-c",
            "-x", "8",
            "-s", "8",
            "--max-tries=0",
            "--retry-wait=10",
            url,
            "-d", str(outdir),
            "-o", filename,
        ]

        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()