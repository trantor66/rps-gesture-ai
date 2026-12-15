"""Download the 4-class Rock-Paper-Scissors subset from ntsrigaud/hagrid-subset."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from tqdm import tqdm

REPO_ID = "ntsrigaud/hagrid-subset"
LABEL_MAP = {
    "fist": "rock",
    "palm": "paper",
    "peace": "scissors",
    "no_gesture": "none",
}


def download_file(
    rel_path: str,
    dest_path: Path,
    endpoint: str,
) -> tuple[bool, str]:
    """Download a single file from Hugging Face Hub / mirror if not already present."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True, str(dest_path)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{endpoint.rstrip('/')}/datasets/{REPO_ID}/resolve/main/{rel_path}"
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    try:
        urlretrieve(url, tmp_path)
        tmp_path.replace(dest_path)
        return True, str(dest_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False, f"{rel_path}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download 4-class HaGRID subset.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/hagrid"),
        help="Directory to store downloaded images.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/hagrid_manifest.csv"),
        help="Output CSV manifest path.",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        help="Hugging Face endpoint (default: HF_ENDPOINT or https://hf-mirror.com).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Optional cap per class (0 = download all 800/class).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Number of concurrent download threads.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ann_path = Path("data/hagrid_annotations.csv")
    if not ann_path.exists():
        print(f"Downloading annotations.csv from {args.endpoint}...")
        ok, msg = download_file("annotations.csv", ann_path, args.endpoint)
        if not ok:
            raise RuntimeError(f"Failed to download annotations.csv: {msg}")

    df = pd.read_csv(ann_path)
    sub = df[df["label"].isin(LABEL_MAP.keys())].copy()
    sub["target_label"] = sub["label"].map(LABEL_MAP)

    if args.max_per_class > 0:
        # Stratified cap preserving split proportions
        parts = []
        for lbl, grp in sub.groupby("target_label"):
            if len(grp) > args.max_per_class:
                parts.append(grp.sample(n=args.max_per_class, random_state=42))
            else:
                parts.append(grp)
        sub = pd.concat(parts, ignore_index=True)

    print(f"Target images to prepare: {len(sub)}")
    print(pd.crosstab(sub["target_label"], sub["split"]))

    tasks = []
    manifest_rows = []
    for _, row in sub.iterrows():
        rel_path = str(row["image_path"])
        split = str(row["split"])
        target_label = str(row["target_label"])
        filename = Path(rel_path).name
        dest_path = args.out_dir / split / target_label / filename
        tasks.append((rel_path, dest_path))
        manifest_rows.append(
            {
                "image_path": dest_path.as_posix(),
                "label": target_label,
                "split": split,
                "source": "hagrid",
                "group_id": f"hagrid_{split}_{Path(rel_path).stem}",
            }
        )

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_file, rel_p, dst_p, args.endpoint): rel_p
            for rel_p, dst_p in tasks
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading HaGRID"):
            ok, msg = fut.result()
            if not ok:
                failures.append(msg)

    if failures:
        print(f"Warning: {len(failures)} files failed to download. First 5:")
        for err in failures[:5]:
            print(" ", err)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df = manifest_df[manifest_df["image_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(args.manifest, index=False)
    print(f"Saved manifest with {len(manifest_df)} images to {args.manifest}")


if __name__ == "__main__":
    main()
