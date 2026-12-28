"""Download hard-negative hand gestures (one, three, four) from HaGRID into the 'none' class."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import pandas as pd
from tqdm import tqdm

from data.hand_features import HandExtractor

REPO_ID = "ntsrigaud/hagrid-subset"
NEG_LABELS = ["one", "three", "four"]


def download_file(rel_path: str, dest_path: Path, endpoint: str) -> tuple[bool, str]:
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
    parser = argparse.ArgumentParser(description="Download hard negatives into none class.")
    parser.add_argument("--per-class", type=int, default=120, help="Images per negative gesture.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--endpoint",
        type=str,
        default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
    )
    args = parser.parse_args()

    ann_df = pd.read_csv("data/hagrid_annotations.csv")
    sub = ann_df[ann_df["label"].isin(NEG_LABELS)].copy()

    # Stratified sample per (label, split) preserving train/val/test ratios
    parts = []
    for neg_lbl, grp in sub.groupby("label"):
        for sp, sp_grp in grp.groupby("split"):
            ratio = len(sp_grp) / len(grp)
            n = max(1, int(round(args.per_class * ratio)))
            parts.append(sp_grp.sample(n=min(n, len(sp_grp)), random_state=42))
    sampled = pd.concat(parts, ignore_index=True)

    raw_dir = Path("data/raw/hagrid_neg")
    tasks = []
    rows_meta = []
    for _, row in sampled.iterrows():
        rel_path = str(row["image_path"])
        sp = str(row["split"])
        neg_lbl = str(row["label"])
        dest = raw_dir / sp / neg_lbl / Path(rel_path).name
        tasks.append((rel_path, dest))
        rows_meta.append((dest, sp, neg_lbl))

    print(f"Downloading {len(tasks)} hard-negative images ({NEG_LABELS})...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_file, rel_p, dst, args.endpoint) for rel_p, dst in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="Downloading Negatives"):
            f.result()

    # Extract MediaPipe features and save crops
    dataset_csv = Path("data/processed/dataset.csv")
    existing_df = pd.read_csv(dataset_csv)
    # Remove any previously appended hagrid_neg rows to keep script idempotent
    existing_df = existing_df[existing_df["source"] != "hagrid_neg"].reset_index(drop=True)

    crops_root = Path("data/processed/crops")
    feat_cols = [f"f{i}" for i in range(63)]
    extractor = HandExtractor()
    new_rows = []
    skipped = 0

    try:
        for i, (dest, sp, neg_lbl) in enumerate(tqdm(rows_meta, desc="Extracting Negatives")):
            if not dest.exists():
                skipped += 1
                continue
            bgr = cv2.imread(str(dest))
            if bgr is None:
                skipped += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feat, crop_rgb, _, has_hand = extractor.extract(rgb, crop_size=224)
            if not has_hand:
                # We specifically want hand-present hard negatives (one/three/four)
                skipped += 1
                continue

            sample_id = f"neg_{neg_lbl}_{i:04d}_{dest.stem[:8]}"
            crop_dir = crops_root / sp / "none"
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_path = crop_dir / f"{sample_id}.jpg"
            cv2.imwrite(str(crop_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))

            rec = {
                "sample_id": sample_id,
                "split": sp,
                "label": "none",
                "source": "hagrid_neg",
                "group_id": f"hagrid_neg_{sp}_{neg_lbl}_{dest.stem}",
                "has_hand": int(has_hand),
                "orig_path": dest.as_posix(),
                "crop_path": crop_path.as_posix(),
            }
            for col, val in zip(feat_cols, feat.tolist()):
                rec[col] = round(val, 6)
            new_rows.append(rec)
    finally:
        extractor.close()

    neg_df = pd.DataFrame(new_rows)
    merged = pd.concat([existing_df, neg_df], ignore_index=True)
    merged.to_csv(dataset_csv, index=False)

    print(f"\nAppended {len(neg_df)} hand-present hard negatives (skipped {skipped}).")
    print(pd.crosstab(merged["label"], merged["split"]))


if __name__ == "__main__":
    main()
