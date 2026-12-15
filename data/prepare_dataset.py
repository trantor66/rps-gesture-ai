"""Extract MediaPipe keypoints & hand crops and build leakage-free train/val/test splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from data.hand_features import CLASSES, HandExtractor


def assign_local_splits(df_local: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign train/val/test to local samples grouped by group_id (no session leakage)."""
    if df_local.empty:
        return df_local

    df = df_local.copy()
    groups = df["group_id"].astype(str)
    unique_groups = groups.unique()

    if len(unique_groups) >= 3:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        train_idx, temp_idx = next(gss1.split(df, groups=groups))
        temp_df = df.iloc[temp_idx]
        temp_groups = temp_df["group_id"].astype(str)
        if temp_groups.nunique() >= 2:
            gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
            val_rel, test_rel = next(gss2.split(temp_df, groups=temp_groups))
            df.iloc[train_idx, df.columns.get_loc("split")] = "train"
            df.iloc[temp_idx[val_rel], df.columns.get_loc("split")] = "val"
            df.iloc[temp_idx[test_rel], df.columns.get_loc("split")] = "test"
        else:
            df.iloc[train_idx, df.columns.get_loc("split")] = "train"
            df.iloc[temp_idx, df.columns.get_loc("split")] = "test"
    elif len(unique_groups) == 2:
        g0 = unique_groups[0]
        df["split"] = np.where(groups == g0, "train", "test")
    else:
        df["split"] = "train"

    return df


def make_sample_id(image_path: str, idx: int) -> str:
    h = hashlib.md5(f"{image_path}_{idx}".encode("utf-8")).hexdigest()[:10]
    return f"s_{idx:05d}_{h}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset CSV and hand crops.")
    parser.add_argument(
        "--hagrid-manifest",
        type=Path,
        default=Path("data/raw/hagrid_manifest.csv"),
    )
    parser.add_argument(
        "--local-manifest",
        type=Path,
        default=Path("data/raw/local_manifest.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crop-size", type=int, default=224)
    args = parser.parse_args()

    manifests = []
    if args.hagrid_manifest.exists():
        manifests.append(pd.read_csv(args.hagrid_manifest))
    if args.local_manifest.exists():
        local_df = pd.read_csv(args.local_manifest)
        local_df = assign_local_splits(local_df, seed=args.seed)
        manifests.append(local_df)

    if not manifests:
        raise FileNotFoundError(
            "No manifest found. Run data/download_hagrid.py or data/collect_data.py first."
        )

    raw_df = pd.concat(manifests, ignore_index=True)
    raw_df = raw_df[raw_df["label"].isin(CLASSES)].reset_index(drop=True)

    crops_root = args.out_dir / "crops"
    crops_root.mkdir(parents=True, exist_ok=True)

    extractor = HandExtractor()
    rows = []
    dropped_no_hand = {c: 0 for c in CLASSES}
    unreadable = 0

    feat_cols = [f"f{i}" for i in range(63)]

    try:
        for idx, row in tqdm(raw_df.iterrows(), total=len(raw_df), desc="Extracting MediaPipe"):
            img_path = Path(str(row["image_path"]))
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                unreadable += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            label = str(row["label"])
            split = str(row["split"])

            feat, crop_rgb, _, has_hand = extractor.extract(rgb, crop_size=args.crop_size)

            # Drop gesture images where MediaPipe cannot detect a hand (avoids all-zero label noise)
            if label != "none" and not has_hand:
                dropped_no_hand[label] += 1
                continue

            sample_id = make_sample_id(str(img_path), idx)
            crop_dir = crops_root / split / label
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_path = crop_dir / f"{sample_id}.jpg"
            cv2.imwrite(str(crop_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))

            record = {
                "sample_id": sample_id,
                "split": split,
                "label": label,
                "source": str(row["source"]),
                "group_id": str(row["group_id"]),
                "has_hand": int(has_hand),
                "orig_path": img_path.as_posix(),
                "crop_path": crop_path.as_posix(),
            }
            for col, val in zip(feat_cols, feat.tolist()):
                record[col] = round(val, 6)
            rows.append(record)
    finally:
        extractor.close()

    out_df = pd.DataFrame(rows)
    out_csv = args.out_dir / "dataset.csv"
    out_df.to_csv(out_csv, index=False)

    # Verify zero group_id overlap across splits
    split_groups = {
        sp: set(grp["group_id"].unique()) for sp, grp in out_df.groupby("split")
    }
    overlap_tv = len(split_groups.get("train", set()) & split_groups.get("val", set()))
    overlap_tt = len(split_groups.get("train", set()) & split_groups.get("test", set()))
    overlap_vt = len(split_groups.get("val", set()) & split_groups.get("test", set()))

    stats = {
        "total_samples": int(len(out_df)),
        "unreadable_images": int(unreadable),
        "dropped_no_hand": dropped_no_hand,
        "split_counts": pd.crosstab(out_df["label"], out_df["split"]).to_dict(),
        "group_overlap": {
            "train_val": overlap_tv,
            "train_test": overlap_tt,
            "val_test": overlap_vt,
        },
    }
    stats_path = args.out_dir / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(out_df)} samples to {out_csv}")
    print("Split distribution:")
    print(pd.crosstab(out_df["label"], out_df["split"]))
    print(f"Dropped (no hand detected): {dropped_no_hand}")
    print(f"Group overlap across splits: {stats['group_overlap']}")


if __name__ == "__main__":
    main()
