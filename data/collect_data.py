"""Interactive OpenCV webcam data collection script for Rock-Paper-Scissors."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

CLASSES = ["rock", "paper", "scissors", "none"]
KEY_TO_CLASS = {
    ord("1"): "rock",
    ord("2"): "paper",
    ord("3"): "scissors",
    ord("4"): "none",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect local webcam gesture samples.")
    parser.add_argument("--user", type=str, required=True, help="Collector ID, e.g. memberA")
    parser.add_argument("--session", type=str, default="s1", help="Session ID, e.g. s1")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/local"),
        help="Directory to save captured frames",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/local_manifest.csv"),
        help="Manifest CSV to append captured samples",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.15,
        help="Seconds between frames in burst mode",
    )
    args = parser.parse_args()

    group_id = f"{args.user}_{args.session}"
    session_dir = args.out_dir / group_id
    for cls in CLASSES:
        (session_dir / cls).mkdir(parents=True, exist_ok=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.manifest.exists() or args.manifest.stat().st_size == 0

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    current_class = "rock"
    burst = False
    last_save = 0.0
    counts = {cls: len(list((session_dir / cls).glob("*.jpg"))) for cls in CLASSES}

    print("Controls: [1] rock  [2] paper  [3] scissors  [4] none")
    print("          [Space] toggle burst capture  [s] single capture  [q] quit")

    with open(args.manifest, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "label", "split", "source", "group_id"]
        )
        if write_header:
            writer.writeheader()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()
            should_save = burst and (now - last_save >= args.interval)

            key = cv2.waitKey(1) & 0xFF
            if key in KEY_TO_CLASS:
                current_class = KEY_TO_CLASS[key]
            elif key == ord(" "):
                burst = not burst
            elif key == ord("s"):
                should_save = True
            elif key == ord("q"):
                break

            if should_save:
                ts = int(now * 1000)
                out_path = session_dir / current_class / f"{group_id}_{current_class}_{ts}.jpg"
                cv2.imwrite(str(out_path), frame)
                writer.writerow(
                    {
                        "image_path": out_path.as_posix(),
                        "label": current_class,
                        "split": "",  # assigned later by prepare_dataset.py using group_id
                        "source": "local",
                        "group_id": group_id,
                    }
                )
                f.flush()
                counts[current_class] += 1
                last_save = now

            display = cv2.flip(frame, 1)
            status = "BURST ON" if burst else "PAUSED"
            cv2.putText(
                display,
                f"User: {group_id} | Class: {current_class} | {status}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if burst else (0, 200, 255),
                2,
            )
            cv2.putText(
                display,
                f"Counts R:{counts['rock']} P:{counts['paper']} S:{counts['scissors']} N:{counts['none']}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("RPS Data Collector", display)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Session {group_id} counts: {counts}")


if __name__ == "__main__":
    main()
