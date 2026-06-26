import sys

import cv2
import pandas as pd
from tqdm import tqdm

from config import CHECK_REPORT_CSV, DATASET_INDEX_CSV, METADATA_DIR


REQUIRED_COLUMNS = {
    "video_id",
    "video_path",
    "class_name",
    "label",
    "split",
    "source",
    "accident_start_frame",
    "frame_labels",
    "startframe",
    "youtube_id",
    "timing",
    "weather",
    "ego_involve",
}


def inspect_video(video_path: str) -> tuple[bool, int, float, str]:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        return False, 0, 0.0, "OpenCV could not open video"

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    ok, _ = capture.read()
    capture.release()

    if frame_count <= 0:
        return False, frame_count, fps, "Invalid frame count"
    if not ok:
        return False, frame_count, fps, "Could not read first frame"
    return True, frame_count, fps, ""


def validate_index(df: pd.DataFrame) -> list[str]:
    errors = []
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        errors.append(f"Missing columns: {sorted(missing_columns)}")

    if not df["label"].isin([0, 1]).all():
        errors.append("Labels must be only 0 or 1")
    if not set(df["split"]).issubset({"train", "val", "test"}):
        errors.append("Split values must be train, val, or test")
    if df["video_id"].duplicated().any():
        errors.append("Duplicate video_id values found")

    leakage = []
    for video_id, group in df.groupby("video_id"):
        splits = set(group["split"])
        if len(splits) > 1:
            leakage.append((video_id, sorted(splits)))
    if leakage:
        errors.append(f"Video IDs present in multiple splits: {leakage[:10]}")

    return errors


def main() -> None:
    if not DATASET_INDEX_CSV.exists():
        raise FileNotFoundError(f"Missing dataset index. Run prepare_metadata.py first: {DATASET_INDEX_CSV}")

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET_INDEX_CSV, keep_default_na=False)
    errors = validate_index(df)

    report_rows = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Checking videos"):
        exists = bool(pd.notna(row.video_path)) and bool(row.video_path) and pd.io.common.file_exists(row.video_path)
        can_open, frame_count, fps, error = (False, 0, 0.0, "Missing video file")
        if exists:
            can_open, frame_count, fps, error = inspect_video(row.video_path)
        report_rows.append(
            {
                "video_id": row.video_id,
                "video_path": row.video_path,
                "split": row.split,
                "label": row.label,
                "exists": exists,
                "can_open": can_open,
                "frame_count": frame_count,
                "fps": fps,
                "error": error,
            }
        )

    report = pd.DataFrame(report_rows)
    report.to_csv(CHECK_REPORT_CSV, index=False)

    failed = report[~report["exists"] | ~report["can_open"]]
    if not failed.empty:
        errors.append(f"{len(failed)} videos failed existence/open/read checks. See {CHECK_REPORT_CSV}")

    print("Split distribution:")
    print(df.groupby(["split", "class_name", "label"]).size())
    print(f"Saved check report: {CHECK_REPORT_CSV}")

    if errors:
        print("Dataset check failed:")
        for error in errors:
            print(f"- {error}")
        sys.exit(1)

    print("Dataset check passed.")


if __name__ == "__main__":
    main()
