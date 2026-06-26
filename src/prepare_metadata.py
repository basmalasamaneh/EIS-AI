import ast
import csv
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    ACCIDENT_ANNOTATION_FILE,
    ACCIDENT_DIR,
    DATASET_INDEX_CSV,
    METADATA_DIR,
    NORMAL_DIR,
    RANDOM_SEED,
    SPLIT_SUMMARY_CSV,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


REQUIRED_COLUMNS = [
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
]


def parse_accident_annotation(line: str) -> dict:
    left_bracket = line.index("[")
    right_bracket = line.index("]")
    video_stem = line[: left_bracket - 1]
    frame_labels = ast.literal_eval(line[left_bracket : right_bracket + 1])
    rest = next(csv.reader([line[right_bracket + 2 :]]))

    if len(rest) != 5:
        raise ValueError(f"Expected 5 metadata fields for {video_stem}, got {len(rest)}")
    if not frame_labels or any(value not in (0, 1) for value in frame_labels):
        raise ValueError(f"Invalid frame labels for {video_stem}")

    accident_indices = [idx for idx, value in enumerate(frame_labels) if value == 1]
    accident_start_frame = accident_indices[0] if accident_indices else ""

    return {
        "video_id": f"crash_{video_stem}",
        "video_path": str((ACCIDENT_DIR / f"{video_stem}.mp4").resolve()),
        "class_name": "Accident",
        "label": 1,
        "split": "",
        "source": "Crash-1500",
        "accident_start_frame": accident_start_frame,
        "frame_labels": str(frame_labels),
        "startframe": rest[0],
        "youtube_id": rest[1],
        "timing": rest[2],
        "weather": rest[3],
        "ego_involve": rest[4],
    }


def build_accident_rows() -> list[dict]:
    if not ACCIDENT_ANNOTATION_FILE.exists():
        raise FileNotFoundError(f"Missing annotation file: {ACCIDENT_ANNOTATION_FILE}")

    rows = []
    with ACCIDENT_ANNOTATION_FILE.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(parse_accident_annotation(line))
            except Exception as exc:
                raise ValueError(f"Failed to parse line {line_number}: {exc}") from exc
    return rows


def build_normal_rows() -> list[dict]:
    rows = []
    for path in sorted(NORMAL_DIR.glob("*.mp4")):
        rows.append(
            {
                "video_id": f"normal_{path.stem}",
                "video_path": str(path.resolve()),
                "class_name": "Normal",
                "label": 0,
                "split": "",
                "source": "Normal-002",
                "accident_start_frame": "",
                "frame_labels": "",
                "startframe": "",
                "youtube_id": "",
                "timing": "",
                "weather": "",
                "ego_involve": "",
            }
        )
    return rows


def add_stratified_splits(df: pd.DataFrame) -> pd.DataFrame:
    if abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) > 1e-8:
        raise ValueError("TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0")

    train_df, temp_df = train_test_split(
        df,
        train_size=TRAIN_RATIO,
        stratify=df["label"],
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    val_fraction_of_temp = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_fraction_of_temp,
        stratify=temp_df["label"],
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    df = df.copy()
    df.loc[train_df.index, "split"] = "train"
    df.loc[val_df.index, "split"] = "val"
    df.loc[test_df.index, "split"] = "test"
    return df.sort_values(["source", "video_id"]).reset_index(drop=True)


def save_split_summary(df: pd.DataFrame) -> None:
    summary = (
        df.groupby(["split", "class_name", "label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["split", "label"])
    )
    summary.to_csv(SPLIT_SUMMARY_CSV, index=False)


def main() -> None:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_accident_rows() + build_normal_rows()
    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)

    if df["video_id"].duplicated().any():
        duplicates = df.loc[df["video_id"].duplicated(), "video_id"].tolist()
        raise ValueError(f"Duplicate video_id values found: {duplicates[:10]}")

    df = add_stratified_splits(df)
    df.to_csv(DATASET_INDEX_CSV, index=False)
    save_split_summary(df)

    print(f"Saved dataset index: {DATASET_INDEX_CSV}")
    print(f"Saved split summary: {SPLIT_SUMMARY_CSV}")
    print(df.groupby(["split", "class_name"]).size())


if __name__ == "__main__":
    main()
