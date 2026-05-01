"""
extract_landmarks.py
--------------------
Processes raw ASL hand sign images and extracts MediaPipe hand landmarks.

For each image, MediaPipe detects 21 hand keypoints. Their x, y, z coordinates
are flattened into a feature vector of 63 values and saved to a CSV file along
with the corresponding class label. Images where no hand is detected are skipped.

Usage:
    python src/extract_landmarks.py
"""

import os
import pandas as pd
from utils import get_landmarks_from_image, get_column_names

RAW_DATA_DIR = "data/raw"
OUTPUT_CSV = "data/processed/landmarks.csv"
CLASSES = ["A", "B", "C", "L", "Y"]


def main():
    all_rows = []
    skipped_count = 0
    processed_count = 0

    print(f"Extracting landmarks from: {RAW_DATA_DIR}")
    print(f"Classes: {CLASSES}\n")

    for letter in CLASSES:
        letter_folder = os.path.join(RAW_DATA_DIR, letter)

        if not os.path.exists(letter_folder):
            print(f"  WARNING: folder not found — {letter_folder}")
            continue

        image_files = os.listdir(letter_folder)
        print(f"Processing '{letter}' — {len(image_files)} images found")

        for image_filename in image_files:
            if not image_filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            image_path = os.path.join(letter_folder, image_filename)
            landmarks = get_landmarks_from_image(image_path)

            if landmarks is None:
                skipped_count += 1
                continue

            all_rows.append(landmarks + [letter])
            processed_count += 1

    print(f"\nComplete — {processed_count} extracted, {skipped_count} skipped (no hand detected)")

    df = pd.DataFrame(all_rows, columns=get_column_names())
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Saved to: {OUTPUT_CSV}  ({len(df)} rows, {len(df.columns)} columns)")


if __name__ == "__main__":
    main()
