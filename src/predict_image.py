"""
predict_image.py
----------------
Predicts the ASL letter shown in a hand sign image.

Loads the trained model, extracts MediaPipe landmarks from the input image,
and outputs the predicted letter with a per-class confidence breakdown.

Usage:
    python src/predict_image.py path/to/image.jpg

Example:
    python src/predict_image.py data/raw/B/B1.jpg
"""

import sys
import os
import numpy as np
import joblib
from utils import get_landmarks_from_image

MODEL_PATH = "models/asl_model.pkl"


def predict(image_path):
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at '{MODEL_PATH}'. Run train_model.py first.")
        return

    if not os.path.exists(image_path):
        print(f"ERROR: Image not found at '{image_path}'.")
        return

    model = joblib.load(MODEL_PATH)

    landmarks = get_landmarks_from_image(image_path)
    if landmarks is None:
        print("No hand detected. Ensure the image shows a clear hand sign.")
        return

    input_features = np.array([landmarks])
    predicted_letter = model.predict(input_features)[0]
    probabilities = model.predict_proba(input_features)[0]

    print(f"\n{'=' * 40}")
    print(f"  Predicted letter: {predicted_letter}")
    print(f"{'=' * 40}\n")
    print("Confidence breakdown:")

    for letter, probability in zip(model.classes_, probabilities):
        bar = "█" * int(probability * 30)
        print(f"  {letter}: {probability * 100:5.1f}%  {bar}")

    print()


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/predict_image.py path/to/image.jpg")
        return

    predict(sys.argv[1])


if __name__ == "__main__":
    main()
