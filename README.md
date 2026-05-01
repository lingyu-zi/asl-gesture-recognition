# ASL Hand Gesture Recognition

A beginner-friendly machine learning project that recognizes 5 American Sign Language (ASL) hand signs from images using MediaPipe and a Random Forest classifier.

**Recognized letters:** A, B, C, L, Y

---

## What this project does

1. Takes a photo of a hand making an ASL letter
2. Uses Google's MediaPipe library to find 21 key points on the hand (called landmarks)
3. Feeds those landmark coordinates into a trained classifier
4. Outputs the predicted letter

No deep learning or GPU required — just Python and a few standard libraries.

---

## Why these tools?

| Tool | Role |
|---|---|
| MediaPipe | Detects hand landmarks automatically from images |
| Random Forest | Simple, interpretable ML classifier — no neural network needed |
| scikit-learn | Provides the classifier, train/test split, and evaluation metrics |
| OpenCV | Reads images from disk |

---

## Dataset

This project uses the [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) from Kaggle.

Download only the folders for: **A, B, C, L, Y** and place them in `data/raw/`:

```
data/raw/
    A/
    B/
    C/
    L/
    Y/
```

> Tip: You can start with 200–500 images per letter to keep training fast.

---

## Project structure

```
asl-gesture-recognition/
├── data/
│   ├── raw/           ← download images here (not tracked by git)
│   └── processed/     ← landmark CSV is saved here after extraction
├── src/
│   ├── extract_landmarks.py  ← converts images → 63 landmark numbers per image
│   ├── train_model.py        ← trains and evaluates the Random Forest classifier
│   ├── predict_image.py      ← predicts the letter in a single new image
│   └── utils.py              ← shared helper functions
├── models/            ← trained model saved here
├── results/           ← confusion matrix image saved here
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone or download this repository
# 2. Create a virtual environment
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## How to run

All commands are run from the project root folder.

**Step 1 — Extract landmarks** (converts images to numbers):
```bash
python src/extract_landmarks.py
```
Output: `data/processed/landmarks.csv`

**Step 2 — Train the model:**
```bash
python src/train_model.py
```
Output: `models/asl_model.pkl` and `results/confusion_matrix.png`

**Step 3 — Predict a single image:**
```bash
python src/predict_image.py path/to/image.jpg
```

Example:
```bash
python src/predict_image.py data/raw/B/B1.jpg
```

---

## How the pipeline works

```
Images (data/raw/)
    ↓ MediaPipe finds 21 hand landmarks
    ↓ 21 landmarks × 3 coordinates = 63 numbers per image
CSV file (data/processed/landmarks.csv)
    ↓ 80% used to train, 20% used to test
Random Forest model (models/asl_model.pkl)
    ↓ evaluated on test set
Accuracy + Confusion Matrix (results/)
    ↓ predict_image.py loads model, runs on new image
Predicted letter printed to terminal
```

---

## Sample output

```
Loading model from: models/asl_model.pkl
Analyzing image: data/raw/B/B1.jpg

========================================
  Predicted letter: B
========================================

Confidence for each letter:
  A:   1.0%
  B:  96.0%  ████████████████████████████
  C:   2.0%
  L:   1.0%
  Y:   0.0%
```

---

## Interpreting the confusion matrix

The confusion matrix (saved as `results/confusion_matrix.png`) shows a grid where:
- **Rows** = the true letter
- **Columns** = what the model predicted
- **Diagonal cells** = correct predictions (higher is better)
- **Off-diagonal cells** = mistakes (lower is better)

---

## Possible improvements

1. **Add more letters** — extend CLASSES to include more ASL letters
2. **Normalize landmarks relative to the wrist** — makes the model less sensitive to hand size and camera distance
3. **Add a live webcam demo** — use `static_image_mode=False` in MediaPipe to process a video stream in real time

---

## Requirements

See `requirements.txt`. Key libraries: `mediapipe`, `opencv-python`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `joblib`.

---

## Acknowledgements

- Hand landmark detection: [MediaPipe Hands](https://google.github.io/mediapipe/solutions/hands.html) by Google
- Dataset: [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) on Kaggle
