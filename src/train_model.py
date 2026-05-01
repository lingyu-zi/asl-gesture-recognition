"""
train_model.py
--------------
Trains a Random Forest classifier on extracted ASL hand landmark features.

Reads the landmark CSV produced by extract_landmarks.py, performs an 80/20
stratified train/test split, trains the model, and reports accuracy and a
per-class classification report. The confusion matrix is saved as a PNG and
the trained model is persisted with joblib.

Usage:
    python src/train_model.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

INPUT_CSV = "data/processed/landmarks.csv"
MODEL_OUTPUT_PATH = "models/asl_model.pkl"
CONFUSION_MATRIX_PATH = "results/confusion_matrix.png"
TEST_SIZE = 0.2
RANDOM_SEED = 42
CLASSES = ["A", "B", "C", "L", "Y"]


def load_data(csv_path):
    """Loads landmark features and labels from CSV."""
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)

    print(f"  Total samples: {len(df)}")
    for letter in CLASSES:
        print(f"    {letter}: {len(df[df['label'] == letter])}")
    print()

    X = df.drop(columns=["label"]).values
    y = df["label"].values
    return X, y


def split_data(X, y):
    """Splits data into stratified train/test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y
    )
    print(f"Train: {len(X_train)} samples  |  Test: {len(X_test)} samples\n")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """Fits a Random Forest classifier on the training set."""
    print("Training Random Forest...")
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    print("Training complete.\n")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluates the model and saves the confusion matrix."""
    y_predicted = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_predicted)
    print(f"Accuracy: {accuracy * 100:.2f}%\n")
    print("Classification report:")
    print(classification_report(y_test, y_predicted, target_names=CLASSES))

    cm = confusion_matrix(y_test, y_predicted, labels=CLASSES)
    save_confusion_matrix(cm)

    return accuracy


def save_confusion_matrix(cm):
    """Renders the confusion matrix as a heatmap and saves it to results/."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix — ASL Letter Recognition")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    os.makedirs(os.path.dirname(CONFUSION_MATRIX_PATH), exist_ok=True)
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()

    print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}\n")


def save_model(model):
    """Persists the trained model to disk with joblib."""
    os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
    joblib.dump(model, MODEL_OUTPUT_PATH)
    print(f"Model saved to: {MODEL_OUTPUT_PATH}")


def main():
    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: {INPUT_CSV} not found. Run extract_landmarks.py first.")
        return

    X, y = load_data(INPUT_CSV)
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    save_model(model)


if __name__ == "__main__":
    main()
