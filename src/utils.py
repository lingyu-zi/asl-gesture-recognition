"""
utils.py
--------
Shared utilities for hand landmark extraction using MediaPipe.
Used by both extract_landmarks.py and predict_image.py.
"""

import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands

# static_image_mode=True is required for processing individual images
# rather than a continuous video stream
hand_detector = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)


def get_landmarks_from_image(image_path):
    """
    Detects hand landmarks in an image using MediaPipe.

    Returns a flat list of 63 floats (x, y, z for each of 21 landmarks),
    or None if no hand is detected or the image cannot be read.
    """
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        return None

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = hand_detector.process(image_rgb)

    if result.multi_hand_landmarks is None:
        return None

    hand_landmarks = result.multi_hand_landmarks[0]

    landmark_values = []
    for landmark in hand_landmarks.landmark:
        landmark_values.append(landmark.x)
        landmark_values.append(landmark.y)
        landmark_values.append(landmark.z)

    return landmark_values


def get_column_names():
    """
    Returns column names for the landmark CSV: x0, y0, z0, ..., x20, y20, z20, label.
    """
    column_names = []
    for i in range(21):
        column_names.append(f"x{i}")
        column_names.append(f"y{i}")
        column_names.append(f"z{i}")
    column_names.append("label")
    return column_names
