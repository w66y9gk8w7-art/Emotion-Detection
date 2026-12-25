"""Load the exported model and run inference."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import tensorflow as tf

from .preprocess import detect_faces, prepare_face

MODEL_DIR = Path(__file__).parent
CLASS_NAMES = json.loads((MODEL_DIR / "class_names.json").read_text())


@lru_cache(maxsize=1)
def load_model():
    return tf.keras.models.load_model(MODEL_DIR / "emotion_model.keras")


def inference(data: np.ndarray) -> list:
    """Predict the emotion of every face in an RGB uint8 image.

    Returns one dict per face: box, label, confidence, probabilities.
    """
    boxes = detect_faces(data)
    if not boxes:
        return []

    faces = np.stack([prepare_face(data, box) for box in boxes])
    model = load_model()
    # Average the face and its mirror image for slightly better accuracy
    probs = (model.predict(faces, verbose=0)
             + model.predict(faces[:, :, ::-1], verbose=0)) / 2

    results = []
    for box, p in zip(boxes, probs):
        best = int(np.argmax(p))
        results.append({
            "box": box,
            "label": CLASS_NAMES[best],
            "confidence": float(p[best]),
            "probabilities": {n: float(v) for n, v in zip(CLASS_NAMES, p)},
        })
    return results
