"""Face detection and cropping with OpenCV."""
import cv2
import numpy as np

IMG_SIZE = (48, 48)
_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(rgb_image: np.ndarray) -> list:
    """Return a list of (x, y, w, h) boxes, largest first."""
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    min_side = max(40, min(gray.shape) // 12)
    faces = _cascade.detectMultiScale(
        cv2.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5,
        minSize=(min_side, min_side))
    boxes = [tuple(int(v) for v in face) for face in faces]
    return sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)


def prepare_face(rgb_image: np.ndarray, box: tuple) -> np.ndarray:
    """Crop one face and return it as a (48, 48, 1) float32 array in 0-255.

    The model rescales to 0-1 itself, so no division by 255 here.
    """
    x, y, w, h = box
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    face = cv2.resize(gray[y:y + h, x:x + w], IMG_SIZE,
                      interpolation=cv2.INTER_AREA)
    return face.astype("float32")[..., None]
