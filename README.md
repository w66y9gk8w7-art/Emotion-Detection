# Face Emotion Detection

Detects faces in a photo or webcam snapshot (OpenCV Haar cascade) and classifies each one with a CNN into 7 emotions: angry, disgusted, fearful, happy, neutral, sad, surprised.

## Demo
Not deployed yet.

## Run locally
Python 3.10 - 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

## Dataset
[FER2013](https://www.kaggle.com/datasets/msambare/fer2013): 48x48 grayscale face images, 28,709 train and 7,178 test.

To retrain, extract it to `archive/train` and `archive/test`, with class folders named `angry, disgusted, fearful, happy, neutral, sad, surprised`, then run `EMOTION_DETECTION.ipynb` (also needs `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`). The notebook saves the model in the project root; copy `emotion_model.keras` into `model/`.

## Results (test set)
| Metric | Value |
|---|---|
| Accuracy | 64.86% |
| Macro F1 | 0.60 |

The app also averages each face with its mirror image, which measured 65.65% accuracy in a separate check.

## Limitations
- `disgusted` (28% recall) and `fearful` (48% recall) are often missed.
- Face detection works best on front-facing, well-lit faces.
- The test scores were measured on FER2013 face crops, not on webcam photos.

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for team contributions.
