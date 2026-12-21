# Facial Emotion Detection

A convolutional neural network (CNN) that recognises seven facial emotions from images, with a live webcam demo.

**Emotions:** angry, disgust, fear, happy, neutral, sad, surprise

<!-- Add a screenshot or GIF of the webcam demo here:
![Webcam demo](docs/demo.png) -->

## Results

Trained on the FER-2013 dataset and evaluated on its 7,178-image test set (never used during training).

- **Test accuracy: ~59%** (random guessing would be ~14%)
- FER-2013 is noisy and low resolution (48x48 grayscale), and human agreement on its labels is only about 65%.

| Emotion  | F1-score |
|----------|----------|
| happy    | 0.83     |
| surprise | 0.73     |
| neutral  | 0.57     |
| angry    | 0.51     |
| sad      | 0.45     |
| disgust  | 0.42     |
| fear     | 0.34     |

Per-emotion scores come from the full training run (macro F1 about 0.55). Happy and surprise have distinctive expressions and score best. Fear, sad and neutral are the most often confused.

## How it works

1. **Data:** FER-2013 images, with 10% of the training set held out for validation.
2. **Model:** a 3-block CNN (Conv, BatchNorm, ReLU, MaxPool, Dropout), then a dense classifier. Data augmentation (flip, rotation, zoom) is applied during training.
3. **Imbalance:** class weights compensate for rare classes such as disgust (436 training images vs 7,215 for happy).
4. **Training:** Adam optimiser with early stopping, learning-rate reduction and best-model checkpointing. Run on a Kaggle GPU.
5. **Demo:** OpenCV detects faces in webcam frames, each face is cropped to 48x48 grayscale, and the model predicts the emotion.

## Tech stack

Python, TensorFlow/Keras, OpenCV, scikit-learn, NumPy, Kaggle (GPU notebooks), Git/GitHub

## Project structure

```
emotion-detection/
├── src/
│   ├── train.py      # train and evaluate the CNN
│   └── webcam.py     # live webcam demo
├── models/
│   └── labels.txt    # class names (the trained model is not included)
├── data/             # dataset (not committed)
├── requirements.txt
└── README.md
```

## Getting started

```bash
# 1. Clone and set up
git clone https://github.com/Jesut0w0/emotion-detection.git
cd emotion-detection
python -m venv venv
venv\Scripts\activate          # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

# 2. Download the dataset (needs a Kaggle API token)
kaggle datasets download -d msambare/fer2013 -p data --unzip

# 3. Train (a GPU, e.g. a Kaggle notebook, is strongly recommended)
python src/train.py

# 4. Run the webcam demo (press q to quit)
python src/webcam.py
```

The trained model (`models/emotion_cnn.keras`) is not stored in this repo. Train it with step 3, or place your own model at that path.

`opencv-python` must be a 4.x release (`pip install "opencv-python<5"`). Version 5 removed the face detector the demo uses.

## Limitations and future work

- Accuracy is limited by the dataset: small, noisy, front-facing images.
- Works best with good lighting and a face looking at the camera.
- Ideas: transfer learning (MobileNetV2/ResNet), softer class weights, smoothing predictions across frames, and a web demo with FastAPI.

## Dataset and credits

[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) on Kaggle (uploaded by Manas Sambare).
