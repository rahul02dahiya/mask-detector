# Face Mask Detection

Real-time and image-based face mask detection using OpenCV's DNN face detector (`res10_300x300_ssd_iter_140000.caffemodel`) and a MobileNetV2 classifier (`face_mask_detector.model`).

## Project Files

- `face_detector.py` — Real-time webcam face mask detection script.
- `face_detector.ipynb` — Notebook version of the webcam detector.
- `img_mask_detector.ipynb` — Single-image face mask detection notebook.
- `Face_mask_detector.ipynb` — Model training notebook (MobileNetV2 transfer learning).
- `face_mask_detector.model` — Pre-trained Keras/TensorFlow face mask classifier (H5 format).
- `deploy.prototxt` & `res10_300x300_ssd_iter_140000.caffemodel` — Caffe SSD face detector model files.
- `requirements.txt` — Minimal dependencies for running inference.
- `requirements-train.txt` — Dependencies for training the model (includes `requirements.txt`).

## Prerequisites

- **Python 3.9+** (tested resolution with Python 3.14 and TensorFlow 2.22.0).
- A working webcam (for `face_detector.py` / `face_detector.ipynb`).

## Setup

Create and activate a virtual environment (or use your existing `myenv`):

```bash
python3 -m venv myenv
source myenv/bin/activate  # On Windows: myenv\Scripts\activate
```

### Option 1: Run the Pre-trained Model Only (Inference)

```bash
pip install -r requirements.txt
```

### Option 2: Train the Model

```bash
pip install -r requirements-train.txt
```

## Usage

### Real-time Webcam Detection

Run from the project root directory so relative model paths resolve correctly:

```bash
python face_detector.py
```

Press `q` in the video window to exit.

### Single Image Detection

Open `img_mask_detector.ipynb` in Jupyter, update the `cv2.imread(...)` image path to your local image, and run the cells.

### Training Your Own Model

Open `Face_mask_detector.ipynb` in Jupyter, point the dataset directory to your `with_mask` / `without_mask` image folders, and run the notebook. It saves the trained model to `face_mask_detector.model` and outputs a training curve to `plot.png`.
