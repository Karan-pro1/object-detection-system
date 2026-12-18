# Object Detection System

A TensorFlow and OpenCV baseline for 20 Pascal VOC categories. The goal is to train on at least 2,000 distinct images and evaluate on a separate validation split. No real-data results yet.

## First run

In Google Colab, open a new notebook and run this cell. Select the original ZIP when prompted. This uses the runtime's existing TensorFlow and OpenCV installations.

```python
from google.colab import files
files.upload()
!unzip -qo object-detection.zip
%cd /content/object-detection
!python -m unittest
!python smoke.py
```

For a local run, use Python 3.11 in the project folder on Windows.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe smoke.py
```

## How it works

OpenCV converts BGR to RGB and resizes each frame to 160 × 160. MobileNetV2 produces a 10 × 10 feature map. Each cell predicts object presence, four box values and 20 class scores. The two center offsets are relative to the cell, while width and height are fractions of the image. The loss scores box and class errors only for occupied cells. If centers collide, the larger box wins. Keep all ground truth boxes for evaluation.

The smoke test uses random weights and a dummy rectangle. PASS confirms a finite loss, changed weights and the expected output shape. It says nothing about detection quality.

## Next commits

1. Load VOC training and validation data, audit class counts and preview annotations.
2. Train with build(pretrained=True), save checkpoints and log losses.
3. Decode predictions, apply per-class non-maximum suppression and measure mAP@0.50 against original annotations. Report the measured result even if below the proposed 0.85 goal.
4. Add image and video export, then webcam capture. Headless OpenCV supports file output. Use the desktop OpenCV package instead for local GUI windows.

## GitHub

The archive includes a Git bundle alongside this folder. Clone it from the extracted parent directory to restore history. Work inside the resulting repo folder.

```powershell
git clone project.bundle repo
cd repo
git log --oneline
git remote remove origin
gh auth login
gh repo create object-detection-system --private --source=. --remote=origin --push
```

These commands assume Git and GitHub CLI are installed. The removed remote points to the local bundle. For each later milestone run the tests, review git diff, stage the changed source files by name, commit and push. Keep datasets, credentials and checkpoints out of Git.
