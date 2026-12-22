# Object Detection System

This project compares two TensorFlow detectors on 2,510 Pascal VOC 2007 validation images across 20 classes. OpenCV draws the predicted boxes and exports annotated images.

- **V1** uses a custom grid detector trained on 2,501 VOC training images. A frozen ImageNet-pretrained MobileNetV2 backbone processes 160 × 160 images. Each cell in a 10 × 10 grid predicts object presence, four coordinates and 20 class scores. If centers collide, training keeps the larger box.
- **V2** uses the [TensorFlow SSD MobileNet V2 320 × 320 export](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md) pretrained on COCO. The script maps its outputs to VOC classes without additional VOC training.

## Validation results

![Comparison of the custom CNN and SSD MobileNet V2](results/model_comparison.png)

V2 reached **70.31% mAP@0.50**. V1 reached 14.30% at NMS IoU 0.30 and 14.89% at NMS IoU 0.45. The chart uses the first setting to compare the two runs at a score cutoff of 0.50. V2 uses built-in suppression. Model architecture, training data, resolution and postprocessing all differ.

Precision, recall and F1 pool counts across classes. AP uses all returned scores, a minimum IoU of 0.50 and all-points interpolation. The evaluator ignores difficult matches and counts repeated matches as false positives. These are validation results. The test split remains reserved.

![Class AP50 ranked by V2 performance](results/class_ap50.png)

V2 improved AP50 in all 20 classes. Trains led at 93.54%. Potted plants (27.37%) and bottles (35.20%) had the lowest scores. At cutoff 0.50 the detector missed 176 plants and 160 bottles. A useful next experiment is to measure recall by object size before changing resolution.

[Baseline analysis](BASELINE.md) · [V1 metrics](results/validation_metrics.csv) · [V2 metrics](results/ssd_v2_metrics.csv)

## Reproduce on Windows

Use Python 3.12 and PowerShell from the repository root. Skip installing packages you already have. A short environment path helps avoid long Windows paths.

```powershell
py -3.12 -m venv "$HOME\odenv"
$py = "$HOME\odenv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install matplotlib importlib-resources
& $py -m unittest
& $py compare_models.py
```

The plotting command reads both committed CSVs and regenerates the two figures without downloading model weights.

### SSD preview and evaluation

```powershell
& $py ssd_v2.py
& $py ssd_v2.py --evaluate
```

The first run downloads the COCO model and VOC dataset if absent. Preview images go into `runs/ssd_v2/`. Full evaluation rewrites `results/ssd_v2_metrics.csv`.

### Train and evaluate the custom detector

```powershell
& $py train.py --quick-test
& $py train.py
& $py predict.py
& $py evaluate.py
& $py plot_training.py
```

The quick test uses three training batches and two validation batches. Full training saves checkpoints in `runs/training/`. Back up existing checkpoints before retraining. Evaluation rewrites the baseline CSV. Training results can vary. Run `compare_models.py` again after changing either CSV.
