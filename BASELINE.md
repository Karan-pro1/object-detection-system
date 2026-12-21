# Object detection baseline and V2 plan

On 2,510 Pascal VOC 2007 validation images, the MobileNetV2 grid detector reached **14.89% mAP@0.50**. The stricter settings improved F1 but lost 971 correct detections. Both runs used the same checkpoint.

[Evaluation data](results/validation_metrics.csv) · [Training curves](results/training_performance.png) · [Evaluator](evaluate.py)

## What changed

| Score cutoff | NMS IoU | Correct | False positives | Missed | Precision | Recall | F1 | mAP50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.45 | 2,650 | 21,606 | 3,657 | 10.93% | 42.02% | 17.34% | 14.89% |
| 0.50 | 0.30 | 1,679 | 5,872 | 4,628 | 22.24% | 26.62% | 24.23% | 14.30% |

The evaluator matches each eligible object at most once at IoU ≥ 0.50. It ignores matches to difficult annotations. Precision, recall and F1 use pooled counts at the indicated cutoff. AP uses all ranked scores after class-wise non-maximum suppression (NMS), with all-points interpolation. The AP difference reflects NMS. Both settings changed together, so the F1 difference cannot be attributed to either alone.

## Class breakdown

Counts on the right use score 0.50 and NMS 0.30. AP columns use the full score range.

| Class | Objects | AP50 at NMS 0.45 | AP50 at NMS 0.30 | False positives | Missed |
|---|---:|---:|---:|---:|---:|
| Cat | 190 | 38.68% | 38.20% | 60 | 122 |
| Dog | 257 | 30.56% | 29.75% | 85 | 189 |
| Horse | 180 | 28.60% | 28.71% | 62 | 122 |
| Aeroplane | 155 | 24.34% | 25.13% | 56 | 108 |
| Sofa | 124 | 22.59% | 21.57% | 39 | 97 |
| Bird | 243 | 19.95% | 21.29% | 89 | 176 |
| Bicycle | 177 | 18.85% | 16.96% | 113 | 127 |
| Motorbike | 172 | 18.09% | 16.21% | 69 | 128 |
| Person | 2332 | 15.46% | 13.06% | 2748 | 1552 |
| Train | 152 | 14.78% | 14.63% | 43 | 127 |
| Car | 625 | 13.98% | 13.37% | 932 | 393 |
| TV monitor | 158 | 13.14% | 11.94% | 130 | 125 |
| Cow | 123 | 11.15% | 10.97% | 74 | 97 |
| Sheep | 127 | 8.84% | 8.51% | 122 | 99 |
| Bus | 114 | 7.62% | 6.51% | 95 | 91 |
| Chair | 398 | 4.14% | 3.61% | 502 | 342 |
| Dining table | 112 | 3.06% | 2.37% | 83 | 104 |
| Boat | 150 | 2.31% | 1.96% | 198 | 133 |
| Potted plant | 266 | 0.93% | 0.69% | 136 | 257 |
| Bottle | 252 | 0.74% | 0.56% | 236 | 239 |

## Priorities for V2

1. Inspect person, car and chair predictions. Together they account for 4,182 of 5,872 false positives and 2,287 of 4,628 misses at the stricter settings. Separate duplicates, inaccurate boxes, wrong classes and background errors using individual images.
2. Measure recall by object size for bottles and plants. Only 13 of 252 bottles and 9 of 266 plants were matched. Check training frequencies separately. Validation frequencies alone cannot establish the cause.
3. Keep V1 checkpoints and metrics separate. Cross both score cutoffs with both NMS settings on the same cached predictions. Use a fixed operating point when comparing F1 across models.
4. Benchmark a detection-pretrained SSD MobileNet candidate on the same validation images. Map labels to the 20 VOC categories, document any built-in filtering and use the same matching and AP implementation. Disclose external pretraining and keep the test split for final reporting.

Reproduce V1 from the repository root with `python evaluate.py` and the original checkpoint at `runs/training/best_model.keras`. This rewrites the validation CSV. Preserve it before evaluating another model.
