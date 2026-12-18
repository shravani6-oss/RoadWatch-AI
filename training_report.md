# RoadWatch AI — Model Training Report

## 1. Model architecture

- Model: YOLOv8s-seg
- Task: Instance segmentation
- Classes: Pothole (0), Crack (1)
- Initialization: COCO-pretrained YOLOv8s-seg weights
- Training platform: Google Colab
- Training GPU: NVIDIA Tesla T4
- Input image size: 640 × 640
- Batch size: 8
- Random seed: 42

## 2. Datasets

Two datasets were combined:

1. Potholes Detection Segmentation (Roboflow export), containing 2,028 pothole images.
2. CRACK500, containing 148 matched original image and mask pairs.

For CRACK500, 52 unmatched masks were excluded.

The final combined dataset contained 2,176 images.

### Dataset split

| Split | Pothole | Crack | Total |
|---|---:|---:|---:|
| Training | 1,419 | 103 | 1,522 |
| Validation | 406 | 30 | 436 |
| Test | 203 | 15 | 218 |
| Total | 2,028 | 148 | 2,176 |

The combined dataset was checked for exact duplicate images. No exact duplicate groups were found.

### Dataset licences

- Roboflow Pothole Segmentation: CC BY 4.0, as listed in the assignment source.
- CRACK500: Licence not independently confirmed. Original distribution terms should be checked before redistribution.

## 3. Training configuration

- Planned epochs: 50
- Recorded completed epochs: 43
- Optimizer: Auto
- Learning rate (initial): 0.01
- Weight decay: 0.0005
- Mixed precision: Enabled
- Validation during training: Enabled
- Checkpoint saving: Every 5 epochs

Training was interrupted before the planned 50 epochs because Google Colab GPU usage became unavailable. The saved best checkpoint was retained and evaluated.

## 4. Augmentation

The recorded training configuration included:

- Horizontal flip probability: 0.5
- Mosaic probability: 1.0
- Scale: 0.5
- Translation: 0.1
- HSV hue: 0.015
- HSV saturation: 0.7
- HSV value: 0.4
- Vertical flip: Disabled

HSV value augmentation provides brightness variation. A separate contrast augmentation was not confirmed.

Motion blur was not configured in the recorded training arguments. This is a limitation because phone movement can create blur during real-world road testing.

## 5. Test-set evaluation

Evaluation was performed on the held-out test split containing 218 images and 620 instances.

### Mask segmentation metrics

| Class | Precision | Recall | Mask mAP@50 | Mask mAP@50–95 |
|---|---:|---:|---:|---:|
| Pothole | 90.70% | 96.30% | 97.70% | 73.60% |
| Crack | 24.10% | 2.27% | 1.73% | 0.38% |
| Overall | 57.42% | 49.29% | 49.72% | 37.02% |

## 6. Result interpretation

The model performs strongly on pothole segmentation, achieving a mask mAP@50 of 97.70%.

Crack segmentation is considerably weaker, with a mask mAP@50 of 1.73%. The combined dataset has a substantial class imbalance: 2,028 pothole images compared with 148 crack images. The limited crack test sample and thin, irregular crack patterns are possible contributing factors.

The crack results demonstrate that further training and dataset balancing are needed.

## 7. Training and inference speed

- Training GPU: NVIDIA Tesla T4.
- Laptop backend: CPU inference.
- Measured inference FPS: Not yet recorded.
- Live camera testing: Preliminary indoor laptop-camera test completed.
- Required outdoor road-test FPS: Pending.

## 8. Training deliverables

- best.pt: Trained model checkpoint.
- results.csv: Epoch-wise training metrics.
- results.png: Training curves.
- confusion_matrix.png: Confusion matrix from test evaluation, not validation.
- val_predictions.jpg: Predictions generated during test evaluation.
- metrics.json: Structured evaluation metrics.

## 9. Limitations and future improvements

1. Improve crack representation by adding more crack images.
2. Address the imbalance between pothole and crack classes.
3. Explore motion-blur augmentation.
4. Complete the planned 50 training epochs in a GPU environment.
5. Measure live inference FPS on the deployed application.
6. Complete the 500-metre real-road test and document correct detections, missed detections and false alerts.

## 10. Application integration

The trained checkpoint has been connected to the Flask backend. Local tests have verified image-upload inference and preliminary live camera segmentation.

The application includes GPS-based reporting, severity classification, duplicate suppression and a map dashboard. Full outdoor phone-based reporting and public deployment remain pending.
