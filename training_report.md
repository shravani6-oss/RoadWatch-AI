# RoadWatch AI - Model Training Report

## 1. Model architecture

- Model: YOLOv8s-seg
- Task: Instance segmentation
- Classes: Pothole (0), Crack (1)
- Initialization: COCO-pretrained YOLOv8s-seg weights
- Training platform: Google Colab
- Training GPU: NVIDIA Tesla T4
- Ultralytics version used for final resume/evaluation: 8.4.247
- Input image size: 640 x 640
- Batch size: 8
- Random seed: 42

The model predicts segmentation masks for potholes and cracks rather than relying only on bounding boxes.

## 2. Datasets

Two datasets were combined:

1. Potholes Detection Segmentation (Roboflow export): 2,028 pothole images.
2. CRACK500: 148 matched original image and mask pairs.

For CRACK500, 52 unmatched masks were excluded from the matched image-mask pairs.

The combined dataset contained 2,176 images.

### Dataset split

| Split | Pothole images | Crack images | Total |
|---|---:|---:|---:|
| Training | 1,419 | 103 | 1,522 |
| Validation | 406 | 30 | 436 |
| Test | 203 | 15 | 218 |
| Total | 2,028 | 148 | 2,176 |

The split proportions are approximately 70% training, 20% validation and 10% test.

The combined dataset was checked for exact duplicate images. The recorded duplicate audit found no exact duplicate groups.

### Dataset licences

- Potholes Detection Segmentation (Roboflow): CC BY 4.0, as specified in the assignment dataset description. Retain the dataset attribution.
- CRACK500: The applicable licence was not independently confirmed during this project. Check the original source terms before redistributing the dataset or its contents.

## 3. Training configuration and completion

- Planned epochs: 50
- Completed epochs: 50
- Optimizer: Auto selection by Ultralytics
- Initial learning rate: 0.01
- Weight decay: 0.0005
- Mixed precision: Enabled
- Validation during training: Enabled
- Checkpoint saving: Every 5 epochs
- Image size: 640
- Batch size: 8
- Random seed: 42
- Pretrained initialization: Enabled

### Training progression

The original Colab training session completed 43 epochs before GPU availability interrupted the run.

The saved `last.pt` checkpoint contained optimizer and EMA state. Training was resumed from this checkpoint in Google Colab using an NVIDIA Tesla T4. The remaining seven epochs were completed, bringing the original run to 50/50 epochs.

The resumed seven epochs took approximately 0.104 hours. This is the duration of the resumed portion, not the total training time.

The final `best.pt` checkpoint was saved and subsequently evaluated.

## 4. Data augmentation

The final saved training configuration (`args.yaml`) records:

| Augmentation | Setting |
|---|---:|
| Horizontal flip probability | 0.5 |
| Vertical flip probability | 0.0 |
| Mosaic | 1.0 |
| Close mosaic | Final 10 epochs |
| Scale | 0.5 |
| Translation | 0.1 |
| HSV hue | 0.015 |
| HSV saturation | 0.7 |
| HSV value | 0.4 |
| RandAugment | Enabled |
| Random erasing | 0.4 |
| MixUp | 0.0 |
| CutMix | 0.0 |
| Copy-paste | 0.0 |

HSV value augmentation provides brightness variation. A separate contrast augmentation was not confirmed. Motion-blur augmentation was not configured.

Motion blur is a possible future improvement because road photographs taken from a moving phone may contain blur.

## 5. Validation evaluation

The validation split contained 436 images and 1,376 instances.

| Class | Mask precision | Mask recall | Mask mAP@50 | Mask mAP@50-95 |
|---|---:|---:|---:|---:|
| Pothole | 97.50% | 96.30% | 98.20% | 76.10% |
| Crack | 100.00% | 0.00% | 0.687% | 0.124% |
| Overall | 98.80% | 48.10% | 49.50% | 38.10% |

These values are the validation results, not the held-out test results.

## 6. Final held-out test evaluation

The final 50-epoch `best.pt` checkpoint was evaluated using the held-out test split.

- Test images: 218
- Test instances: 620
- Pothole images: 203
- Crack images: 15

### Final mask segmentation metrics

| Class | Precision | Recall | Mask mAP@50 | Mask mAP@50-95 |
|---|---:|---:|---:|---:|
| Pothole | 92.50% | 98.00% | 98.50% | 76.70% |
| Crack | 18.30% | 3.03% | 1.67% | 0.404% |
| Overall | 55.40% | 50.50% | 50.10% | 38.60% |

The overall test mask mAP@50 is 50.10%, narrowly exceeding the assignment target of 50%.

### Result interpretation

Pothole segmentation is strong, with a test mask mAP@50 of 98.50%.

Crack segmentation remains weak, with a test mask mAP@50 of 1.67% and recall of 3.03%. The dataset contains substantially fewer crack images than pothole images, and the held-out test set includes only 15 crack images. Thin, irregular crack patterns and limited class representation are possible contributing factors.

The overall result must not be interpreted as equally strong performance for both classes. Additional crack data, improved class balancing and further crack-specific experiments are needed.

### Validation and test confusion matrices

The training-run confusion matrix is the validation confusion matrix. The separately generated `test_confusion_matrix.svg` is the test-set confusion matrix.

They are kept as separate files to avoid confusing validation and test results.

## 7. Inference performance

- Evaluation hardware: NVIDIA Tesla T4.
- Ultralytics-reported preprocessing time: 1.5 ms per image.
- Ultralytics-reported model inference time: 13.7 ms per image.
- Ultralytics-reported postprocessing time: 2.1 ms per image.
- The model-inference component alone corresponds to approximately 73 images per second under the measured GPU evaluation conditions.
- This is not the end-to-end FPS of the deployed phone-camera application.
- End-to-end live-camera FPS, including image capture, transfer, preprocessing, inference and display, remains to be measured.

## 8. Training deliverables

- `best.pt`: Final trained 50-epoch model weights.
- `args.yaml`: Saved training configuration.
- `results.csv`: Epoch-wise training metrics.
- `results.png`: Final training curves.
- `confusion_matrix.png`: Validation confusion matrix.
- `test_confusion_matrix.png`: Test confusion matrix.
- `val_predictions.jpg`: Validation prediction image.
- `test_predictions.jpg`: Test prediction image.
- `metrics.json`: Structured final test metrics.

The final model weights are hosted in the public Hugging Face repository:

https://huggingface.co/ShravaniK123/roadwatch-yolov8s-seg

## 9. Limitations and future improvements

1. Improve crack representation by collecting more varied crack images.
2. Investigate class balancing and crack-specific training improvements.
3. Explore motion-blur augmentation.
4. Measure end-to-end live application FPS rather than relying on GPU model-inference timing.
5. Complete the required 500-metre real-road test.
6. Record correct detections, missed detections and false alerts.
7. Verify GPS reporting, severity classification, map updates and duplicate suppression outdoors.
8. Record the required 3?5 minute demonstration video.

The real-road field test and demonstration video are pending and must be documented after they are actually completed.

## 10. Application integration and deployment

The trained checkpoint is integrated with the Flask backend. Local tests have verified image-upload inference, model loading and the live-camera interface.

The current application includes:

- Flask prediction API.
- YOLOv8s-seg pothole and crack inference.
- Image-upload segmentation.
- Live-camera interface.
- GPS-based report fields.
- Severity classification based on mask area.
- Duplicate-report suppression logic.
- SQLite report database.
- Leaflet map dashboard.

The current public demonstration uses a temporary Cloudflare Quick Tunnel to expose the Flask application running on the laptop. The tunnel requires the laptop, backend and tunnel process to remain active.

The model weights are hosted separately on Hugging Face. The application has successfully downloaded and loaded the hosted checkpoint.

Independent permanent cloud hosting, the 500-metre outdoor field test, end-to-end phone-camera FPS measurement and demo video remain pending.
