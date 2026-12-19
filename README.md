# RoadWatch AI

A road-damage detection and segmentation system for identifying potholes and cracks using a trained YOLOv8 segmentation model.



The application includes a Flask backend, image-upload inference, live camera detection, GPS-based reporting, a SQLite database and a Leaflet map dashboard.



**Project status:** YOLOv8s-seg completed 50 training epochs and final test evaluation. Image-upload inference, laptop-camera detection and a temporary public HTTPS demo through Cloudflare have been tested. The application runs on the project laptop while the tunnel is active. The 500-metre outdoor road test, end-to-end phone-camera FPS measurement and demo video remain pending.



## 1. Technology



\- Model: YOLOv8s-seg, initialized from pretrained weights

\- Framework: Ultralytics and PyTorch

\- Backend: Flask

\- Frontend: HTML, CSS, JavaScript, React and Leaflet

\- Database: SQLite

\- Input: Road images and camera frames

\- Output: Pothole and crack segmentation masks



## 2. Datasets



| Dataset | Purpose | Licence |

|---|---|---|

| Roboflow Pothole Segmentation export | Pothole images and segmentation masks | CC BY 4.0, as listed in the assignment source |

| CRACK500 | Road crack images and masks | Licence not confirmed; verify original source terms |



Dataset source pages:



\- https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation

\- https://github.com/fyangneil/pavement-crack-detection



The final combined dataset contains 2,176 images: 2,028 pothole images and 148 crack images.



The combined dataset was split into training, validation and test sets using a 70/20/10 split.



| Split | Pothole | Crack | Total |

|---|---:|---:|---:|

| Train | 1,419 | 103 | 1,522 |

| Validation | 406 | 30 | 436 |

| Test | 203 | 15 | 218 |

| Total | 2,028 | 148 | 2,176 |



The combined dataset underwent an exact-duplicate scan. No exact duplicate groups were found.



## 3. Model training

- Architecture: YOLOv8s-seg instance segmentation
- Classes: pothole and crack
- Initialization: COCO-pretrained YOLOv8s-seg weights
- Training platform: Google Colab with NVIDIA Tesla T4
- Completed epochs: 50/50
- Image size: 640 x 640
- Batch size: 8
- Random seed: 42
- Optimizer: Ultralytics Auto selection
- Final checkpoint: `best.pt`

The original run completed 43 epochs before the Colab GPU session was interrupted. Training was resumed from `last.pt`, preserving the saved optimizer and EMA state, and the remaining seven epochs were completed. The final training run therefore reached the planned 50 epochs.

### Training augmentation

The saved `args.yaml` records the following settings:

- Horizontal flip probability: 0.5
- Vertical flip: disabled
- Mosaic: 1.0, closed for the final 10 epochs
- Scale: 0.5
- Translation: 0.1
- HSV hue: 0.015
- HSV saturation: 0.7
- HSV value: 0.4
- RandAugment: enabled
- Random erasing: 0.4
- Motion blur: not configured
- Separate contrast augmentation: not confirmed

HSV value augmentation provides brightness variation. Motion blur was not applied in the recorded configuration and remains a possible future improvement.

### Dataset split

| Split | Images |
|---|---:|
| Training | 1,522 |
| Validation | 436 |
| Test | 218 |
| Total | 2,176 |

## 4. Final evaluation results

The final model was evaluated on the held-out test split after completing all 50 training epochs.

**Test set:** 218 images and 620 instances.

### Mask segmentation metrics

| Class | Images | Instances | Precision | Recall | Mask mAP@50 | Mask mAP@50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Pothole | 203 | 488 | 92.50% | 98.00% | 98.50% | 76.70% |
| Crack | 15 | 132 | 18.30% | 3.03% | 1.67% | 0.404% |
| Overall | 218 | 620 | 55.40% | 50.50% | 50.10% | 38.60% |

### Validation results

The validation set contained 436 images and 1,376 instances. Overall mask mAP@50 was 49.50%, and mask mAP@50-95 was 38.10%.

### Result interpretation

The final overall test mask mAP@50 is 50.10%, just above the assignment target of 50%.

Pothole segmentation performed strongly, reaching 98.50% mask mAP@50. Crack segmentation remained weak at 1.67%. The crack class had substantially fewer images than the pothole class, and its thin and irregular patterns present an additional segmentation challenge. These results indicate that more representative crack data and further model improvements are needed.

### Inference performance

- Evaluation GPU: NVIDIA Tesla T4.
- Ultralytics-reported model inference time: 13.7 ms per image.
- This corresponds to approximately 73 FPS for the measured model-inference stage only.
- This is not the end-to-end live camera FPS of the deployed application.
- Actual phone-camera pipeline FPS remains to be measured.

## 5. Application functionality



The Flask backend provides:



\- `POST /predict` — image inference and segmentation results.

\- `POST /report` — GPS-based report creation.

\- `GET /reports` — report listing.

\- `GET /reports/<id>` — individual report.

\- `GET /stats` — dashboard statistics.

\- `GET /health` — backend and model availability.

\- `GET /events` — live dashboard update events.

\- `GET /images/<name>` — stored report images.



The system calculates severity from segmentation mask area:



\- Minor: below 2% of image area.

\- Moderate: at least 2% and below 8%.

\- Severe: at least 8%.



Duplicate suppression compares the class, distance and time of previously saved reports. GPS reports with poor accuracy are skipped.



## 6. Run locally on Windows



Use Python 3.10.



```powershell

py -3.10 -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip

pip install -r requirements.txt

```



Place the trained weights at:



`model/best.pt`



Start the Flask application:



```powershell

python backend\\app.py

```



Open:



`http://127.0.0.1:5000`



For phone camera and GPS use, a secure HTTPS connection is required.



## 7. Model weights

The final YOLOv8s-seg model was trained for 50 epochs.

- Model file: `best.pt`
- Size: approximately 23.8 MB (as displayed by Hugging Face).
- Model repository: https://huggingface.co/ShravaniK123/roadwatch-yolov8s-seg
- Direct download: https://huggingface.co/ShravaniK123/roadwatch-yolov8s-seg/resolve/main/best.pt

The trained weights are hosted on Hugging Face rather than committed as a binary file in GitHub.

## 8. Road test



The required 500-metre real-road test has not yet been completed.



| Class | Passed | Correct detections | Missed | Wrong alerts |

|---|---:|---:|---:|---:|

| Pothole | Pending | Pending | Pending | Pending |

| Crack | Pending | Pending | Pending | Pending |



Road testing must be conducted safely on a footpath or roadside. Never operate the phone while driving or riding.



## 9. Deployment

The project uses a hybrid public demonstration deployment:

- Frontend: Vercel.
- Backend: Flask running on the project laptop.
- Public backend access: Cloudflare Quick Tunnel.
- ML inference: YOLOv8s-seg running through the Flask backend.
- Model weights: Hugging Face.
- Database: SQLite on the project laptop.
- Source code: GitHub.

Live frontend: https://roadwatch-ai-frontend.vercel.app

Backend health endpoint: https://inspector-cube-wife-all.trycloudflare.com/health

The Flask server, laptop and Cloudflare tunnel must remain active for live inference and reporting. Cloudflare Quick Tunnel URLs are temporary and may change when restarted. This is a hybrid demonstration deployment, not independent permanent cloud hosting.

## 10. Demo video

The project demonstration video has been recorded and uploaded to Google Drive.

It demonstrates the RoadWatch AI dashboard and mobile camera workflow.

The required 500-metre real-road test and its measured results must be documented separately if not included in the recording.

## Project Demonstration Video

[Watch RoadWatch AI Demo](https://drive.google.com/file/d/1xFUTF5o8yhBfVTv_X0UPJgr20r9SJ3z6/view?usp=sharing)

