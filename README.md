\---

title: BERAM RoadWatch

sdk: docker

app\_port: 7860

\---



\# BERAM RoadWatch



A road-damage detection and segmentation system for identifying potholes and cracks using a trained YOLOv8 segmentation model.



The application includes a Flask backend, image-upload inference, live camera detection, GPS-based reporting, a SQLite database and a Leaflet map dashboard.



\*\*Project status:\*\* Local image-upload inference and laptop-camera detection have been tested. Phone-based real-road testing and public deployment are pending.



\## 1. Technology



\- Model: YOLOv8s-seg, initialized from pretrained weights

\- Framework: Ultralytics and PyTorch

\- Backend: Flask

\- Frontend: HTML, CSS, JavaScript, React and Leaflet

\- Database: SQLite

\- Input: Road images and camera frames

\- Output: Pothole and crack segmentation masks



\## 2. Datasets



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



\## 3. Model training



\- Architecture: YOLOv8s-seg

\- Initialization: COCO-pretrained segmentation weights

\- Training platform: Google Colab with NVIDIA Tesla T4

\- Planned epochs: 50

\- Recorded training progress: 43 epochs

\- Checkpoint: `best.pt`

\- Image size: 640

\- Random seed: 42



Training stopped before the planned 50 epochs because of a Google Colab GPU usage limit. The saved best checkpoint was used for final test evaluation.



The exact augmentation configuration should be documented from the saved training configuration (`args.yaml`). Do not assume that motion-blur augmentation was applied unless it is verified.



\## 4. Test results



Results below are from evaluation on the held-out test set.



| Class | Mask mAP@50 | Mask mAP@50–95 |

|---|---:|---:|

| Pothole | 97.70% | 73.60% |

| Crack | 1.73% | 0.38% |

| Overall | 49.72% | 37.02% |



The model performs strongly on potholes but poorly on cracks. The severe class imbalance and limited number of crack test images are important limitations. The crack results must not be represented as successful crack detection performance.



\## 5. Application functionality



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



\## 6. Run locally on Windows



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



\## 7. Model weights



The trained `best.pt` file is approximately 113 MB and is excluded from ordinary Git commits.



It must be supplied separately through a suitable model-hosting or download service before deployment. The deployed backend must have the file at `model/best.pt`, or the appropriate `MODEL\_PATH` environment variable must be configured.



\## 8. Road test



The required 500-metre real-road test has not yet been completed.



| Class | Passed | Correct detections | Missed | Wrong alerts |

|---|---:|---:|---:|---:|

| Pothole | Pending | Pending | Pending | Pending |

| Crack | Pending | Pending | Pending | Pending |



Road testing must be conducted safely on a footpath or roadside. Never operate the phone while driving or riding.



\## 9. Deployment



Public deployment is pending.



The Docker configuration uses Gunicorn and listens on port 7860. Before deployment, the trained model weights must be made available to the container.



\## 10. Demo video



A 3–5 minute demonstration is required, showing:



\- Live phone camera detection.

\- Pothole and crack segmentation masks.

\- GPS reporting.

\- Map dashboard updates.

\- Image-upload inference.

\- Model evaluation results.



The real-road demonstration is pending.

