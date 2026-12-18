import io, os, sys, tempfile
os.environ["DATA_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, "backend")
import numpy as np, app as a

def test_duplicates_and_stats():
    img = np.zeros((100, 100, 3), np.uint8)
    d = {"class": "pothole", "confidence": .9, "severity": "Minor", "polygon": [[1, 1], [9, 1], [9, 9]]}
    assert len(a.save_reports(img, [d], 21.1, 79.0, 5)) == 1
    assert a.save_reports(img, [d], 21.10001, 79.0, 5) == []   # about 1 m away
    assert len(a.save_reports(img, [d], 21.101, 79.0, 5)) == 1  # about 111 m away
    assert a.app.test_client().get("/stats").json["pothole"] == 2

def test_bad_upload():
    r = a.app.test_client().post("/predict", data={"image": (io.BytesIO(b"x"), "x.jpg")})
    assert r.status_code == 400

def test_gps_drift_makes_one_report():
    img = np.zeros((100, 100, 3), np.uint8)
    d = {"class": "crack", "confidence": .9, "severity": "Minor", "polygon": [[1, 1], [9, 1], [9, 9]]}
    assert len(a.save_reports(img, [d], 22.0, 79.0, 20)) == 1
    assert a.save_reports(img, [d], 22.00014, 79.0, 20) == []  # about 16 m drift

def test_two_potholes_in_one_frame():
    img = np.zeros((100, 100, 3), np.uint8)
    d = {"class": "pothole", "confidence": .9, "severity": "Minor", "polygon": [[1, 1], [9, 1], [9, 9]]}
    assert len(a.save_reports(img, [d, d], 23.0, 79.0, 5)) == 2
    assert a.save_reports(img, [d, d], 23.0, 79.0, 5) == []

def jpg():
    return (io.BytesIO(a.cv2.imencode(".jpg", np.zeros((100, 100, 3), np.uint8))[1].tobytes()), "x.jpg")

def test_severity_gps_health_and_missing_model(monkeypatch, tmp_path):
    c = a.app.test_client()
    assert [a.severity(x) for x in (.01, .02, .08)] == ["Minor", "Moderate", "Severe"]
    assert c.get("/health").status_code == 200 and c.get("/reports/999999").status_code == 404
    assert c.post("/report", data={"image": jpg()}).status_code == 400
    for lat in ("nan", "999"):
        assert c.post("/predict", data={"image": jpg(), "lat": lat, "lon": "1", "accuracy": "5"}).status_code == 400
    monkeypatch.setattr(a, "MODEL", tmp_path / "none.pt")
    monkeypatch.setattr(a, "model", None)
    assert c.post("/predict", data={"image": jpg()}).status_code == 503

def test_report_flow_with_stub_inference(monkeypatch):  # stub, not a real model
    d = {"class": "crack", "confidence": .8, "severity": "Minor", "polygon": [[1, 1], [9, 1], [9, 9]]}
    monkeypatch.setattr(a, "infer", lambda img: [d])
    c = a.app.test_client()
    made = c.post("/report", data={"image": jpg(), "lat": "24", "lon": "79", "accuracy": "5"}).json["reported"]
    row = c.get(f"/reports/{made[0]}").json
    assert row["cls"] == "crack" and c.get("/images/" + row["image"]).status_code == 200
