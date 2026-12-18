import base64, json, math, os, sqlite3, threading, time, uuid
from pathlib import Path
import cv2, numpy as np
from flask import Flask, Response, jsonify, request, send_file, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DATA_DIR", ROOT / "data")); IMG = DATA / "images"
IMG.mkdir(parents=True, exist_ok=True)
MODEL = Path(os.getenv("MODEL_PATH", ROOT / "model/best.pt"))
HF_MODEL_REPO = os.getenv(
    "HF_MODEL_REPO", "ShravaniK123/roadwatch-yolov8s-seg"
).strip()
HF_MODEL_FILENAME = os.getenv("HF_MODEL_FILENAME", "best.pt")
env = lambda k, d: float(os.getenv(k, d))
CONF, IMGSZ = env("CONF", .35), int(env("IMGSZ", 416))
MODERATE, SEVERE = env("MODERATE_AREA", .02), env("SEVERE_AREA", .08)
DUP_M, DUP_S, MAX_ACC = env("DUP_METERS", 5), env("DUP_SECONDS", 3600), env("MAX_GPS_ACC", 30)
DUP_CAP = env("DUP_MAX_METERS", 20)
NAMES = ["pothole", "crack"]

app = Flask(__name__, static_folder=None)

# Allow the separately hosted Vercel frontend to call this API.
CORS_ALLOWED_ORIGINS = {
    value.strip().rstrip("/")
    for value in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
    if value.strip()
}

@app.after_request
def add_cors_headers(response):
    origin = request.headers.get("Origin", "")
    is_vercel = (
        origin.startswith("https://")
        and origin.endswith(".vercel.app")
    )

    if origin in CORS_ALLOWED_ORIGINS or is_vercel:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"

    return response

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
lock, infer_lock, model = threading.Lock(), threading.Lock(), None

def db():
    c = sqlite3.connect(DATA / "reports.db"); c.row_factory = sqlite3.Row
    return c

with db() as c:
    c.execute("CREATE TABLE IF NOT EXISTS reports(id INTEGER PRIMARY KEY, cls TEXT, conf REAL, severity TEXT, lat REAL, lon REAL, accuracy REAL, ts REAL, image TEXT)")

def resolve_model_path():
    if MODEL.is_file():
        return MODEL

    if not HF_MODEL_REPO:
        raise FileNotFoundError("No local model or Hugging Face repository configured.")

    try:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(
            repo_id=HF_MODEL_REPO,
            filename=HF_MODEL_FILENAME
        )
        return Path(downloaded)
    except Exception as e:
        raise FileNotFoundError(
            f"Could not download model from {HF_MODEL_REPO}: {e}"
        ) from e


def get_model():
    global model
    if model is None:
        from ultralytics import YOLO
        model = YOLO(str(resolve_model_path()))
    return model

def severity(ratio):
    return "Severe" if ratio >= SEVERE else "Moderate" if ratio >= MODERATE else "Minor"

def infer(img):
    h, w = img.shape[:2]
    with infer_lock:
        r = get_model().predict(img, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
    out = []
    if r.masks is not None:
        for poly, k, p in zip(r.masks.xy, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            if len(poly) < 3: continue
            ratio = float(cv2.contourArea(poly.astype(np.float32))) / (w * h)
            out.append({"class": NAMES[int(k)], "confidence": round(p, 3), "area_ratio": round(ratio, 4),
                        "severity": severity(ratio), "polygon": poly.round(1).tolist()})
    return out

def draw(img, dets):
    layer, out = img.copy(), img.copy()
    for d in dets:
        cv2.fillPoly(layer, [np.array(d["polygon"], np.int32)], (0, 140, 255) if d["class"] == "pothole" else (255, 80, 200))
    out = cv2.addWeighted(layer, .45, out, .55, 0)
    for d in dets:
        x, y = np.array(d["polygon"]).min(0).astype(int)
        cv2.putText(out, f'{d["class"]} {d["confidence"]:.2f} {d["severity"]}', (int(x), max(int(y) - 6, 14)), 0, .5, (255, 255, 255), 2)
    return out

def meters(a, b, c, d):
    p, q = math.radians(a), math.radians(c)
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(d - b) / 2) ** 2
    return 12742000 * math.asin(math.sqrt(h))

def save_reports(img, dets, lat, lon, acc):
    made, now, matched = [], time.time(), set()
    with lock, db() as c:
        for d in sorted(dets, key=lambda d: -d["confidence"]):
            near = c.execute("SELECT id,lat,lon,accuracy FROM reports WHERE cls=? AND ts>?", (d["class"], now - DUP_S)).fetchall()
            # each stored report can explain only one pothole in this frame; cracks often split into pieces, so one explains all
            hit = next((r for r in near if r["id"] not in matched and
                        meters(lat, lon, r["lat"], r["lon"]) <= max(DUP_M, min(DUP_CAP, max(acc, r["accuracy"])))), None)
            if hit:
                if d["class"] == "pothole": matched.add(hit["id"])
                continue
            name = uuid.uuid4().hex + ".jpg"
            if not cv2.imwrite(str(IMG / name), draw(img, [d])): raise OSError("Could not save the photo")
            cur = c.execute("INSERT INTO reports VALUES(NULL,?,?,?,?,?,?,?,?)",
                            (d["class"], d["confidence"], d["severity"], lat, lon, acc, now, name))
            made.append(cur.lastrowid)
            if d["class"] == "pothole": matched.add(cur.lastrowid)
    return made

def handle(auto):
    f = request.files.get("image")
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), 1) if f else None
    if img is None: return jsonify(error="Send a valid image in the 'image' field."), 400
    gps = None
    if request.form.get("lat"):
        try:
            gps = [float(request.form[k]) for k in ("lat", "lon")] + [float(request.form["accuracy"])]
            if not (abs(gps[0]) <= 90 and abs(gps[1]) <= 180 and 0 <= gps[2] < 1e6): raise ValueError
        except (KeyError, ValueError):
            return jsonify(error="Invalid GPS values."), 400
    if auto and not gps: return jsonify(error="GPS is required for a report."), 400
    try: dets = infer(img)
    except FileNotFoundError as e: return jsonify(error=str(e)), 503
    except Exception:
        app.logger.exception("inference failed")
        return jsonify(error="The model could not run. Check best.pt and the server log."), 500
    res = {"detections": dets, "width": img.shape[1], "height": img.shape[0], "reported": []}
    if (auto or request.form.get("auto") == "1") and gps and gps[2] <= MAX_ACC:
        res["reported"] = save_reports(img, dets, *gps)
    elif gps and gps[2] > MAX_ACC:
        res["skipped"] = f"GPS accuracy {gps[2]:.0f} m is worse than {MAX_ACC:.0f} m"
    if request.form.get("annotate") == "1":
        res["image"] = base64.b64encode(cv2.imencode(".jpg", draw(img, dets))[1]).decode()
    return jsonify(res)

@app.errorhandler(413)
def too_big(e): return jsonify(error="Image is larger than 10 MB."), 413

@app.post("/predict")
def predict(): return handle(False)

@app.post("/report")
def report(): return handle(True)

def rows():
    with db() as c: return [dict(r) for r in c.execute("SELECT * FROM reports ORDER BY id DESC")]

@app.get("/reports")
def reports(): return jsonify(rows())

@app.get("/reports/<int:i>")
def one(i):
    r = next((r for r in rows() if r["id"] == i), None)
    return jsonify(r) if r else (jsonify(error="Not found"), 404)

@app.get("/stats")
def stats():
    r = rows(); n = lambda k, v: sum(x[k] == v for x in r)
    return jsonify(total=len(r), pothole=n("cls", "pothole"), crack=n("cls", "crack"),
                   **{s: n("severity", s) for s in ("Minor", "Moderate", "Severe")})

@app.get("/events")
def events():
    def gen():
        last = None
        while True:
            with db() as c: cur = tuple(c.execute("SELECT COUNT(*), MAX(id) FROM reports").fetchone())
            yield f"data: {json.dumps(cur)}\n\n" if cur != last else ": ping\n\n"
            last = cur; time.sleep(1)
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})

@app.get("/health")
def health():
    try:
        path = resolve_model_path()
        return jsonify(
            status="ok",
            model_present=path.is_file(),
            model_source="local" if MODEL.is_file() else HF_MODEL_REPO
        )
    except Exception as e:
        app.logger.warning("Model health check failed: %s", e)
        return jsonify(status="ok", model_present=False)

@app.get("/model-info")
def info():
    p = ROOT / "model/metrics.json"
    return jsonify(json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None)

@app.get("/model-files/<name>")
def mfile(name):
    if name == "best.pt":
        try:
            return send_file(
                resolve_model_path(),
                as_attachment=True,
                download_name="best.pt"
            )
        except Exception:
            app.logger.exception("Could not serve model weights")
            return jsonify(error="Model weights are unavailable."), 503

    if name.endswith((".png", ".jpg", ".csv", ".md", ".svg")):
        return send_from_directory(ROOT / "model", name)

    return "", 404

@app.get("/images/<name>")
def image(name): return send_from_directory(IMG, name)

@app.get("/")
def index(): return send_from_directory(ROOT / "frontend", "index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), threaded=True)
