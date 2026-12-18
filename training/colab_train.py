# %% [markdown]
# Use a GPU runtime. Put datasets in /content/raw as described in README.md, then run all cells.
# %%
import subprocess, sys
ULTRA = "8.3.230"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics==" + ULTRA, "huggingface_hub"])
# %% [markdown]
# Upload raw.zip (folders as in README.md) to the top of your Google Drive. The Hugging Face set downloads itself.
# %%
import os, shutil, urllib.request, zipfile
import torch
assert torch.cuda.is_available(), "No GPU. Use Runtime > Change runtime type > T4 GPU."
from google.colab import drive
drive.mount("/content/drive")
zipfile.ZipFile("/content/drive/MyDrive/raw.zip").extractall("/content")
HF = "https://huggingface.co/datasets/keremberke/pothole-segmentation/resolve/main/data/"
for part in ("train", "valid", "test"):
    z = f"/content/{part}.zip"; urllib.request.urlretrieve(HF + part + ".zip", z)
    zipfile.ZipFile(z).extractall(f"/content/raw/coco/hf_pothole/{part}")
# %%
import hashlib, json, random, re, shutil
from pathlib import Path
import cv2, numpy as np, pandas as pd
# raw/yolo/<name>/{images,labels}/...  polygon labels
# raw/masks/<name>/{images,masks}/     binary crack masks with the same file stem
RAW, OUT = Path("/content/raw"), Path("/content/dataset")
POTHOLE_IDS = {}  # per YOLO dataset: {"name": [source ids that mean pothole]}; default [0]
EXT = {".jpg", ".jpeg", ".png"}
items, seen, skipped = [], set(), 0

hashes, bad = [], []

def add(path, lines, source):
    global skipped
    img = cv2.imread(str(path))
    digest = hashlib.md5(img.tobytes()).hexdigest() if img is not None else None
    if img is None or digest in seen: skipped += 1; return
    seen.add(digest)
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16))  # 256-bit difference hash
    h = int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).flat), 2)
    if any(bin(h ^ o).count("1") <= 6 for o in hashes): skipped += 1; return  # near duplicate
    hashes.append(h)
    ok = lambda l: len(l.split()) >= 7 and len(l.split()) % 2 and all(0 <= float(v) <= 1 for v in l.split()[1:])
    if not all(ok(l) for l in lines): bad.append(str(path)); return
    # group augmented copies and crops of one photo so they stay in one split
    group = source + path.stem.split(".rf.")[0].split("_crop")[0]
    if "crack500" in source.lower():  # crops end in two offsets: keep one photo in one split
        group = source + re.sub(r"(?<=\d_\d{6})(_\d+)+$", "", path.stem)
    items.append((path, lines, group, source))

for ds in sorted((RAW / "yolo").glob("*")):
    keep = POTHOLE_IDS.get(ds.name, [0])
    for p in sorted(ds.rglob("*")):
        if p.suffix.lower() not in EXT or "images" not in p.parts: continue
        lab = Path(str(p.parent).replace("images", "labels")) / (p.stem + ".txt")
        if not lab.exists(): continue
        rows = [l.split() for l in lab.read_text().splitlines()]
        add(p, ["0 " + " ".join(r[1:]) for r in rows if r and int(r[0]) in keep], ds.name)

for ann in sorted((RAW / "coco").rglob("*.json")):
    coco = json.loads(ann.read_text())
    cats = {c["id"] for c in coco["categories"] if "pothole" in c["name"].lower()}
    for im in coco["images"]:
        w, h = im["width"], im["height"]
        lines = ["0 " + " ".join(f"{min(max(v / (w if k % 2 == 0 else h), 0), 1):.6f}" for k, v in enumerate(poly))
                 for x in coco["annotations"] if x["image_id"] == im["id"] and x["category_id"] in cats
                 and isinstance(x["segmentation"], list) for poly in x["segmentation"]]
        add(ann.parent / im["file_name"], lines, "hf_pothole")

for ds in sorted((RAW / "masks").glob("*")):
    files = [f for f in ds.rglob("*") if f.suffix.lower() in EXT]
    is_mask = lambda f: any(k in f.parent.name.lower() for k in ("mask", "lab", "gt")) or (f.suffix == ".png" and f.with_suffix(".jpg").exists())
    masks = {f.stem.replace("_mask", ""): f for f in files if is_mask(f)}
    for p in sorted(f for f in files if not is_mask(f)):
        if p.stem not in masks: bad.append(f"{p} (mask missing)"); continue
        m = cv2.imread(str(masks[p.stem]), 0)
        if m is None: skipped += 1; continue
        m = cv2.dilate((m > 127).astype(np.uint8), np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = m.shape
        add(p, ["1 " + " ".join(f"{x/w:.6f} {y/h:.6f}" for x, y in c[:, 0]) for c in cs
                if len(c) >= 3 and cv2.contourArea(c) > 20], ds.name)

assert items, "No images found. Check /content/raw."
shutil.rmtree(OUT, ignore_errors=True)
stats = []
for i, (p, lines, group, source) in enumerate(items):
    v = int(hashlib.md5(group.encode()).hexdigest(), 16) % 10
    split = "train" if v < 7 else "val" if v < 9 else "test"
    for d in ("images", "labels"): (OUT / d / split).mkdir(parents=True, exist_ok=True)
    img, name = cv2.imread(str(p)), f"{source}_{i}"
    variants = [(name, img)]
    if split == "train" and random.random() < .2:  # motion blur + contrast, train only
        k = np.zeros((7, 7)); k[3] = 1 / 7
        variants.append((name + "_blur", cv2.convertScaleAbs(cv2.filter2D(img, -1, k), alpha=random.uniform(.7, 1.3))))
    for n, im in variants:
        cv2.imwrite(str(OUT / "images" / split / f"{n}.jpg"), im)
        (OUT / "labels" / split / f"{n}.txt").write_text("\n".join(lines))
    stats.append({"source": source, "split": split, "pothole": sum(l[0] == "0" for l in lines), "crack": sum(l[0] == "1" for l in lines)})
df = pd.DataFrame(stats); summary = df.groupby(["source", "split"]).sum()
print(summary, "\nskipped (corrupt or duplicate):", skipped, "\nrejected (bad label or no mask):", len(bad))
summary.to_csv(OUT / "dataset_summary.csv")
(OUT / "rejected.txt").write_text("\n".join(bad))
assert df[["pothole", "crack"]].sum().min() > 0, "One class has no labels. Check your folders."
(OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [pothole, crack]\n")
# %%
from ultralytics import YOLO
model = YOLO("yolov8s-seg.pt")
RUNS = "/content/drive/MyDrive/beram_runs"  # survives a Colab disconnect
model.train(data=str(OUT / "data.yaml"), epochs=50, imgsz=640, batch=16, mosaic=1.0, fliplr=.5,
            hsv_v=.4, scale=.5, project=RUNS, name="beram", exist_ok=True)
# %%
run = Path(RUNS) / "beram"; best = YOLO(run / "weights/best.pt")
m = best.val(data=str(OUT / "data.yaml"), split="test", project="/content/runs", name="test", exist_ok=True)
per = {best.names[int(c)]: {"mAP50": float(m.seg.ap50[i]), "mAP50-95": float(m.seg.ap[i]), "precision": float(m.seg.p[i]), "recall": float(m.seg.r[i])} for i, c in enumerate(m.seg.ap_class_index)}
metrics = {"architecture": "YOLOv8s-seg (COCO pretrained)", "epochs": 50, "imgsz": 640,
           "test_mask_mAP50": float(m.seg.map50), "test_mask_mAP50_95": float(m.seg.map),
           "per_class": per, "gpu_inference_fps": 1000 / m.speed["inference"],
           "datasets": sorted(df.source.unique()), "images": df.split.value_counts().to_dict()}
export = Path("/content/model"); export.mkdir(exist_ok=True)
(export / "metrics.json").write_text(json.dumps(metrics, indent=2))
for f in ("weights/best.pt", "results.png", "confusion_matrix.png", "results.csv"): shutil.copy(run / f, export)
tests = sorted((OUT / "images/test").glob("*.jpg"))
grid = [cv2.resize(r.plot(), (480, 480)) for r in best.predict(random.sample(tests, min(6, len(tests))))]
cv2.imwrite(str(export / "val_predictions.jpg"), np.hstack(grid))
(export / "training_report.md").write_text("# Training report\n\n```json\n" + json.dumps(metrics, indent=2) + "\n```\n\n## Dataset\n\n```\n" + summary.to_string() + "\n```\n\n"
    "## Training\n\n- Where: Google Colab GPU\n- Augmentation: mosaic (varied context), horizontal flip (road symmetry), brightness (lighting), "
    "scale (walking distance), motion blur and contrast on 20% of train images (moving phone, weather)\n"
    "- Epochs: 50, the assignment minimum, chosen for the deadline. Check results.png and state whether validation mAP had levelled off.\n")
shutil.copy(OUT / "dataset_summary.csv", export)
shutil.make_archive("/content/beram_model", "zip", export)
