"""
MangoScan AI — Flask Backend
=============================
Implements POST /api/predict to serve the index.html frontend.

Expected request  : multipart/form-data  { image: <file> }
Expected response : JSON matching the contract in index.html's API_BASE comment

  {
    disease        : str        — detected class name
    confidence     : float 0-1  — top-1 classification confidence
    severity       : float 0-1  — diseased-area / leaf-area ratio
    all_classes    : [{ name, score }, ...]  — top-5 sorted by score
    mask_image_url : str | null — data-URI of the HSV overlay PNG
    recommendation : str        — treatment advice
  }

Quick-start
-----------
1.  Install deps:
        pip install flask flask-cors ultralytics opencv-python pillow

2.  Put your trained weights next to this file (or update the paths below):
        best_cls.pt   ← yolov8n-cls classification weights
        best_seg.pt   ← yolov8n-seg segmentation weights

3.  Run:
        python app.py
    The server starts on http://localhost:5500

4.  Open index.html in a browser — it will call this server automatically
    (API_BASE is already set to http://localhost:5500).
"""

import io
import base64
import os
import tempfile

import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  — update these paths to point at your trained .pt files
# ─────────────────────────────────────────────────────────────────────────────
CLS_MODEL_PATH = os.environ.get("CLS_MODEL_PATH", "best_cls.pt")
SEG_MODEL_PATH = os.environ.get("SEG_MODEL_PATH", "best_seg.pt")
PORT           = int(os.environ.get("PORT", 5500))

# ─────────────────────────────────────────────────────────────────────────────
# TREATMENT RECOMMENDATIONS  (keyed by class name)
# ─────────────────────────────────────────────────────────────────────────────
RECOMMENDATIONS = {
    "Anthracnose":       "Apply copper-based fungicide immediately. Remove and destroy heavily "
                         "infected leaves. Improve air circulation around the canopy.",
    "Bacterial Canker":  "Prune infected tissue with sterilised tools. Apply Bordeaux mixture "
                         "or copper oxychloride spray.",
    "Cutting Weevil":    "Use recommended insecticides. Collect and destroy fallen leaves. "
                         "Monitor for adult weevil activity.",
    "Die Back":          "Cut back infected branches to healthy wood. Apply fungicidal paste "
                         "on cut ends. Improve drainage.",
    "Gall Midge":        "Spray chlorpyrifos or dimethoate at bud-swell stage. Collect and "
                         "burn infested plant material.",
    "Healthy":           "No disease detected. Continue regular monitoring and good "
                         "agricultural practices.",
    "Powdery Mildew":    "Apply sulphur dust or wettable sulphur. Avoid overhead irrigation. "
                         "Ensure good canopy ventilation.",
    "Sooty Mould":       "Control the honeydew-secreting insects (scale, aphids) first. "
                         "Wash leaves with mild soapy water.",
}

# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING  (done once at startup)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading models…")
cls_model = YOLO(CLS_MODEL_PATH)
seg_model = YOLO(SEG_MODEL_PATH)
print("✅ Models loaded")

# ─────────────────────────────────────────────────────────────────────────────
# HSV SEGMENTATION HELPER  (from notebook cell 30)
# ─────────────────────────────────────────────────────────────────────────────
def hsv_segment_leaf(img_bgr):
    """
    Returns
        leaf_mask    – binary mask of the full leaf  (white = leaf)
        disease_mask – binary mask of diseased spots (inside leaf only)
        overlay      – coloured RGB overlay          (green = healthy, red = diseased)
    """
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ── Leaf body ────────────────────────────────────────────────────────────
    leaf_green = cv2.inRange(img_hsv, np.array([20, 20,  40]), np.array([90, 255, 255]))
    leaf_brown = cv2.inRange(img_hsv, np.array([ 5, 30,  30]), np.array([25, 255, 200]))
    leaf_raw   = cv2.bitwise_or(leaf_green, leaf_brown)

    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    leaf_mask = cv2.morphologyEx(leaf_raw,  cv2.MORPH_CLOSE, k15)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN,  k15)

    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_final = np.zeros_like(leaf_mask)
    if contours:
        cv2.drawContours(leaf_final,
                         [max(contours, key=cv2.contourArea)],
                         -1, 255, thickness=cv2.FILLED)

    # ── Disease spots ────────────────────────────────────────────────────────
    dis1 = cv2.inRange(img_hsv, np.array([ 5, 40,  20]), np.array([22, 255, 160]))
    dis2 = cv2.inRange(img_hsv, np.array([ 0,  0,   0]), np.array([180, 50,  80]))
    dis_raw      = cv2.bitwise_or(dis1, dis2)
    disease_mask = cv2.bitwise_and(dis_raw, dis_raw, mask=leaf_final)

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_CLOSE, k7)
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN,  k3)

    # ── Coloured overlay ─────────────────────────────────────────────────────
    alpha        = 0.55
    overlay      = img_rgb.astype(np.float32)
    healthy_mask = cv2.bitwise_and(leaf_final, cv2.bitwise_not(disease_mask))
    overlay[healthy_mask > 0] = (overlay[healthy_mask > 0] * (1 - alpha)
                                 + np.array([0,   200, 0]) * alpha)
    overlay[disease_mask > 0] = (overlay[disease_mask > 0] * (1 - alpha)
                                 + np.array([220, 0,   0]) * alpha)
    overlay = overlay.clip(0, 255).astype(np.uint8)

    return leaf_final, disease_mask, overlay


# ─────────────────────────────────────────────────────────────────────────────
# SEVERITY CALCULATOR  (from notebook cell 30)
# ─────────────────────────────────────────────────────────────────────────────
def calculate_severity(seg_result, img_bgr):
    """
    Returns severity as a float 0-1 (diseased pixel fraction of leaf area).
    Uses HSV-based areas + YOLO confidence.
    """
    h, w  = img_bgr.shape[:2]
    total = h * w

    # YOLO confidence (unchanged from notebook)
    confidences = []
    if seg_result.boxes is not None and len(seg_result.boxes) > 0:
        confidences = seg_result.boxes.conf.cpu().numpy().tolist()

    # HSV areas
    leaf_mask, disease_mask, _ = hsv_segment_leaf(img_bgr)
    total_leaf_area = int(np.sum(leaf_mask   > 0))
    diseased_area   = int(np.sum(disease_mask > 0))

    severity_pct = (diseased_area / total_leaf_area) if total_leaf_area > 0 else 0.0
    return float(np.clip(severity_pct, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# OVERLAY → data-URI  (so frontend can display mask without a static file server)
# ─────────────────────────────────────────────────────────────────────────────
def overlay_to_data_uri(overlay_rgb: np.ndarray) -> str:
    """Encode an RGB numpy array as a PNG data-URI."""
    pil_img = Image.fromarray(overlay_rgb)
    buf     = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64     = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


# ─────────────────────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # allow requests from the HTML page (different origin / file://)


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    POST /api/predict
    Body : multipart/form-data  { image: <file> }
    Returns JSON matching the contract defined in index.html
    """
    if "image" not in request.files:
        return jsonify({"error": "No image field in request"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save upload to a temp file so YOLO can read it
    suffix = os.path.splitext(file.filename)[-1] or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        file.save(tmp_path)

    try:
        img_bgr = cv2.imread(tmp_path)
        if img_bgr is None:
            return jsonify({"error": "Could not decode image"}), 400

        # ── Step 1: Classification ──────────────────────────────────────────
        cls_results = cls_model.predict(tmp_path, conf=0.25, verbose=False)
        pred        = cls_results[0]

        top1_id     = pred.probs.top1
        confidence  = float(pred.probs.top1conf)
        disease     = pred.names[top1_id]

        # Build all_classes (top-5 sorted by score)
        probs     = pred.probs.data.cpu().numpy()          # shape: (num_classes,)
        names     = pred.names                             # dict {id: name}
        top5_ids  = np.argsort(probs)[::-1][:5]
        all_classes = [
            {"name": names[int(i)], "score": float(probs[i])}
            for i in top5_ids
        ]

        # ── Step 2: Segmentation + Severity ────────────────────────────────
        seg_results = seg_model.predict(tmp_path, conf=0.25, verbose=False)
        severity    = calculate_severity(seg_results[0], img_bgr)

        # ── Step 3: Segmentation overlay image ─────────────────────────────
        _, _, overlay = hsv_segment_leaf(img_bgr)
        mask_image_url = overlay_to_data_uri(overlay)

        # ── Step 4: Recommendation ──────────────────────────────────────────
        recommendation = RECOMMENDATIONS.get(
            disease,
            "Consult a local agricultural extension officer for tailored advice."
        )

        response = {
            "disease":        disease,
            "confidence":     round(confidence, 4),
            "severity":       round(severity,   4),
            "all_classes":    all_classes,
            "mask_image_url": mask_image_url,
            "recommendation": recommendation,
        }
        return jsonify(response)

    finally:
        os.unlink(tmp_path)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models": {"cls": CLS_MODEL_PATH, "seg": SEG_MODEL_PATH}})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False)