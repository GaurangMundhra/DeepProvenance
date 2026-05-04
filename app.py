"""
app.py — DeepProvenance Flask Application

Routes:
  GET  /                    → Upload page
  GET  /about               → Methodology page
  POST /analyze/image       → Image analysis (multipart form upload)
  POST /analyze/video       → Video analysis (multipart form upload)
  GET  /progress/<id>       → Server-Sent Events for progress streaming
  GET  /results/<id>        → Results dashboard page
  GET  /report/<id>         → Download forensic HTML report
  GET  /api/result/<id>     → JSON result for results page JS
"""

import os
import sys
import uuid
import json
import time
import queue
import threading
from pathlib import Path

from flask import (
    Flask, request, jsonify, render_template,
    send_file, abort, Response, stream_with_context
)
from flask_cors import CORS
from werkzeug.utils import secure_filename

sys.path.insert(0, str(Path(__file__).parent))
import config

# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = max(
    config.MAX_IMAGE_SIZE_MB, config.MAX_VIDEO_SIZE_MB
) * 1024 * 1024 + 1024  # bytes

# In-memory stores
_progress_queues: dict = {}   # analysis_id → queue.Queue
_results_store:  dict = {}    # analysis_id → result dict


# ─────────────────────────────────────────────────────────────────────────────
# Lazy pipeline loader
# ─────────────────────────────────────────────────────────────────────────────
_pipeline = None
_pipeline_lock = threading.Lock()


def get_pipeline():
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            from pipeline.full_pipeline import DeepProvenancePipeline
            _pipeline = DeepProvenancePipeline(device=config.DEVICE)
            _pipeline.load_models()
    return _pipeline


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────
def allowed_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in config.ALLOWED_IMAGE_EXT


def allowed_video(filename: str) -> bool:
    return Path(filename).suffix.lower() in config.ALLOWED_VIDEO_EXT


def send_progress(analysis_id: str, step: str, detail: str = "", pct: int = 0):
    """Push an SSE event into the analysis progress queue."""
    q = _progress_queues.get(analysis_id)
    if q:
        payload = json.dumps({"step": step, "detail": detail, "pct": pct})
        q.put(f"data: {payload}\n\n")


def run_image_analysis(analysis_id: str, file_path: str):
    """Background thread: run full image pipeline and store result."""
    steps = [
        (5,  "Initializing",           "Loading AI models..."),
        (20, "FrequencyAnalysis",      "Analyzing FFT frequency spectrum..."),
        (40, "LocalizingTampering",    "Running ELA + U-Net segmentation..."),
        (60, "ExtractingFingerprints", "Computing contrastive embeddings..."),
        (75, "ExplainabilityMapping",  "Generating Grad-CAM++ heatmaps..."),
        (88, "MetadataForensics",      "Analyzing EXIF metadata..."),
        (95, "FusingEvidence",         "Computing final authenticity score..."),
    ]

    try:
        pipeline = get_pipeline()

        for pct, step, detail in steps:
            send_progress(analysis_id, step, detail, pct)
            time.sleep(0.3)  # slight delay so SSE progress is visible

        result = pipeline.analyze_image(file_path, analysis_id=analysis_id)
        _results_store[analysis_id] = result
        send_progress(analysis_id, "Done", "Analysis complete!", 100)

    except Exception as e:
        import traceback
        _results_store[analysis_id] = {"error": str(e), "traceback": traceback.format_exc()}
        send_progress(analysis_id, "Error", str(e), 100)

    finally:
        q = _progress_queues.get(analysis_id)
        if q:
            q.put("data: {\"step\": \"CLOSE\"}\n\n")


def run_video_analysis(analysis_id: str, file_path: str):
    """Background thread: run full video pipeline and store result."""
    steps = [
        (5,  "Initializing",        "Loading models..."),
        (15, "ExtractingFrames",    "Extracting video frames..."),
        (35, "ScoringFrames",       "Analyzing each frame individually..."),
        (55, "OpticalFlow",         "Computing optical flow consistency..."),
        (75, "TemporalLSTM",        "Running temporal deepfake detector..."),
        (88, "MetadataForensics",   "Analyzing metadata..."),
        (95, "FusingEvidence",      "Computing authenticity score..."),
    ]

    try:
        pipeline = get_pipeline()

        for pct, step, detail in steps:
            send_progress(analysis_id, step, detail, pct)
            time.sleep(0.5)

        result = pipeline.analyze_video(file_path, analysis_id=analysis_id)
        _results_store[analysis_id] = result
        send_progress(analysis_id, "Done", "Video analysis complete!", 100)

    except Exception as e:
        import traceback
        _results_store[analysis_id] = {"error": str(e)}
        send_progress(analysis_id, "Error", str(e), 100)

    finally:
        q = _progress_queues.get(analysis_id)
        if q:
            q.put("data: {\"step\": \"CLOSE\"}\n\n")


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/analyzing/<analysis_id>")
def analyzing(analysis_id: str):
    return render_template("analyzing.html", analysis_id=analysis_id)


@app.route("/results/<analysis_id>")
def results(analysis_id: str):
    return render_template("results.html", analysis_id=analysis_id)


@app.route("/analyze/image", methods=["POST"])
def analyze_image():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if not f.filename or not allowed_image(f.filename):
        return jsonify({"error": "Invalid file type. Accepted: jpg, png, webp"}), 400

    # Check size (werkzeug won't block oversized files via MAX_CONTENT_LENGTH for all cases)
    f.seek(0, 2)
    size_mb = f.tell() / (1024 * 1024)
    f.seek(0)
    if size_mb > config.MAX_IMAGE_SIZE_MB:
        return jsonify({"error": f"File too large (max {config.MAX_IMAGE_SIZE_MB}MB)"}), 413

    analysis_id = str(uuid.uuid4())[:8]
    filename    = secure_filename(f.filename)
    save_path   = config.UPLOADS_DIR / f"{analysis_id}_{filename}"
    f.save(str(save_path))

    # Set up progress queue
    _progress_queues[analysis_id] = queue.Queue()

    # Run analysis in background thread
    t = threading.Thread(
        target=run_image_analysis, args=(analysis_id, str(save_path)), daemon=True
    )
    t.start()

    return jsonify({
        "analysis_id": analysis_id,
        "redirect":    f"/analyzing/{analysis_id}",
    })


@app.route("/analyze/video", methods=["POST"])
def analyze_video():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if not f.filename or not allowed_video(f.filename):
        return jsonify({"error": "Invalid file type. Accepted: mp4, avi, mov"}), 400

    f.seek(0, 2)
    size_mb = f.tell() / (1024 * 1024)
    f.seek(0)
    if size_mb > config.MAX_VIDEO_SIZE_MB:
        return jsonify({"error": f"File too large (max {config.MAX_VIDEO_SIZE_MB}MB)"}), 413

    analysis_id = str(uuid.uuid4())[:8]
    filename    = secure_filename(f.filename)
    save_path   = config.UPLOADS_DIR / f"{analysis_id}_{filename}"
    f.save(str(save_path))

    _progress_queues[analysis_id] = queue.Queue()

    t = threading.Thread(
        target=run_video_analysis, args=(analysis_id, str(save_path)), daemon=True
    )
    t.start()

    return jsonify({
        "analysis_id": analysis_id,
        "redirect":    f"/analyzing/{analysis_id}",
    })


@app.route("/progress/<analysis_id>")
def progress_stream(analysis_id: str):
    """Server-Sent Events endpoint for real-time analysis progress."""
    q = _progress_queues.get(analysis_id)
    if q is None:
        # Return a one-shot done event if analysis already finished
        def already_done():
            yield 'data: {"step": "Done", "pct": 100}\n\n'
            yield 'data: {"step": "CLOSE"}\n\n'
        return Response(stream_with_context(already_done()), content_type="text/event-stream")

    def generate():
        while True:
            try:
                msg = q.get(timeout=30)
                yield msg
                if '"CLOSE"' in msg:
                    break
            except queue.Empty:
                yield "data: {\"step\": \"heartbeat\"}\n\n"

    return Response(
        stream_with_context(generate()),
        content_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/result/<analysis_id>")
def api_result(analysis_id: str):
    """Return the JSON result for an analysis."""
    result = _results_store.get(analysis_id)
    if result is None:
        return jsonify({"status": "pending"}), 202

    # Serialize numpy arrays and special types
    def _serialize(obj):
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        raise TypeError(f"Not serializable: {type(obj)}")

    return Response(
        json.dumps(result, default=_serialize),
        content_type="application/json",
    )


@app.route("/report/<analysis_id>")
def download_report(analysis_id: str):
    """Serve the generated HTML forensic report for download."""
    report_path = config.OUTPUTS_DIR / f"report_{analysis_id}.html"
    if not report_path.exists():
        abort(404)
    return send_file(
        str(report_path),
        as_attachment=True,
        download_name=f"forensic_report_{analysis_id}.html",
        mimetype="text/html",
    )


@app.route("/view-report/<analysis_id>")
def view_report(analysis_id: str):
    """View the HTML report inline (not as download)."""
    report_path = config.OUTPUTS_DIR / f"report_{analysis_id}.html"
    if not report_path.exists():
        abort(404)
    return send_file(str(report_path), mimetype="text/html")


@app.errorhandler(413)
def request_entity_too_large(_):
    return jsonify({"error": "File too large"}), 413


@app.errorhandler(404)
def not_found(_):
    return render_template("index.html"), 404


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"[DeepProvenance] Starting server on http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    print(f"[DeepProvenance] Device: {config.DEVICE}")
    print(f"[DeepProvenance] Upload dir: {config.UPLOADS_DIR}")
    print("[DeepProvenance] Models will load on first analysis request.")
    print("[DeepProvenance] Open http://localhost:5000 in your browser.")

    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
        threaded=True,
    )
