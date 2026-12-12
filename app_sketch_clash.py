import base64
import io
import json
import os
import threading
import urllib.request
import webbrowser
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "shared_dataset")
TMP_CACHE_DIR = "/tmp/sketch_clash_cache"

RAW_BASE_URL = "https://raw.githubusercontent.com/joso60/sketch-clash/main"
DEFAULT_CLASSES = ["apple", "cat", "house", "car", "tree", "fish"]


def load_classes() -> list[str]:
    cls_path = os.path.join(DATA_DIR, "classes.json")
    if os.path.exists(cls_path):
        with open(cls_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASSES


CLASSES = load_classes()
_rf_model = None
_knn_model = None
_best_examples = None


def resolve_asset(rel_path: str) -> str | None:
    """Return local path if present, otherwise download from GitHub into /tmp."""
    local_path = os.path.join(BASE_DIR, rel_path)
    if os.path.exists(local_path):
        return local_path

    os.makedirs(TMP_CACHE_DIR, exist_ok=True)
    tmp_path = os.path.join(TMP_CACHE_DIR, os.path.basename(rel_path))
    if not os.path.exists(tmp_path):
        url = f"{RAW_BASE_URL}/{rel_path}"
        urllib.request.urlretrieve(url, tmp_path)
    return tmp_path if os.path.exists(tmp_path) else None


def get_rf_model():
    global _rf_model
    if _rf_model is None:
        p = resolve_asset("models/random_forest_model.joblib")
        if p and os.path.exists(p):
            _rf_model = joblib.load(p)
            if hasattr(_rf_model, "n_jobs"):
                _rf_model.n_jobs = 1
    return _rf_model


def get_knn_model():
    global _knn_model
    if _knn_model is None:
        for rel in ["models/knn_model.pkl", "models/knn_model.joblib"]:
            local_p = os.path.join(BASE_DIR, rel)
            if os.path.exists(local_p):
                _knn_model = joblib.load(local_p)
                break
        if _knn_model is None:
            p = resolve_asset("models/knn_model.pkl")
            if p and os.path.exists(p):
                _knn_model = joblib.load(p)
        if _knn_model is not None and hasattr(_knn_model, "n_jobs"):
            _knn_model.n_jobs = 1
    return _knn_model


def get_best_examples() -> dict[str, dict]:
    global _best_examples
    if _best_examples is None:
        p = resolve_asset("shared_dataset/best_examples.json")
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                _best_examples = json.load(f)
        else:
            _best_examples = {}
    return _best_examples


def preprocess_to_quickdraw(pil_img: Image.Image) -> tuple[np.ndarray, Image.Image]:
    """
    Convert user drawing to match Google Quick, Draw! format:
    28x28, uint8, black background (0), white drawing (255), flattened (1, 784).
    """
    if pil_img.mode == "RGBA":
        bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
        pil_img = Image.alpha_composite(bg, pil_img).convert("L")
    else:
        pil_img = pil_img.convert("L")

    arr = np.array(pil_img, dtype=np.uint8)
    if np.median(arr) > 127:
        arr = 255 - arr

    coords = np.argwhere(arr > 25)
    if len(coords) == 0:
        empty = np.zeros((28, 28), dtype=np.uint8)
        return empty.reshape(1, 784), Image.fromarray(empty)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = Image.fromarray(arr[y0:y1, x0:x1])

    cropped.thumbnail((26, 26), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    offset_x = (28 - cropped.width) // 2
    offset_y = (28 - cropped.height) // 2
    canvas.paste(cropped, (offset_x, offset_y))

    processed_arr = np.array(canvas, dtype=np.uint8)
    if processed_arr.max() > 0:
        processed_arr = np.clip(
            processed_arr.astype(np.float32) * (255.0 / processed_arr.max()), 0, 255
        ).astype(np.uint8)
    return processed_arr.reshape(1, 784), Image.fromarray(processed_arr)


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class PredictRequest(BaseModel):
    image_data: str


app = FastAPI(title="Sketch Clash — CPCS-331")


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sketch Clash — CPCS-331</title>
<style>
  :root {
    --bg: #0b1120;
    --surface: #111827;
    --card: #1e293b;
    --border: #334155;
    --accent: #38bdf8;
    --emerald: #10b981;
    --orange: #f97316;
    --text: #f8fafc;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; -webkit-tap-highlight-color: transparent; }
  html { -webkit-text-size-adjust: 100%; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    display: flex; justify-content: center; padding: clamp(10px, 2.5vw, 22px) clamp(10px, 2.5vw, 16px) 28px;
    min-height: 100dvh;
  }
  .wrap { width: 100%; max-width: 1080px; }
  .header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: clamp(10px, 2vw, 16px); flex-wrap: wrap; gap: 8px;
  }
  .header h1 { margin: 0; font-size: clamp(20px, 4vw, 26px); font-weight: 800; letter-spacing: -0.4px; color: var(--text); }
  .header h1 span { color: var(--accent); }
  .badge {
    background: rgba(56, 189, 248, 0.14); color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 4px 11px; border-radius: 999px; font-size: clamp(11px, 2vw, 12px); font-weight: 700;
  }
  .examples-grid {
    display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: clamp(6px, 1.5vw, 10px);
    margin-bottom: clamp(12px, 2.2vw, 18px);
  }
  .ex-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: clamp(7px, 1.5vw, 10px) 4px; text-align: center;
    cursor: pointer; transition: border-color .15s, transform .15s, background .15s;
    user-select: none;
  }
  .ex-card:hover { border-color: var(--accent); transform: translateY(-1px); }
  .ex-card:active { transform: scale(0.96); background: var(--card); }
  .ex-card svg { width: clamp(32px, 6.5vw, 58px); height: clamp(32px, 6.5vw, 58px); display: block; margin: 0 auto 4px; }
  .ex-card span { font-size: clamp(11px, 2.2vw, 13px); font-weight: 700; color: #e2e8f0; text-transform: capitalize; display: block; }
  .main-grid {
    display: grid; grid-template-columns: minmax(360px, 500px) 1fr; gap: clamp(12px, 2.5vw, 20px); align-items: start;
  }
  .panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: clamp(12px, 2.5vw, 18px);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    min-width: 0;
  }
  .canvas-wrap { display: flex; flex-direction: column; align-items: center; }
  canvas {
    background: #ffffff; border-radius: 12px; border: 2px solid var(--accent);
    cursor: crosshair; touch-action: none; overscroll-behavior: contain;
    width: 100%; max-width: 460px; height: auto; aspect-ratio: 1 / 1; display: block;
    box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.08);
  }
  .toolbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
    width: 100%; margin-top: 12px; gap: 10px 14px;
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 9px 12px;
  }
  .slider-group { display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 600; color: var(--muted); flex: 1 1 180px; min-width: 0; }
  .slider-group input[type="range"] { flex: 1; min-width: 80px; accent-color: var(--accent); cursor: pointer; height: 24px; }
  .brush-val { min-width: 36px; text-align: right; color: var(--text); font-variant-numeric: tabular-nums; }
  .live-toggle { display: flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 700; color: var(--emerald); cursor: pointer; white-space: nowrap; user-select: none; }
  .live-toggle input { accent-color: var(--emerald); width: 18px; height: 18px; cursor: pointer; }
  .btn-row { display: flex; gap: 8px; width: 100%; margin-top: 10px; }
  button {
    padding: 11px 12px; min-height: 44px; border: none; border-radius: 10px;
    font-size: clamp(13px, 2.5vw, 15px); font-weight: 700; cursor: pointer;
    transition: opacity .15s, transform .08s; touch-action: manipulation;
  }
  button:active { transform: scale(0.97); }
  .btn-predict { flex: 2; background: var(--orange); color: #fff; }
  .btn-predict:hover { opacity: 0.92; }
  .btn-undo { flex: 1; background: #334155; color: #f8fafc; }
  .btn-undo:hover { background: #475569; }
  .btn-clear { flex: 1; background: #1e293b; color: #cbd5e1; border: 1px solid var(--border); }
  .btn-clear:hover { background: #334155; }
  .preview-row {
    display: flex; align-items: center; gap: clamp(10px, 2.5vw, 16px); margin-bottom: 14px;
    padding-bottom: 12px; border-bottom: 1px solid var(--border);
  }
  .preview-wrap { text-align: center; flex-shrink: 0; }
  .preview-img {
    width: clamp(64px, 14vw, 88px); height: clamp(64px, 14vw, 88px); background: #000; border: 2px solid var(--border);
    border-radius: 10px; image-rendering: pixelated; object-fit: contain; display: block;
  }
  .preview-cap { font-size: 11px; color: var(--muted); margin-top: 4px; }
  .status-text { font-size: clamp(15px, 3vw, 17px); font-weight: 700; line-height: 1.4; }
  .status-sub { font-size: clamp(12px, 2.2vw, 13px); color: var(--muted); font-weight: 400; margin-top: 4px; }
  .model-box {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: clamp(11px, 2vw, 14px) clamp(12px, 2.2vw, 16px); margin-bottom: 12px;
  }
  .model-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 9px; gap: 8px; flex-wrap: wrap; }
  .model-title { font-size: clamp(13px, 2.5vw, 14px); font-weight: 700; color: var(--accent); }
  .model-tag { font-size: 11px; color: var(--muted); background: #0f172a; padding: 2px 8px; border-radius: 6px; white-space: nowrap; }
  .bar-row { display: flex; align-items: center; gap: 8px; margin-bottom: 7px; font-size: clamp(13px, 2.5vw, 14px); }
  .bar-row:last-child { margin-bottom: 0; }
  .bar-name { width: 58px; font-weight: 600; text-transform: capitalize; flex-shrink: 0; }
  .bar-track { flex: 1; height: 12px; background: #0f172a; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; transition: width .25s ease; }
  .bar-fill.top { background: var(--emerald); }
  .bar-fill.other { background: #475569; }
  .bar-pct { width: 50px; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; flex-shrink: 0; }
  .bar-pct.top { color: var(--emerald); }
  .bar-pct.other { color: var(--muted); }
  @media (max-width: 920px) {
    .main-grid { grid-template-columns: 1fr; }
    canvas { max-width: min(86vw, 380px); }
  }
  @media (max-width: 380px) {
    .examples-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1><span>Sketch</span> Clash</h1>
    </div>
    <span class="badge">CPCS-331 &bull; 6 Classes</span>
  </div>

  <div class="examples-grid">
    <div class="ex-card" onclick="stampBest('apple')" title="Click to stamp AI's ideal apple onto canvas">
      <svg viewBox="0 0 64 64" fill="none" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M32 16 C32 9, 36 6, 40 6" />
        <path d="M32 18 C22 14, 14 23, 14 34 C14 48, 24 56, 32 54 C40 56, 50 48, 50 34 C50 23, 42 14, 32 18 Z" />
      </svg>
      <span>apple</span>
    </div>
    <div class="ex-card" onclick="stampBest('cat')" title="Click to stamp AI's ideal cat onto canvas">
      <svg viewBox="0 0 64 64" fill="none" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M16 26 L16 11 L26 20 Q32 18 38 20 L48 11 L48 26 C52 31, 52 44, 44 50 C38 54, 26 54, 20 50 C12 44, 12 31, 16 26 Z" />
        <circle cx="26" cy="34" r="1.5" fill="#f8fafc" />
        <circle cx="38" cy="34" r="1.5" fill="#f8fafc" />
        <path d="M29 40 L32 43 L35 40" />
        <path d="M10 36 L20 38 M10 42 L20 41 M54 36 L44 38 M54 42 L44 41" />
      </svg>
      <span>cat</span>
    </div>
    <div class="ex-card" onclick="stampBest('house')" title="Click to stamp AI's ideal house onto canvas">
      <svg viewBox="0 0 64 64" fill="none" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
        <polygon points="10,30 32,12 54,30" />
        <rect x="16" y="30" width="32" height="24" />
        <rect x="27" y="40" width="10" height="14" />
      </svg>
      <span>house</span>
    </div>
    <div class="ex-card" onclick="stampBest('car')" title="Click to stamp AI's ideal car onto canvas">
      <svg viewBox="0 0 64 64" fill="none" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 38 L16 26 L44 26 L52 38 L54 46 L10 46 Z" />
        <line x1="8" y1="38" x2="56" y2="38" />
        <circle cx="20" cy="48" r="5" fill="#111827" />
        <circle cx="44" cy="48" r="5" fill="#111827" />
      </svg>
      <span>car</span>
    </div>
    <div class="ex-card" onclick="stampBest('tree')" title="Click to stamp AI's ideal tree onto canvas">
      <svg viewBox="0 0 64 64" fill="none" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M28 54 L28 38 L36 38 L36 54" />
        <path d="M18 38 C12 36, 12 26, 20 24 C18 16, 26 10, 32 10 C38 10, 46 16, 44 24 C52 26, 52 36, 46 38 Z" />
      </svg>
      <span>tree</span>
    </div>
    <div class="ex-card" onclick="stampBest('fish')" title="Click to stamp AI's ideal fish onto canvas">
      <svg viewBox="0 0 64 64" fill="none" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M18 32 C24 18, 44 18, 54 32 C44 46, 24 46, 18 32 Z" />
        <polygon points="18,32 8,22 8,42" />
        <circle cx="42" cy="29" r="1.8" fill="#f8fafc" />
      </svg>
      <span>fish</span>
    </div>
  </div>

  <div class="main-grid">
    <div class="panel canvas-wrap">
      <canvas id="pad" width="460" height="460"></canvas>
      <div class="toolbar">
        <div class="slider-group">
          <span>Brush Size</span>
          <input id="brushSlider" type="range" min="8" max="22" value="12" oninput="updateBrush(this.value)" />
          <span id="brushVal" class="brush-val">12px</span>
        </div>
        <label class="live-toggle">
          <input id="liveToggle" type="checkbox" checked />
          <span>Live Predict</span>
        </label>
      </div>
      <div class="btn-row">
        <button class="btn-predict" onclick="predict()">Predict</button>
        <button class="btn-undo" onclick="undo()">Undo</button>
        <button class="btn-clear" onclick="clearPad()">Clear</button>
      </div>
    </div>

    <div class="panel">
      <div class="preview-row">
        <div class="preview-wrap">
          <img id="preview" class="preview-img" src="" alt="28x28" />
          <div class="preview-cap">28x28 AI Input</div>
        </div>
        <div>
          <div id="status" class="status-text">Draw a shape on the canvas and click <strong>Predict</strong>.</div>
          <div class="status-sub">Tip: Draw big and centered, or click any card above to stamp an example.</div>
        </div>
      </div>

      <div class="model-box">
        <div class="model-head">
          <div class="model-title">Random Forest (Student 2)</div>
          <span class="model-tag">Active &bull; 200 Trees</span>
        </div>
        <div id="rf_bars"><span style="color:#64748b; font-size:13px;">Waiting for drawing...</span></div>
      </div>

      <div class="model-box" style="margin-bottom:0;">
        <div class="model-head">
          <div class="model-title">KNN (Student 1)</div>
          <span id="knn_tag" class="model-tag">Active &bull; K=1</span>
        </div>
        <div id="knn_bars"><span style="color:#64748b; font-size:13px;">Waiting for drawing...</span></div>
      </div>
    </div>
  </div>
</div>

<script>
const canvas = document.getElementById("pad");
const ctx = canvas.getContext("2d");
let drawing = false;
let brushSize = 12;
const history = [];

function saveState() {
  if (history.length >= 30) history.shift();
  history.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
}

function resetBg() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}
resetBg();
saveState();

function updateBrush(val) {
  brushSize = parseInt(val, 10);
  document.getElementById("brushVal").textContent = brushSize + "px";
}

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  const clientY = e.touches ? e.touches[0].clientY : e.clientY;
  return {
    x: (clientX - rect.left) * (canvas.width / rect.width),
    y: (clientY - rect.top) * (canvas.height / rect.height)
  };
}

function startDraw(e) {
  if (e.cancelable) e.preventDefault();
  if (e.pointerId !== undefined && canvas.setPointerCapture) {
    try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
  }
  saveState();
  drawing = true;
  const p = getPos(e);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  ctx.lineWidth = brushSize;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#000000";
  ctx.lineTo(p.x + 0.01, p.y + 0.01);
  ctx.stroke();
}

function moveDraw(e) {
  if (!drawing) return;
  if (e.cancelable) e.preventDefault();
  const p = getPos(e);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
  scheduleLivePredict();
}

function endDraw() {
  if (!drawing) return;
  drawing = false;
  if (document.getElementById("liveToggle").checked) {
    predict();
  }
}

if (window.PointerEvent) {
  canvas.addEventListener("pointerdown", startDraw);
  canvas.addEventListener("pointermove", moveDraw);
  window.addEventListener("pointerup", endDraw);
  window.addEventListener("pointercancel", endDraw);
} else {
  canvas.addEventListener("mousedown", startDraw);
  canvas.addEventListener("mousemove", moveDraw);
  window.addEventListener("mouseup", endDraw);
  canvas.addEventListener("touchstart", startDraw, { passive: false });
  canvas.addEventListener("touchmove", moveDraw, { passive: false });
  window.addEventListener("touchend", endDraw);
}

function undo() {
  if (history.length > 1) {
    const prev = history.pop();
    ctx.putImageData(prev, 0, 0);
  } else {
    resetBg();
  }
  if (document.getElementById("liveToggle").checked) {
    predict();
  }
}

function clearPad() {
  resetBg();
  history.length = 0;
  saveState();
  document.getElementById("preview").src = "";
  document.getElementById("status").innerHTML = "Draw a shape on the canvas and click <strong>Predict</strong>.";
  document.getElementById("rf_bars").innerHTML = '<span style="color:#64748b; font-size:13px;">Waiting for drawing...</span>';
  document.getElementById("knn_bars").innerHTML = '<span style="color:#64748b; font-size:13px;">Waiting for drawing...</span>';
}

function renderBars(elId, probs) {
  const el = document.getElementById(elId);
  const entries = Object.entries(probs)
    .filter(([, p]) => p > 0)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);
  if (!entries.length) {
    el.innerHTML = '<span style="color:#64748b; font-size:13px;">Waiting for drawing...</span>';
    return;
  }
  el.innerHTML = entries.map(([cls, p], idx) => {
    const pct = (p * 100).toFixed(1);
    const tier = idx === 0 ? "top" : "other";
    return `<div class="bar-row">
      <div class="bar-name">${cls}</div>
      <div class="bar-track"><div class="bar-fill ${tier}" style="width:${pct}%"></div></div>
      <div class="bar-pct ${tier}">${pct}%</div>
    </div>`;
  }).join("");
}

let inFlight = false;
let liveTimer = null;

function scheduleLivePredict() {
  if (!document.getElementById("liveToggle").checked) return;
  if (liveTimer || inFlight) return;
  liveTimer = setTimeout(() => {
    liveTimer = null;
    if (drawing && !inFlight) {
      predict();
    }
  }, 220);
}

async function predict() {
  if (inFlight) return;
  inFlight = true;
  try {
    const dataUrl = canvas.toDataURL("image/png");
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_data: dataUrl })
    });
    const res = await resp.json();
    if (res.preview) document.getElementById("preview").src = res.preview;
    document.getElementById("status").innerHTML = res.status;
    renderBars("rf_bars", res.rf_probs || {});
    renderBars("knn_bars", res.knn_probs || {});
  } finally {
    inFlight = false;
  }
}

async function stampBest(cls) {
  const resp = await fetch("/best-example/" + encodeURIComponent(cls));
  if (!resp.ok) return;
  const data = await resp.json();
  if (!data.image) return;

  const img = new window.Image();
  img.onload = () => {
    saveState();
    resetBg();
    const off = document.createElement("canvas");
    off.width = 28;
    off.height = 28;
    const octx = off.getContext("2d");
    octx.drawImage(img, 0, 0, 28, 28);
    const idata = octx.getImageData(0, 0, 28, 28);
    const d = idata.data;
    for (let i = 0; i < d.length; i += 4) {
      d[i] = 255 - d[i];
      d[i + 1] = 255 - d[i + 1];
      d[i + 2] = 255 - d[i + 2];
    }
    octx.putImageData(idata, 0, 0);

    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 40, 40, 380, 380);
    ctx.restore();
    predict();
  };
  img.src = data.image;
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/best-example/{cls}")
def best_example(cls: str):
    item = get_best_examples().get(cls)
    if not item:
        return {"class": cls, "confidence": 0, "image": ""}
    return item


@app.post("/predict")
def predict(req: PredictRequest):
    _, b64 = req.image_data.split(",", 1) if "," in req.image_data else ("", req.image_data)
    pil_img = Image.open(io.BytesIO(base64.b64decode(b64)))
    features, preview_28x28 = preprocess_to_quickdraw(pil_img)

    if features.max() < 20:
        return {
            "preview": pil_to_base64(preview_28x28),
            "rf_probs": {},
            "knn_probs": {},
            "status": "Canvas is empty! Please draw a sketch first.",
        }

    rf_model = get_rf_model()
    rf_probs, rf_top = {}, None
    if rf_model is not None:
        proba = rf_model.predict_proba(features)[0]
        rf_probs = {str(cls): float(p) for cls, p in zip(rf_model.classes_, proba)}
        rf_top = str(rf_model.classes_[int(np.argmax(proba))])

    knn_model = get_knn_model()
    knn_probs, knn_top = {}, None
    if knn_model is not None:
        knn_features = features.astype(np.float32)
        if hasattr(knn_model, "predict_proba"):
            proba_k = knn_model.predict_proba(knn_features)[0]
            knn_probs = {str(cls): float(p) for cls, p in zip(knn_model.classes_, proba_k)}
            knn_top = str(knn_model.classes_[int(np.argmax(proba_k))])
        else:
            pred_k = str(knn_model.predict(knn_features)[0])
            knn_probs = {pred_k: 1.0}
            knn_top = pred_k

    if rf_top and knn_top:
        if rf_top == knn_top:
            status = f"Both models agree: <span style='color:#10b981'>{rf_top}</span>"
        else:
            status = f"Disagreement: RF = <b>{rf_top}</b>, KNN = <b>{knn_top}</b>"
    elif rf_top:
        status = f"Random Forest Prediction: <span style='color:#10b981'>{rf_top}</span>"
    else:
        status = "No model loaded."

    return {
        "preview": pil_to_base64(preview_28x28),
        "rf_probs": rf_probs,
        "knn_probs": knn_probs,
        "status": status,
    }


if __name__ == "__main__":
    import uvicorn
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:7861")).start()
    uvicorn.run(app, host="127.0.0.1", port=7861, log_level="warning")
