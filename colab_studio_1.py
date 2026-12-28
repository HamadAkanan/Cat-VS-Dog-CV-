"""
Cat vs. Dog Studio — Inline Google Colab Edition (Zero Servers, Zero Ports, Zero Tunnels)

Upload this single file (`colab_studio.py`) to the root of your GitHub repository,
then run inside Google Colab:

    from colab_studio import launch_studio
    launch_studio()

It renders the full Apple / Adobe Lightroom-style OpenCV + CNN studio directly
inside your Colab notebook cell with a built-in Fullscreen button.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from IPython.display import HTML, JSON, display

from src.image_editor import EditParams, apply_edits

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "static" / "samples"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "cat_dog_cnn.keras"
IMG_INPUT_SIZE = (128, 128)

_MODEL = None
_MODEL_PATH_USED: Optional[str] = None
_IMAGE_CACHE: Dict[str, np.ndarray] = {}

SAMPLE_CATALOG = [
    {"id": "cat_tabby.jpg", "title": "Tabby Cat", "subtitle": "Neutral Studio"},
    {"id": "cat_white.jpg", "title": "White Cat", "subtitle": "Bright Window"},
    {"id": "dog_retriever.jpg", "title": "Golden Retriever", "subtitle": "Daylight Park"},
    {"id": "dog_terrier.jpg", "title": "Terrier", "subtitle": "Low-Light Indoor"},
]


def _load_model(model_path: str | Path = DEFAULT_MODEL_PATH):
    global _MODEL, _MODEL_PATH_USED
    p = Path(model_path)
    if _MODEL is not None and _MODEL_PATH_USED == str(p):
        return _MODEL
    if not p.exists():
        _MODEL = None
        _MODEL_PATH_USED = None
        return None
    import tensorflow as tf

    _MODEL = tf.keras.models.load_model(str(p))
    _MODEL_PATH_USED = str(p)
    return _MODEL


def _cap_size(img: np.ndarray, max_dim: int = 860) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _encode_jpg(img_bgr: np.ndarray, quality: int = 84) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_thumb(path: Path) -> str:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return ""
    small = cv2.resize(img, (180, 135), interpolation=cv2.INTER_AREA)
    return _encode_jpg(small, quality=78)


def _predict_bgr(img_bgr: np.ndarray) -> Dict[str, Any]:
    if _MODEL is None:
        return {
            "available": False,
            "label": "Preview Mode",
            "cat_prob": None,
            "dog_prob": None,
            "confidence": None,
            "inference_ms": 0.0,
        }
    t0 = cv2.getTickCount()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_INPUT_SIZE, interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
    dog_prob = float(_MODEL.predict(batch, verbose=0)[0][0])
    t1 = cv2.getTickCount()

    cat_prob = 1.0 - dog_prob
    label = "Dog" if dog_prob >= 0.5 else "Cat"
    conf = max(cat_prob, dog_prob)
    infer_ms = ((t1 - t0) / cv2.getTickFrequency()) * 1000.0
    return {
        "available": True,
        "label": label,
        "cat_prob": round(cat_prob * 100.0, 2),
        "dog_prob": round(dog_prob * 100.0, 2),
        "confidence": round(conf * 100.0, 2),
        "inference_ms": round(infer_ms, 2),
    }


def _get_source_image(payload: Dict[str, Any]) -> np.ndarray:
    upload_b64 = payload.get("upload_b64")
    sample_id = payload.get("sample_id")

    if upload_b64:
        raw_b64 = upload_b64.split(",", 1)[-1]
        data = base64.b64decode(raw_b64)
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode uploaded image.")
        img = _cap_size(img)
        _IMAGE_CACHE["__upload__"] = img
        return img

    if sample_id == "__upload__" and "__upload__" in _IMAGE_CACHE:
        return _IMAGE_CACHE["__upload__"]

    safe_name = Path(sample_id or "").name
    if safe_name in _IMAGE_CACHE:
        return _IMAGE_CACHE[safe_name]

    target = SAMPLES_DIR / safe_name
    if not target.exists():
        raise FileNotFoundError(f"Sample image not found: {safe_name}")
    img = cv2.imread(str(target), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read {target}")
    img = _cap_size(img)
    _IMAGE_CACHE[safe_name] = img
    return img


def _cb_process(payload_json: str):
    payload = json.loads(payload_json)
    orig_bgr = _get_source_image(payload)
    params = EditParams.from_dict(payload.get("params") or {})
    include_orig = bool(payload.get("include_original", False))

    edited_bgr, meta = apply_edits(orig_bgr, params)
    edited_pred = _predict_bgr(edited_bgr)

    out: Dict[str, Any] = {
        "edited_image": _encode_jpg(edited_bgr, quality=85),
        "meta": meta,
        "prediction": edited_pred,
    }
    if include_orig:
        out["original_image"] = _encode_jpg(orig_bgr, quality=85)
        out["original_prediction"] = _predict_bgr(orig_bgr)
    return JSON(out)


def _build_samples_payload():
    items = []
    for item in SAMPLE_CATALOG:
        p = SAMPLES_DIR / item["id"]
        if p.exists():
            items.append({**item, "thumb": _encode_thumb(p)})
    return items


def _build_html(samples_json: str, model_loaded: bool) -> str:
    status_cls = "live" if model_loaded else ""
    status_text = "CNN Model Live" if model_loaded else "Editor Ready · Model Missing"
    pred_note = (
        "Adjust any OpenCV slider to test how edits shift prediction confidence."
        if model_loaded
        else "Train first or place cat_dog_cnn.keras inside models/ for live predictions."
    )

    return f"""
<div id="cd-studio-root">
  <style>
    #cd-studio-root {{
      --bg-app: #0a0a0c; --bg-panel: #141416; --bg-elevated: #1d1d21; --bg-hover: #26262b;
      --border: rgba(255,255,255,.09); --border-strong: rgba(255,255,255,.17);
      --text: #f5f5f7; --text-muted: #98989f; --text-dim: #6e6e73;
      --accent: #0a84ff; --accent-soft: rgba(10,132,255,.18);
      --green: #30d158; --cat: #ff9f0a; --dog: #0a84ff;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
      color: var(--text); background: var(--bg-app); font-size: 12.5px;
      border-radius: 14px; overflow: hidden; border: 1px solid var(--border);
      display: flex; flex-direction: column; height: 760px; width: 100%; box-sizing: border-box;
    }}
    #cd-studio-root:fullscreen,
    #cd-studio-root.cd-expanded {{ position: fixed; inset: 0; z-index: 99999; height: 100vh; width: 100vw; border-radius: 0; border: none; }}
    #cd-studio-root * {{ box-sizing: border-box; }}

    .cd-topbar {{
      height: 52px; padding: 0 14px; display: flex; align-items: center; justify-content: space-between;
      background: rgba(20,20,22,.94); border-bottom: 1px solid var(--border); flex-shrink: 0;
    }}
    .cd-brand {{ display: flex; align-items: center; gap: 9px; }}
    .cd-mark {{
      width: 30px; height: 30px; border-radius: 8px;
      background: linear-gradient(145deg,#2997ff,#0a84ff); color: #fff;
      display: grid; place-items: center; font-weight: 700; font-size: 14px;
    }}
    .cd-title {{ font-size: 13px; font-weight: 600; display: block; line-height: 1.15; }}
    .cd-sub {{ font-size: 10.5px; color: var(--text-muted); display: block; }}
    .cd-actions {{ display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }}
    .cd-btn {{
      border: 1px solid var(--border); background: var(--bg-elevated); color: var(--text);
      font-size: 11.5px; font-weight: 500; padding: 5px 12px; border-radius: 999px;
      cursor: pointer; transition: .15s;
    }}
    .cd-btn:hover {{ background: var(--bg-hover); border-color: var(--border-strong); }}
    .cd-btn.active {{ background: var(--accent-soft); border-color: var(--accent); color: #7cc0ff; }}
    .cd-btn.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    .cd-status {{
      display: flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
      border: 1px solid var(--border); background: rgba(255,255,255,.04); font-size: 11px; color: var(--text-muted);
    }}
    .cd-dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--cat); }}
    .cd-status.live .cd-dot {{ background: var(--green); box-shadow: 0 0 8px rgba(48,209,88,.8); }}
    .cd-status.live {{ color: var(--text); }}

    .cd-main {{
      flex: 1; display: grid; grid-template-columns: 222px 1fr 296px; overflow: hidden; min-height: 0;
    }}
    .cd-panel {{ background: var(--bg-panel); display: flex; flex-direction: column; overflow: hidden; min-height: 0; }}
    .cd-left {{ border-right: 1px solid var(--border); padding: 12px; gap: 14px; overflow-y: auto; }}
    .cd-right {{ border-left: 1px solid var(--border); }}
    .cd-label {{
      margin: 0 0 8px; font-size: 10px; font-weight: 600; text-transform: uppercase;
      letter-spacing: .08em; color: var(--text-dim);
    }}

    .cd-upload {{
      display: flex; flex-direction: column; align-items: center; gap: 4px; padding: 12px 8px;
      border: 1px dashed var(--border-strong); border-radius: 10px; cursor: pointer;
      background: rgba(255,255,255,.02); text-align: center; transition: .15s;
    }}
    .cd-upload:hover {{ border-color: var(--accent); background: var(--accent-soft); }}
    .cd-samples {{ display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }}
    .cd-sample {{
      padding: 0; border: 1.5px solid transparent; border-radius: 8px; overflow: hidden;
      background: var(--bg-elevated); color: var(--text); cursor: pointer; text-align: left;
    }}
    .cd-sample.active {{ border-color: var(--accent); }}
    .cd-sample img {{ width: 100%; height: 56px; object-fit: cover; display: block; }}
    .cd-sample span {{ display: block; padding: 4px 6px; font-size: 10px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

    .cd-presets {{ display: flex; flex-direction: column; gap: 5px; }}
    .cd-preset {{
      display: flex; justify-content: space-between; align-items: center;
      padding: 7px 9px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--bg-elevated); color: var(--text); font-size: 11px; cursor: pointer;
    }}
    .cd-preset:hover {{ background: var(--bg-hover); }}
    .cd-preset small {{ color: var(--text-dim); font-size: 9.5px; }}

    .cd-viewport {{
      display: flex; flex-direction: column; min-width: 0; min-height: 0;
      background: radial-gradient(circle at center,#15151a 0%,#08080a 100%);
    }}
    .cd-stage {{
      position: relative; flex: 1; display: grid; place-items: center; padding: 18px; overflow: hidden; min-height: 0;
    }}
    .cd-frame {{
      position: relative; max-width: 100%; max-height: 100%; border-radius: 10px; overflow: hidden;
      box-shadow: 0 20px 60px rgba(0,0,0,.65), 0 0 0 1px rgba(255,255,255,.08);
      background: #111;
    }}
    .cd-frame img {{ display: block; max-width: 100%; max-height: calc(760px - 140px); width: auto; height: auto; }}
    #cd-studio-root:fullscreen .cd-frame img,
    #cd-studio-root.cd-expanded .cd-frame img {{ max-height: calc(100vh - 140px); }}
    .cd-compare-ov {{ position: absolute; inset: 0; overflow: hidden; clip-path: inset(0 50% 0 0); pointer-events: none; }}
    .cd-compare-ov img {{ width: 100%; height: 100%; object-fit: fill; }}
    .cd-divider {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 2px; background: #fff; pointer-events: none; }}
    .cd-compare-range {{ position: absolute; bottom: 10px; width: 220px; accent-color: var(--accent); }}
    .cd-badge {{
      position: absolute; top: 10px; padding: 3px 9px; border-radius: 999px; font-size: 10px; font-weight: 600;
      background: rgba(0,0,0,.65); border: 1px solid rgba(255,255,255,.15);
    }}
    .cd-badge-l {{ left: 10px; }} .cd-badge-r {{ right: 10px; }}

    .cd-tele {{
      height: 38px; display: flex; align-items: center; justify-content: center; gap: 20px;
      border-top: 1px solid var(--border); background: rgba(20,20,22,.75); font-size: 10.5px; flex-shrink: 0;
    }}
    .cd-tele span {{ color: var(--text-dim); margin-right: 4px; }}
    .cd-tele b {{ color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }}

    .cd-tabs {{ display: grid; grid-template-columns: repeat(4,1fr); gap: 4px; padding: 10px 12px 7px; border-bottom: 1px solid var(--border); }}
    .cd-tab {{
      border: none; background: transparent; color: var(--text-muted); font-size: 11px; font-weight: 500;
      padding: 6px 2px; border-radius: 7px; cursor: pointer;
    }}
    .cd-tab.active {{ color: #fff; background: var(--bg-elevated); box-shadow: inset 0 0 0 1px var(--border); }}
    .cd-scroll {{ flex: 1; overflow-y: auto; padding: 12px 14px; min-height: 0; }}
    .cd-pane {{ display: none; }} .cd-pane.active {{ display: block; }}
    .cd-group {{ font-size: 10.5px; font-weight: 600; color: var(--text-muted); margin: 13px 0 8px; display: flex; align-items: center; gap: 6px; }}
    .cd-group:first-child {{ margin-top: 2px; }}
    .cd-chip {{ font-size: 9px; padding: 1px 6px; border-radius: 999px; background: rgba(10,132,255,.15); color: #6ab5ff; }}

    .cd-ctrl {{ margin-bottom: 11px; }}
    .cd-ctrl-h {{ display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 5px; }}
    .cd-ctrl-h output {{ color: var(--text-muted); font-variant-numeric: tabular-nums; }}
    #cd-studio-root input[type="range"] {{
      -webkit-appearance: none; appearance: none; width: 100%; height: 3px; border-radius: 999px; background: #2f2f35; outline: none;
    }}
    #cd-studio-root input[type="range"]::-webkit-slider-thumb {{
      -webkit-appearance: none; width: 12px; height: 12px; border-radius: 50%; background: #f5f5f7; cursor: pointer;
    }}
    .cd-seg {{ display: grid; grid-template-columns: repeat(3,1fr); gap: 2px; background: var(--bg-app); padding: 3px; border-radius: 8px; border: 1px solid var(--border); }}
    .cd-seg button {{ border: none; background: transparent; color: var(--text-muted); font-size: 10.5px; padding: 5px 2px; border-radius: 6px; cursor: pointer; }}
    .cd-seg button.active {{ background: var(--bg-elevated); color: #fff; }}
    .cd-row2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 7px; margin-bottom: 10px; }}
    .cd-select {{ width: 100%; padding: 6px 8px; border-radius: 7px; border: 1px solid var(--border); background: var(--bg-elevated); color: #fff; font-size: 11px; }}

    .cd-pred {{ border-top: 1px solid var(--border); padding: 12px 14px 14px; background: #18181c; flex-shrink: 0; }}
    .cd-pred-h {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
    .cd-delta {{ font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 999px; background: rgba(255,69,58,.18); color: #ff6961; }}
    .cd-delta.up {{ background: rgba(48,209,88,.18); color: var(--green); }}
    .cd-pred-main {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }}
    .cd-pred-lbl {{ font-size: 17px; font-weight: 700; }}
    .cd-pred-conf {{ font-size: 15px; font-weight: 600; color: var(--accent); font-variant-numeric: tabular-nums; }}
    .cd-prob {{ display: grid; grid-template-columns: 28px 1fr 44px; gap: 7px; align-items: center; font-size: 11px; margin-bottom: 5px; }}
    .cd-track {{ height: 6px; background: #2a2a30; border-radius: 999px; overflow: hidden; }}
    .cd-fill {{ height: 100%; border-radius: 999px; transition: width .2s; }}
    .cd-fill-cat {{ background: linear-gradient(90deg,#ff9f0a,#ffb340); }}
    .cd-fill-dog {{ background: linear-gradient(90deg,#0a84ff,#5ac8fa); }}
    .cd-note {{ margin: 6px 0 0; font-size: 10px; color: var(--text-dim); line-height: 1.35; }}
  </style>

  <div class="cd-topbar">
    <div class="cd-brand">
      <div class="cd-mark">CV</div>
      <div>
        <span class="cd-title">Cat vs. Dog Studio</span>
        <span class="cd-sub">OpenCV Darkroom &middot; Inline Colab Edition</span>
      </div>
    </div>
    <div class="cd-actions">
      <button class="cd-btn" id="cd-btn-compare">Before / After</button>
      <button class="cd-btn" id="cd-btn-reset">Reset All</button>
      <button class="cd-btn" id="cd-btn-download">Export JPG</button>
      <button class="cd-btn primary" id="cd-btn-fs">&#x26F6; Full Screen</button>
    </div>
    <div class="cd-status {status_cls}">
      <span class="cd-dot"></span>
      <span>{status_text}</span>
    </div>
  </div>

  <div class="cd-main">
    <div class="cd-panel cd-left">
      <div>
        <div class="cd-label">Import</div>
        <label class="cd-upload" for="cd-file">
          <input type="file" id="cd-file" accept="image/*" hidden />
          <strong style="font-size:11.5px;">Upload Photo</strong>
          <small style="color:var(--text-dim);font-size:10px;">JPG, PNG, WEBP</small>
        </label>
      </div>
      <div>
        <div class="cd-label">Suggested Photos</div>
        <div class="cd-samples" id="cd-samples"></div>
      </div>
      <div>
        <div class="cd-label">Hard-Test Presets</div>
        <div class="cd-presets">
          <button class="cd-preset" data-preset="low_light"><span>Low Light</span><small>Dark + Noise</small></button>
          <button class="cd-preset" data-preset="salt_pepper"><span>Heavy Grain</span><small>Salt &amp; Pepper</small></button>
          <button class="cd-preset" data-preset="retro_2bit"><span>2-Bit Quantized</span><small>Ch 1.3</small></button>
          <button class="cd-preset" data-preset="aliased"><span>Aliased 6&times;</span><small>Ch 1.3</small></button>
          <button class="cd-preset" data-preset="tilted_crop"><span>Tilted &amp; Crop</span><small>Ch 5.2</small></button>
          <button class="cd-preset" data-preset="noir"><span>Noir Mono</span><small>Gray + Edge</small></button>
        </div>
      </div>
    </div>

    <div class="cd-viewport">
      <div class="cd-stage">
        <div class="cd-frame">
          <img id="cd-img-edited" alt="Edited" />
          <div class="cd-compare-ov" id="cd-compare-ov" hidden><img id="cd-img-orig" alt="Original" /></div>
          <div class="cd-divider" id="cd-divider" hidden></div>
          <span class="cd-badge cd-badge-l" id="cd-b-l" hidden>Original</span>
          <span class="cd-badge cd-badge-r" id="cd-b-r" hidden>Edited</span>
        </div>
        <input type="range" min="0" max="100" value="50" id="cd-compare-range" class="cd-compare-range" hidden />
      </div>
      <div class="cd-tele">
        <div><span>OpenCV</span><b id="cd-t-proc">— ms</b></div>
        <div><span>Inference</span><b id="cd-t-inf">— ms</b></div>
        <div><span>Size</span><b id="cd-t-dim">—</b></div>
        <div><span>Quant</span><b id="cd-t-q">256 lvl (8-bit)</b></div>
        <div><span>Sample</span><b id="cd-t-s">1&times;</b></div>
      </div>
    </div>

    <div class="cd-panel cd-right">
      <div class="cd-tabs">
        <button class="cd-tab active" data-tab="light">Light</button>
        <button class="cd-tab" data-tab="color">Color</button>
        <button class="cd-tab" data-tab="geometry">Geometry</button>
        <button class="cd-tab" data-tab="effects">Effects</button>
      </div>
      <div class="cd-scroll">
        <div class="cd-pane active" id="cd-pane-light">
          <div class="cd-group">Tone &amp; Exposure</div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Brightness</span><output id="cd-v-brightness">0</output></div><input type="range" min="-100" max="100" step="1" value="0" data-k="brightness"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Contrast</span><output id="cd-v-contrast">0</output></div><input type="range" min="-100" max="100" step="1" value="0" data-k="contrast"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Highlights</span><output id="cd-v-highlights">0</output></div><input type="range" min="-100" max="100" step="1" value="0" data-k="highlights"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Gamma Curve</span><output id="cd-v-gamma">1.00</output></div><input type="range" min="0.3" max="2.5" step="0.05" value="1" data-k="gamma"></div>
        </div>

        <div class="cd-pane" id="cd-pane-color">
          <div class="cd-group">HSV &amp; Color Space <span class="cd-chip">Ch 5.2</span></div>
          <div class="cd-ctrl"><div class="cd-seg" data-sk="color_space"><button class="active" data-v="rgb">RGB</button><button data-v="gray">Gray</button><button data-v="hsv_vis">HSV</button></div></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Saturation</span><output id="cd-v-saturation">0</output></div><input type="range" min="-100" max="100" step="1" value="0" data-k="saturation"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Hue Shift</span><output id="cd-v-hue_shift">0&deg;</output></div><input type="range" min="-90" max="90" step="1" value="0" data-k="hue_shift"></div>
          <div class="cd-group">BGR Channel Gains <span class="cd-chip">Ch 5</span></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Red Channel</span><output id="cd-v-red_gain">1.00</output></div><input type="range" min="0" max="2" step="0.05" value="1" data-k="red_gain"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Green Channel</span><output id="cd-v-green_gain">1.00</output></div><input type="range" min="0" max="2" step="0.05" value="1" data-k="green_gain"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Blue Channel</span><output id="cd-v-blue_gain">1.00</output></div><input type="range" min="0" max="2" step="0.05" value="1" data-k="blue_gain"></div>
        </div>

        <div class="cd-pane" id="cd-pane-geometry">
          <div class="cd-group">Reflect &amp; Rotate</div>
          <div class="cd-row2">
            <button class="cd-btn" id="cd-flip-h">Flip Horiz</button>
            <button class="cd-btn" id="cd-flip-v">Flip Vert</button>
          </div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Rotate</span><output id="cd-v-rotate">0&deg;</output></div><input type="range" min="-180" max="180" step="1" value="0" data-k="rotate"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Zoom / Scale</span><output id="cd-v-scale">1.00&times;</output></div><input type="range" min="0.5" max="2" step="0.05" value="1" data-k="scale"></div>
          <div class="cd-ctrl"><div class="cd-seg" data-sk="interpolation"><button class="active" data-v="linear">Linear</button><button data-v="area">Area</button><button data-v="cubic">Cubic</button></div></div>
          <div class="cd-group">ROI Crop <span class="cd-chip">Ch 5</span></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Crop X</span><output id="cd-v-crop_x">0%</output></div><input type="range" min="0" max="60" step="1" value="0" data-k="crop_x"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Crop Y</span><output id="cd-v-crop_y">0%</output></div><input type="range" min="0" max="60" step="1" value="0" data-k="crop_y"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Crop Width</span><output id="cd-v-crop_w">100%</output></div><input type="range" min="25" max="100" step="1" value="100" data-k="crop_w"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Crop Height</span><output id="cd-v-crop_h">100%</output></div><input type="range" min="25" max="100" step="1" value="100" data-k="crop_h"></div>
          <div class="cd-group">Affine &amp; Perspective <span class="cd-chip">Ch 5.2</span></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Translate X</span><output id="cd-v-translate_x">0%</output></div><input type="range" min="-35" max="35" step="1" value="0" data-k="translate_x"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Translate Y</span><output id="cd-v-translate_y">0%</output></div><input type="range" min="-35" max="35" step="1" value="0" data-k="translate_y"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Shear</span><output id="cd-v-shear_x">0.00</output></div><input type="range" min="-0.4" max="0.4" step="0.02" value="0" data-k="shear_x"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Perspective</span><output id="cd-v-perspective">0.00</output></div><input type="range" min="-0.35" max="0.35" step="0.02" value="0" data-k="perspective"></div>
          <div class="cd-group">Border Padding <span class="cd-chip">Ch 5</span></div>
          <div class="cd-ctrl">
            <select id="cd-border-type" class="cd-select">
              <option value="none">None</option>
              <option value="constant">BORDER_CONSTANT</option>
              <option value="reflect">BORDER_REFLECT</option>
              <option value="reflect_101">BORDER_REFLECT_101</option>
              <option value="replicate">BORDER_REPLICATE</option>
              <option value="wrap">BORDER_WRAP</option>
            </select>
          </div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Border Size</span><output id="cd-v-border_size">0 px</output></div><input type="range" min="0" max="60" step="2" value="0" data-k="border_size"></div>
        </div>

        <div class="cd-pane" id="cd-pane-effects">
          <div class="cd-group">Detail &amp; Noise <span class="cd-chip">Ch 2</span></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Sharpness</span><output id="cd-v-sharpness">0</output></div><input type="range" min="0" max="100" step="1" value="0" data-k="sharpness"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Median Denoise <span class="cd-chip">Ch 5</span></span><output id="cd-v-denoise_median">Off</output></div><input type="range" min="0" max="15" step="2" value="0" data-k="denoise_median"></div>
          <div class="cd-ctrl"><div class="cd-seg" data-sk="noise_type"><button class="active" data-v="none">Off</button><button data-v="gaussian">Gaussian</button><button data-v="salt_pepper">Salt/Pepper</button></div></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Noise Amount</span><output id="cd-v-noise_amount">0</output></div><input type="range" min="0" max="100" step="1" value="0" data-k="noise_amount"></div>
          <div class="cd-group">Sampling &amp; Quantization <span class="cd-chip">Ch 1.3</span></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Subsampling</span><output id="cd-v-sampling_factor">1&times;</output></div><input type="range" min="1" max="12" step="1" value="1" data-k="sampling_factor"></div>
          <div class="cd-ctrl"><div class="cd-ctrl-h"><span>Bit Depth</span><output id="cd-v-bit_depth">8-bit</output></div><input type="range" min="1" max="8" step="1" value="8" data-k="bit_depth"></div>
        </div>
      </div>

      <div class="cd-pred">
        <div class="cd-pred-h">
          <span class="cd-label" style="margin:0;">CNN Classification</span>
          <span class="cd-delta" id="cd-delta" hidden></span>
        </div>
        <div class="cd-pred-main">
          <span class="cd-pred-lbl" id="cd-pred-lbl">Ready</span>
          <span class="cd-pred-conf" id="cd-pred-conf">—</span>
        </div>
        <div class="cd-prob"><span>Cat</span><div class="cd-track"><div class="cd-fill cd-fill-cat" id="cd-bar-cat" style="width:0%"></div></div><span id="cd-num-cat" style="text-align:right;color:var(--text-muted)">—</span></div>
        <div class="cd-prob"><span>Dog</span><div class="cd-track"><div class="cd-fill cd-fill-dog" id="cd-bar-dog" style="width:0%"></div></div><span id="cd-num-dog" style="text-align:right;color:var(--text-muted)">—</span></div>
        <p class="cd-note">{pred_note}</p>
      </div>
    </div>
  </div>

  <script>
  (() => {{
    const SAMPLES = {samples_json};
    const DEF = {{
      crop_x:0, crop_y:0, crop_w:100, crop_h:100, rotate:0, flip_h:false, flip_v:false,
      translate_x:0, translate_y:0, shear_x:0, perspective:0, scale:1, interpolation:"linear",
      border_type:"none", border_size:0, border_color:"#1c1c1e",
      brightness:0, contrast:0, highlights:0, gamma:1,
      saturation:0, hue_shift:0, color_space:"rgb", red_gain:1, green_gain:1, blue_gain:1,
      sharpness:0, noise_type:"none", noise_amount:0, denoise_median:0, sampling_factor:1, bit_depth:8
    }};
    const PRESETS = {{
      low_light: {{ brightness:-58, contrast:-15, gamma:0.65, noise_type:"gaussian", noise_amount:42 }},
      salt_pepper: {{ noise_type:"salt_pepper", noise_amount:48, contrast:12 }},
      retro_2bit: {{ bit_depth:2, saturation:-25, contrast:18 }},
      aliased: {{ sampling_factor:6, sharpness:15 }},
      tilted_crop: {{ rotate:-18, perspective:0.24, shear_x:0.14, crop_x:8, crop_y:8, crop_w:84, crop_h:84 }},
      noir: {{ color_space:"gray", contrast:48, sharpness:65, highlights:20 }}
    }};

    const root = document.getElementById("cd-studio-root");
    const $ = (id) => root.querySelector("#" + id);
    const st = {{ params:{{...DEF}}, sample_id:null, pendingUpload:null, origPred:null, compare:false, timer:null, seq:0, latest:"" }};

    const fmt = (k, v) => {{
      if (k==="rotate"||k==="hue_shift") return v+"°";
      if (["crop_x","crop_y","crop_w","crop_h","translate_x","translate_y"].includes(k)) return v+"%";
      if (k==="scale"||k==="sampling_factor") return v+"×";
      if (k==="border_size") return v+" px";
      if (k==="bit_depth") return v+"-bit";
      if (k==="denoise_median") return Number(v)<3 ? "Off" : v+"px";
      if (["gamma","red_gain","green_gain","blue_gain","shear_x","perspective"].includes(k)) return Number(v).toFixed(2);
      return String(v);
    }};

    const syncUI = () => {{
      root.querySelectorAll("input[data-k]").forEach(el => {{
        const k = el.dataset.k;
        el.value = st.params[k];
        const o = $("cd-v-"+k); if (o) o.textContent = fmt(k, st.params[k]);
      }});
      root.querySelectorAll(".cd-seg[data-sk]").forEach(g => {{
        const k = g.dataset.sk;
        g.querySelectorAll("button").forEach(b => b.classList.toggle("active", b.dataset.v === String(st.params[k])));
      }});
      $("cd-flip-h").classList.toggle("active", !!st.params.flip_h);
      $("cd-flip-v").classList.toggle("active", !!st.params.flip_v);
      $("cd-border-type").value = st.params.border_type;
    }};

    async function run(includeOrig=false) {{
      if (!st.sample_id && !st.pendingUpload) return;
      const mySeq = ++st.seq;
      const payload = {{ sample_id: st.sample_id, params: st.params, include_original: includeOrig }};
      if (st.pendingUpload) {{ payload.upload_b64 = st.pendingUpload; st.pendingUpload = null; st.sample_id = "__upload__"; }}
      const res = await google.colab.kernel.invokeFunction("catdog.process", [JSON.stringify(payload)], {{}});
      if (mySeq !== st.seq) return;
      const d = res.data["application/json"];
      st.latest = d.edited_image;
      $("cd-img-edited").src = d.edited_image;
      if (includeOrig && d.original_image) {{
        $("cd-img-orig").src = d.original_image;
        st.origPred = d.original_prediction;
      }}
      $("cd-t-proc").textContent = d.meta.process_time_ms.toFixed(1) + " ms";
      $("cd-t-dim").textContent = d.meta.width + "×" + d.meta.height;
      $("cd-t-q").textContent = d.meta.quantization_levels + " lvl (" + st.params.bit_depth + "-bit)";
      $("cd-t-s").textContent = d.meta.sampling_factor + "×";

      const p = d.prediction;
      if (p && p.available) {{
        $("cd-t-inf").textContent = p.inference_ms.toFixed(1) + " ms";
        $("cd-pred-lbl").textContent = p.label;
        $("cd-pred-conf").textContent = p.confidence.toFixed(1) + "%";
        $("cd-bar-cat").style.width = p.cat_prob + "%";
        $("cd-bar-dog").style.width = p.dog_prob + "%";
        $("cd-num-cat").textContent = p.cat_prob.toFixed(1) + "%";
        $("cd-num-dog").textContent = p.dog_prob.toFixed(1) + "%";
        const delta = $("cd-delta");
        if (st.origPred && st.origPred.available) {{
          const diff = p.confidence - st.origPred.confidence;
          if (st.origPred.label !== p.label) {{
            delta.hidden = false; delta.className = "cd-delta"; delta.textContent = "Flipped from " + st.origPred.label + "!";
          }} else if (Math.abs(diff) >= 0.2) {{
            delta.hidden = false; delta.className = diff >= 0 ? "cd-delta up" : "cd-delta";
            delta.textContent = (diff>=0?"+":"") + diff.toFixed(1) + "%";
          }} else delta.hidden = true;
        }}
      }} else {{
        $("cd-pred-lbl").textContent = "Preview Mode"; $("cd-pred-conf").textContent = "No Model";
      }}
    }}

    const sched = () => {{ clearTimeout(st.timer); st.timer = setTimeout(() => run(false), 90); }};

    // Samples
    const sbox = $("cd-samples");
    SAMPLES.forEach((s, i) => {{
      const b = document.createElement("button");
      b.className = "cd-sample";
      b.innerHTML = `<img src="${{s.thumb}}"><span>${{s.title}}</span>`;
      b.onclick = () => {{
        st.sample_id = s.id; st.pendingUpload = null;
        sbox.querySelectorAll(".cd-sample").forEach(x => x.classList.remove("active"));
        b.classList.add("active");
        run(true);
      }};
      sbox.appendChild(b);
      if (i === 0) b.click();
    }});

    // Upload
    $("cd-file").onchange = (e) => {{
      const f = e.target.files[0]; if (!f) return;
      const r = new FileReader();
      r.onload = () => {{
        sbox.querySelectorAll(".cd-sample").forEach(x => x.classList.remove("active"));
        st.pendingUpload = r.result;
        run(true);
      }};
      r.readAsDataURL(f);
    }};

    // Tabs
    root.querySelectorAll(".cd-tab").forEach(t => t.onclick = () => {{
      root.querySelectorAll(".cd-tab").forEach(x => x.classList.remove("active"));
      root.querySelectorAll(".cd-pane").forEach(x => x.classList.remove("active"));
      t.classList.add("active"); $("cd-pane-" + t.dataset.tab).classList.add("active");
    }});

    // Sliders
    root.querySelectorAll("input[data-k]").forEach(el => el.oninput = () => {{
      const k = el.dataset.k; st.params[k] = Number(el.value);
      const o = $("cd-v-"+k); if (o) o.textContent = fmt(k, st.params[k]);
      sched();
    }});

    // Segmented controls
    root.querySelectorAll(".cd-seg[data-sk]").forEach(g => g.querySelectorAll("button").forEach(b => b.onclick = () => {{
      st.params[g.dataset.sk] = b.dataset.v;
      g.querySelectorAll("button").forEach(x => x.classList.toggle("active", x===b));
      sched();
    }}));

    // Flips, border, presets
    $("cd-flip-h").onclick = () => {{ st.params.flip_h = !st.params.flip_h; $("cd-flip-h").classList.toggle("active", st.params.flip_h); sched(); }};
    $("cd-flip-v").onclick = () => {{ st.params.flip_v = !st.params.flip_v; $("cd-flip-v").classList.toggle("active", st.params.flip_v); sched(); }};
    $("cd-border-type").onchange = (e) => {{
      st.params.border_type = e.target.value;
      if (e.target.value !== "none" && st.params.border_size === 0) {{ st.params.border_size = 18; syncUI(); }}
      sched();
    }};
    root.querySelectorAll(".cd-preset").forEach(b => b.onclick = () => {{
      st.params = {{ ...DEF, ...PRESETS[b.dataset.preset] }}; syncUI(); run(false);
    }});

    // Reset, Compare, Export, Fullscreen
    $("cd-btn-reset").onclick = () => {{ st.params = {{ ...DEF }}; syncUI(); run(false); }};
    $("cd-btn-download").onclick = () => {{
      if (!st.latest) return;
      const a = document.createElement("a"); a.href = st.latest; a.download = "cat_vs_dog_edited.jpg"; a.click();
    }};
    const updCmp = (v) => {{
      $("cd-compare-ov").style.clipPath = `inset(0 ${{100-v}}% 0 0)`;
      $("cd-divider").style.left = v + "%";
    }};
    $("cd-btn-compare").onclick = () => {{
      st.compare = !st.compare;
      $("cd-btn-compare").classList.toggle("active", st.compare);
      ["cd-compare-ov","cd-divider","cd-compare-range","cd-b-l","cd-b-r"].forEach(id => $(id).hidden = !st.compare);
      updCmp(Number($("cd-compare-range").value));
    }};
    $("cd-compare-range").oninput = (e) => updCmp(Number(e.target.value));
    const setExpanded = (on) => {{
      root.classList.toggle("cd-expanded", on);
      $("cd-btn-fs").textContent = on ? "✕ Exit Full Screen" : "⛶ Full Screen";
      try {{
        if (window.google && google.colab && google.colab.output && google.colab.output.setIframeHeight) {{
          google.colab.output.setIframeHeight(on ? Math.max(window.screen.availHeight || 900, 900) : 780, true);
        }}
      }} catch (e) {{}}
    }};
    $("cd-btn-fs").onclick = () => {{
      if (document.fullscreenElement) {{
        document.exitFullscreen();
        setExpanded(false);
        return;
      }}
      if (root.classList.contains("cd-expanded")) {{
        setExpanded(false);
        return;
      }}
      if (root.requestFullscreen) {{
        root.requestFullscreen().then(() => {{
          $("cd-btn-fs").textContent = "✕ Exit Full Screen";
        }}).catch(() => {{
          setExpanded(true);
        }});
      }} else {{
        setExpanded(true);
      }}
    }};
    document.addEventListener("fullscreenchange", () => {{
      if (!document.fullscreenElement && !root.classList.contains("cd-expanded")) {{
        $("cd-btn-fs").textContent = "⛶ Full Screen";
      }}
    }});
    document.addEventListener("keydown", (e) => {{
      if (e.key === "Escape" && root.classList.contains("cd-expanded")) setExpanded(false);
    }});

    syncUI();
  }})();
  </script>
</div>
"""


def launch_studio(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Render Cat vs. Dog Studio directly inside the current Google Colab cell."""
    from google.colab import output

    model = _load_model(model_path)
    output.register_callback("catdog.process", _cb_process)
    samples_json = json.dumps(_build_samples_payload())
    html = _build_html(samples_json, model_loaded=model is not None)
    display(HTML(html))
    try:
        output.eval_js('google.colab.output.setIframeHeight(780, true)', ignore_result=True)
    except Exception:
        pass