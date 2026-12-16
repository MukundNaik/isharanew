"""
ISHARA Python FastAPI ML Inference & Evaluation Service.
Never emits synthetic predictions; returns MODEL_NOT_LOADED when weights are absent.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

FEATURE_DIM = 176
ISL_MODEL_PATH = os.environ.get("ISL_MODEL_PATH", "./models/ishara_isl_model")

app = FastAPI(title="ISHARA ML Inference Service", version="1.0.0")

_MODEL_STATE: Dict[str, Any] = {
    "status": "MODEL_NOT_LOADED",
    "model": None,
    "manifest": None,
    "error": "No trained ISL model loaded.",
}


def try_load_model() -> None:
    model_path = Path(ISL_MODEL_PATH)
    if not model_path.exists():
        _MODEL_STATE.update(
            {
                "status": "MODEL_NOT_LOADED",
                "model": None,
                "manifest": None,
                "error": f"Model path does not exist: {model_path}",
            }
        )
        return

    manifest_path = model_path / "model_manifest.json" if model_path.is_dir() else Path(f"{model_path}.manifest.json")
    if not manifest_path.exists():
        _MODEL_STATE.update(
            {
                "status": "MODEL_INCOMPATIBLE",
                "model": None,
                "manifest": None,
                "error": "Missing model_manifest.json",
            }
        )
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("inputDim") != FEATURE_DIM:
        _MODEL_STATE.update(
            {
                "status": "MODEL_INCOMPATIBLE",
                "model": None,
                "manifest": manifest,
                "error": f"Expected inputDim={FEATURE_DIM}, found {manifest.get('inputDim')}",
            }
        )
        return

    try:
        import tensorflow as tf  # noqa: WPS433

        weights_rel = manifest.get("weightsFile", "model.keras")
        weights_file = model_path / weights_rel if model_path.is_dir() else model_path
        loaded = tf.keras.models.load_model(str(weights_file))
        _MODEL_STATE.update({"status": "MODEL_READY", "model": loaded, "manifest": manifest, "error": None})
    except Exception as exc:
        _MODEL_STATE.update({"status": "MODEL_ERROR", "model": None, "manifest": manifest, "error": str(exc)})


class SequenceRequest(BaseModel):
    frames: List[List[float]] = Field(..., min_length=1)
    confidence_threshold: float = Field(0.65, ge=0.1, le=0.99)


@app.on_event("startup")
def on_startup() -> None:
    try_load_model()


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "ishara-ml",
        "model_status": _MODEL_STATE["status"],
        "feature_dim": FEATURE_DIM,
    }


@app.get("/model/status")
def model_status() -> Dict[str, Any]:
    return {
        "status": _MODEL_STATE["status"],
        "manifest": _MODEL_STATE["manifest"],
        "error": _MODEL_STATE["error"],
    }


@app.post("/infer/sequence")
def infer_sequence(req: SequenceRequest) -> Dict[str, Any]:
    if _MODEL_STATE["status"] != "MODEL_READY" or _MODEL_STATE["model"] is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": _MODEL_STATE["status"],
                "message": "Trained ISL model is not loaded. Inference disabled to prevent fabricated predictions.",
            },
        )

    arr = np.asarray(req.frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
        raise HTTPException(status_code=400, detail=f"Expected shape (T, {FEATURE_DIM}), got {arr.shape}")

    logits_or_probs = _MODEL_STATE["model"].predict(arr[np.newaxis, ...], verbose=0)[0]
    labels = _MODEL_STATE["manifest"].get("labels", [])
    model_mode = _MODEL_STATE["manifest"].get("modelMode", "ctc")

    if model_mode == "sequence_classifier" or logits_or_probs.ndim == 1:
        probs = logits_or_probs
        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])
        if best_idx < len(labels) and best_conf >= req.confidence_threshold:
            predictions = [{"label": labels[best_idx], "confidence": round(best_conf, 4)}]
        else:
            predictions = [{"label": "UNKNOWN_SIGN", "confidence": round(best_conf, 4)}]
        return {
            "status": "RECOGNIZED" if predictions[0]["label"] != "UNKNOWN_SIGN" else "UNKNOWN_SIGN",
            "model_version": _MODEL_STATE["manifest"].get("version"),
            "predictions": predictions,
        }

    probs = np.exp(logits_or_probs - np.max(logits_or_probs, axis=-1, keepdims=True))
    probs /= np.sum(probs, axis=-1, keepdims=True)
    pred_indices = np.argmax(probs, axis=-1)
    max_probs = np.max(probs, axis=-1)

    blank_idx = len(labels)

    # Greedy CTC collapse with unknown-sign threshold filtering
    collapsed: List[Dict[str, Any]] = []
    prev_idx: Optional[int] = None
    for idx, conf in zip(pred_indices.tolist(), max_probs.tolist()):
        if idx != prev_idx and idx != blank_idx and idx < len(labels):
            label = labels[idx] if conf >= req.confidence_threshold else "UNKNOWN_SIGN"
            collapsed.append({"label": label, "confidence": round(float(conf), 4)})
        prev_idx = idx

    return {
        "status": "RECOGNIZED",
        "model_version": _MODEL_STATE["manifest"].get("version"),
        "predictions": collapsed,
    }
