"""
ISHARA Real Sequence Training & Signer-Independent Evaluation Pipeline.
Reads an exported `ishara_dataset_training_bundle.json` (176-dim chronological sequences),
trains a BiLSTM+GRU or Temporal Transformer sequence model over dynamic & static gestures,
evaluates strictly on the signer-independent test split, and writes `model.keras`,
`model_manifest.json`, and `evaluation_report.json` to ISL_MODEL_PATH.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras

from models import (
    FEATURE_DIM,
    build_bilstm_gru_sequence_classifier,
    build_temporal_transformer_sequence_classifier,
)


def pad_sequences_176(
    samples: List[Dict[str, Any]], label_to_idx: Dict[str, int], max_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    x_arr = np.zeros((len(samples), max_len, FEATURE_DIM), dtype=np.float32)
    y_arr = np.zeros((len(samples),), dtype=np.int32)
    for i, s in enumerate(samples):
        frames = [f["featureVector176"] for f in s["frames"][:max_len]]
        if frames:
            x_arr[i, : len(frames), :] = np.asarray(frames, dtype=np.float32)
        y_arr[i] = label_to_idx[s["label"]]
    return x_arr, y_arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ISHARA 176-dim temporal gesture recognition model")
    parser.add_argument("--bundle", required=True, help="Path to exported ishara_dataset_training_bundle.json")
    parser.add_argument("--output", default="./models/ishara_isl_model", help="Output directory matching ISL_MODEL_PATH")
    parser.add_argument("--arch", choices=["bilstm_gru", "transformer"], default="bilstm_gru")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=96)
    args = parser.parse_args()

    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    if bundle.get("leakageDetected"):
        raise RuntimeError("Refusing to train: signer leakage detected in exported bundle.")

    train_samples = bundle["splits"]["train"]
    val_samples = bundle["splits"]["val"]
    test_samples = bundle["splits"]["test"]

    if len(train_samples) < 10 or len(test_samples) < 3:
        raise RuntimeError(
            f"Insufficient real samples for signer-independent training (train={len(train_samples)}, test={len(test_samples)})."
        )

    labels = sorted({s["label"] for s in (train_samples + val_samples + test_samples)})
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}

    x_train, y_train = pad_sequences_176(train_samples, label_to_idx, args.max_len)
    x_val, y_val = pad_sequences_176(val_samples, label_to_idx, args.max_len) if val_samples else (x_train, y_train)
    x_test, y_test = pad_sequences_176(test_samples, label_to_idx, args.max_len)

    if args.arch == "transformer":
        model = build_temporal_transformer_sequence_classifier(num_classes=len(labels))
        arch_name = "Temporal_Transformer_Sequence"
    else:
        model = build_bilstm_gru_sequence_classifier(num_classes=len(labels))
        arch_name = "BiLSTM_GRU_Sequence"

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
    ]
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Strict signer-independent test evaluation
    t0 = time.perf_counter()
    test_probs = model.predict(x_test, verbose=0)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(x_test))
    y_pred = np.argmax(test_probs, axis=-1)

    num_c = len(labels)
    cm = np.zeros((num_c, num_c), dtype=int)
    for yt, yp in zip(y_test.tolist(), y_pred.tolist()):
        cm[yt, yp] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, lbl in enumerate(labels):
        total_lbl = int(np.sum(cm[idx, :]))
        correct_lbl = int(cm[idx, idx])
        acc = round(correct_lbl / total_lbl, 4) if total_lbl > 0 else None
        per_class[lbl] = {
            "testSamples": total_lbl,
            "correct": correct_lbl,
            "accuracy": acc,
            "recognized": bool(acc is not None and acc >= 0.6),
        }

    overall_acc = float(np.mean(y_pred == y_test))
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir / "model.keras"))

    version = f"ishara-{args.arch}-{time.strftime('%Y%m%d%H%M')}"
    manifest = {
        "version": version,
        "architecture": arch_name,
        "modelMode": "sequence_classifier",
        "inputDim": FEATURE_DIM,
        "modalities": ["static", "dynamic", "continuous"],
        "labels": labels,
        "weightsFile": "model.keras",
        "maxSeqLen": args.max_len,
    }
    report = {
        "version": version,
        "evaluatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evaluatedSignerSplit": "signer_independent_test",
        "overallAccuracy": round(overall_acc, 4),
        "inferenceLatencyMs": round(elapsed_ms, 2),
        "confusionLabels": labels,
        "confusionMatrix": cm.tolist(),
        "perClass": per_class,
    }

    (out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved trained ISHARA model to {out_dir} | Test Accuracy={overall_acc:.4f}")


if __name__ == "__main__":
    main()
