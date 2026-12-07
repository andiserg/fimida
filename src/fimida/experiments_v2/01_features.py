"""Крок 1: ознаки для всіх зображень + заміри часу.

- 7 ONNX-моделей: логіти (вихід класифікатора) і penultimate-ознаки (вхід останнього
  шару Gemm/MatMul, тобто вихід global average pooling).
- 5 перцептивних гешів hashinator (ahash, phash, dhash, whash, mhash).
Результат: cache/nn_<model>.npz, cache/hashes.npz, cache/timing.json.

Запуск: uv run python src/fimida/experiments_v2/01_features.py
"""
import json
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
from hashinator import hashes
from PIL import Image

from common import CACHE, MODELS_DIR, image_paths

MODELS = {
    "bat_resnext26ts": "bat_resnext26ts_Opset18.onnx",
    "convnext_base_384": "convnext_base_384_in22ft1k_Opset18.onnx",
    "resnetrs50": "resnetrs50_Opset17.onnx",
    "cspresnet50": "cspresnet50_Opset18.onnx",
    "resnetblur50": "resnetblur50_Opset18.onnx",
    "adv_inception_v3": "adv_inception_v3_Opset18.onnx",
    "ens_adv_inception_resnet_v2": "ens_adv_inception_resnet_v2_Opset18.onnx",
}
# Inception-моделі timm нормалізуються як (x - 0.5) / 0.5, решта — статистики ImageNet.
INCEPTION_NORM = {"adv_inception_v3", "ens_adv_inception_resnet_v2"}
IMAGENET = (np.array([0.485, 0.456, 0.406], "float32"), np.array([0.229, 0.224, 0.225], "float32"))
HALF = (np.array([0.5] * 3, "float32"), np.array([0.5] * 3, "float32"))
HASHES = {"ahash": hashes.ahash, "phash": hashes.phash, "dhash": hashes.dhash,
          "whash": hashes.whash, "mhash": hashes.mhash}
WARMUP = 3


def session_with_penultimate(path):
    model = onnx.load(path)
    final = [n for n in model.graph.node if n.op_type in ("Gemm", "MatMul")][-1]
    feat = final.input[0]
    model.graph.output.append(onnx.helper.make_tensor_value_info(feat, onnx.TensorProto.FLOAT, None))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return sess, feat


def nn_features(name, file, paths, timing):
    out = os.path.join(CACHE, f"nn_{name}.npz")
    if os.path.exists(out):
        return
    sess, feat = session_with_penultimate(os.path.join(MODELS_DIR, file))
    inp = sess.get_inputs()[0]
    size = inp.shape[2] if isinstance(inp.shape[2], int) else 224
    mean, std = HALF if name in INCEPTION_NORM else IMAGENET
    outs = [o.name for o in sess.get_outputs()]
    logits, gap, times = [], [], []
    for k, path in enumerate(list(paths.values())):
        t0 = time.perf_counter()
        img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
        x = ((np.asarray(img).astype("float32") / 255.0 - mean) / std).transpose(2, 0, 1)[None]
        res = sess.run(None, {inp.name: x})
        dt = time.perf_counter() - t0
        if k >= WARMUP:
            times.append(dt * 1000)
        logits.append(res[0].reshape(-1))
        gap.append(res[outs.index(feat)].reshape(-1))
    np.savez(out, logits=np.array(logits), gap=np.array(gap))
    timing[f"nn_{name}"] = dict(ms_mean=float(np.mean(times)), ms_std=float(np.std(times)),
                                input=int(size), gap_dim=int(len(gap[0])), feat_node=feat,
                                size_mb=round(os.path.getsize(os.path.join(MODELS_DIR, file)) / 2**20, 1))
    print(f"{name}: {timing[f'nn_{name}']}", flush=True)


def hash_features(paths, timing):
    out = os.path.join(CACHE, "hashes.npz")
    if os.path.exists(out):
        return
    bits = {}
    for algo, fn in HASHES.items():
        rows, times = [], []
        for k, path in enumerate(paths.values()):
            t0 = time.perf_counter()
            h = fn(Image.open(path))
            dt = time.perf_counter() - t0
            if k >= WARMUP:
                times.append(dt * 1000)
            rows.append([c == "1" for c in h])
        width = min(map(len, rows))  # compare_hashes порівнює по довжині коротшого рядка
        bits[algo] = np.array([r[:width] for r in rows], dtype=np.uint8)
        timing[f"hash_{algo}"] = dict(ms_mean=float(np.mean(times)), ms_std=float(np.std(times)), bits=width)
        print(f"{algo}: {timing[f'hash_{algo}']}", flush=True)
    np.savez(out, **bits)


def main():
    os.makedirs(CACHE, exist_ok=True)
    paths = image_paths()
    timing_file = os.path.join(CACHE, "timing.json")
    timing = json.load(open(timing_file)) if os.path.exists(timing_file) else {}
    print(f"images: {len(paths)}")
    with open(os.path.join(CACHE, "names.json"), "w") as f:
        json.dump(list(paths), f)
    for name, file in MODELS.items():
        nn_features(name, file, paths, timing)
        json.dump(timing, open(timing_file, "w"), indent=1)
    hash_features(paths, timing)
    json.dump(timing, open(timing_file, "w"), indent=1)


if __name__ == "__main__":
    main()
