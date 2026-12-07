"""Крок 3: модель для Rust-застосунку — bat_resnext26ts з виходом шару глобального усереднення.

Із графа прибирається останній Gemm (класифікатор), а вихід GAP (2048) стає виходом моделі.
Перевірка: ембединги експортованої моделі збігаються з cache/nn_bat_resnext26ts.npz["gap"].

Запуск: uv run python src/fimida/experiments_v2/03_export_app_model.py
"""
import os

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from common import CACHE, MODELS_DIR, image_paths

SRC = os.path.join(MODELS_DIR, "bat_resnext26ts_Opset18.onnx")
DST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "fimida-app", "src-tauri",
                                   "models", "bat_resnext26ts_gap_Opset18.onnx"))

model = onnx.load(SRC)
graph = model.graph
final = [n for n in graph.node if n.op_type in ("Gemm", "MatMul")][-1]
feat = final.input[0]
graph.node.remove(final)
used = {i for n in graph.node for i in n.input}
for init in [i for i in graph.initializer if i.name not in used]:
    graph.initializer.remove(init)
del graph.output[:]
graph.output.append(onnx.helper.make_tensor_value_info(feat, onnx.TensorProto.FLOAT, [1, 2048]))
onnx.checker.check_model(model)
onnx.save(model, DST)
print(f"saved {DST} ({os.path.getsize(DST) / 2**20:.1f} MB), output {feat}")

sess = ort.InferenceSession(DST, providers=["CPUExecutionProvider"])
mean, std = np.array([0.485, 0.456, 0.406], "float32"), np.array([0.229, 0.224, 0.225], "float32")
ref = np.load(os.path.join(CACHE, "nn_bat_resnext26ts.npz"))["gap"]
paths = list(image_paths().values())
worst = 1.0
for k in range(0, len(paths), 40):
    img = Image.open(paths[k]).convert("RGB").resize((256, 256), Image.BILINEAR)
    x = ((np.asarray(img).astype("float32") / 255.0 - mean) / std).transpose(2, 0, 1)[None]
    v = sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(-1)
    c = float(v @ ref[k] / np.linalg.norm(v) / np.linalg.norm(ref[k]))
    worst = min(worst, c)
print(f"min cosine(exported, cached GAP) on {len(range(0, len(paths), 40))} images: {worst:.6f}")
