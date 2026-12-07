import numpy as np
from PIL import Image
import onnxruntime as ort

# ── 0. Аргументи ────────────────────────────────────────────────────────────────
img1_path = "data/1_1.jpg"
img2_path = "data/1_7.jpg"
model_path = "cspresnet50_Opset18.onnx"

# ── 1. Завантаження моделі ──────────────────────────────────────────────────────
sess  = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
input_name  = sess.get_inputs()[0].name

# ── 2. Препроцесинг ─────────────────────────────────────────────────────────────
def preprocess(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((256, 256), Image.BILINEAR)   # ← без crop

    x = np.asarray(img).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std  = np.array([0.229, 0.224, 0.225], dtype="float32")
    x = (x - mean) / std
    x = x.transpose(2, 0, 1)[None, ...]            # BCHW (1,3,256,256)
    return x


# ── 3. Прогін і витяг ознак ────────────────────────────────────────────────────
def get_feat(x):
    logits = sess.run(None, {input_name: x})[0]  # shape (1,1000)
    vec = logits.flatten()
    vec = vec / np.linalg.norm(vec)              # L2-нормування
    return vec

v1 = get_feat(preprocess(img1_path))
v2 = get_feat(preprocess(img2_path))

# ── 4. Косинусна схожість ──────────────────────────────────────────────────────
similarity = float(np.dot(v1, v2))
print(f"Cosine similarity: {similarity:.4f}")
