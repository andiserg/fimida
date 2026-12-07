"""
Grid search for the best combination of duplicate detection methods.
All comparisons vectorized with numpy. A-B == B-A, so each pair computed once.
"""
import json
import os
import time
import numpy as np
from itertools import combinations_with_replacement
from PIL import Image
import onnxruntime as ort

DATA_DIR = "data"
MODELS_DIR = "models"


def normalize_key(k):
    parts = k.split(" - ")
    return " - ".join(sorted(parts))


def normalize_dict(d):
    return {normalize_key(k): v for k, v in d.items()}


def compute_nn_similarities(model_name="bat_resnext26ts_Opset18.onnx"):
    model_path = os.path.join(MODELS_DIR, model_name)
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape
    input_size = input_shape[2] if isinstance(input_shape[2], int) else 256

    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std = np.array([0.229, 0.224, 0.225], dtype="float32")

    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))])
    print(f"Computing NN embeddings for {len(files)} images...")

    embeddings = {}
    t0 = time.time()
    for i, f in enumerate(files):
        img = Image.open(os.path.join(DATA_DIR, f)).convert("RGB")
        img = img.resize((input_size, input_size), Image.BILINEAR)
        x = np.asarray(img).astype("float32") / 255.0
        x = (x - mean) / std
        x = x.transpose(2, 0, 1)[None, ...]
        logits = sess.run(None, {input_name: x})[0]
        vec = logits.flatten()
        vec = vec / np.linalg.norm(vec)
        embeddings[f] = vec
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(files)}")

    print(f"Embeddings in {time.time()-t0:.1f}s")

    nn_scores = {}
    for f1, f2 in combinations_with_replacement(files, 2):
        key = normalize_key(f"{f1} - {f2}")
        nn_scores[key] = float(np.dot(embeddings[f1], embeddings[f2]))
    return nn_scores


def build_arrays(nn_scores, hash_sources):
    """Convert all data to aligned numpy arrays for vectorized evaluation.
    Each pair appears once (A-B only, not B-A)."""
    # Use normalized NN keys as canonical pair list
    pairs = sorted(nn_scores.keys())
    n = len(pairs)

    # Ground truth: is this pair a duplicate?
    labels = np.zeros(n, dtype=bool)
    for i, p in enumerate(pairs):
        parts = p.split(" - ")
        labels[i] = parts[0].split("_")[0] == parts[1].split("_")[0]

    # NN scores array
    nn_arr = np.array([nn_scores[p] for p in pairs], dtype=np.float64)

    # Hash arrays (score 0-100, convert to 0-1)
    hash_arrays = {}
    for name, data in hash_sources.items():
        arr = np.array([data.get(p, 0) / 100.0 for p in pairs], dtype=np.float64)
        hash_arrays[name] = arr

    print(f"Built arrays: {n} pairs, {labels.sum()} duplicates, {(~labels).sum()} non-duplicates")
    return pairs, labels, nn_arr, hash_arrays


def eval_f1(predicted, labels):
    """Vectorized F1 from boolean arrays."""
    tp = int((predicted & labels).sum())
    fp = int((predicted & ~labels).sum())
    fn = int((~predicted & labels).sum())
    if tp == 0:
        return 0.0, 0.0, 0.0, 0, 0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec)
    return f1, rec, prec, fp, tp


def search_nn_only(nn_arr, labels):
    print("\n" + "="*70)
    print("NN-ONLY BASELINES")
    print("="*70)
    best_f1 = 0
    for t in np.arange(0.60, 0.85, 0.005):
        predicted = nn_arr >= t
        f1, rec, prec, fp, tp = eval_f1(predicted, labels)
        if f1 > 0.90:
            marker = " <-- BEST" if f1 > best_f1 else ""
            print(f"  thr={t:.3f}  recall={rec:.3f}  prec={prec:.3f}  F1={f1:.4f}  FP={fp}{marker}")
            best_f1 = max(best_f1, f1)
    return best_f1


def search_two_signal(nn_arr, labels, hash_arrays):
    print("\n" + "="*70)
    print("TWO-SIGNAL: NN + one hash (weighted sum)")
    print("="*70)

    results = []
    for hash_name, h_arr in hash_arrays.items():
        best_f1 = 0
        best = None
        for w_nn in np.arange(0.50, 0.96, 0.02):
            w_h = 1.0 - w_nn
            combined = w_nn * nn_arr + w_h * h_arr
            for thr in np.arange(0.55, 0.85, 0.005):
                f1, rec, prec, fp, tp = eval_f1(combined >= thr, labels)
                if f1 > best_f1:
                    best_f1 = f1
                    best = {"hash": hash_name, "w_nn": w_nn, "w_h": w_h,
                            "thr": thr, "f1": f1, "rec": rec, "prec": prec, "fp": fp, "tp": tp}
        if best and best["f1"] > 0.93:
            results.append(best)
            print(f"  {hash_name:25s}  w=[{best['w_nn']:.2f},{best['w_h']:.2f}]  thr={best['thr']:.3f}  "
                  f"rec={best['rec']:.3f}  prec={best['prec']:.3f}  F1={best['f1']:.4f}  FP={best['fp']}")
    return sorted(results, key=lambda x: -x["f1"])


def search_three_signal(nn_arr, labels, hash_arrays, top_hash_names):
    print("\n" + "="*70)
    print("THREE-SIGNAL: NN + two hashes (weighted sum)")
    print("="*70)

    names = list(top_hash_names)
    results = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            h1_name, h2_name = names[i], names[j]
            h1_arr, h2_arr = hash_arrays[h1_name], hash_arrays[h2_name]

            best_f1 = 0
            best = None
            for w_nn in np.arange(0.50, 0.90, 0.05):
                for w_h1 in np.arange(0.05, 1.0 - w_nn, 0.05):
                    w_h2 = round(1.0 - w_nn - w_h1, 2)
                    if w_h2 < 0.03:
                        continue
                    combined = w_nn * nn_arr + w_h1 * h1_arr + w_h2 * h2_arr
                    for thr in np.arange(0.55, 0.85, 0.01):
                        f1, rec, prec, fp, tp = eval_f1(combined >= thr, labels)
                        if f1 > best_f1:
                            best_f1 = f1
                            best = {"h1": h1_name, "h2": h2_name,
                                    "w_nn": w_nn, "w_h1": w_h1, "w_h2": w_h2,
                                    "thr": thr, "f1": f1, "rec": rec, "prec": prec, "fp": fp, "tp": tp}

            if best and best["f1"] > 0.94:
                results.append(best)
                print(f"  {h1_name:15s}+{h2_name:15s}  w=[{best['w_nn']:.2f},{best['w_h1']:.2f},{best['w_h2']:.2f}]  "
                      f"thr={best['thr']:.2f}  rec={best['rec']:.3f}  prec={best['prec']:.3f}  F1={best['f1']:.4f}  FP={best['fp']}")

    return sorted(results, key=lambda x: -x["f1"])


def search_prefilter(nn_arr, labels, hash_arrays):
    print("\n" + "="*70)
    print("TWO-STAGE: hash pre-filter + NN decision")
    print("="*70)

    results = []
    for hash_name, h_arr in hash_arrays.items():
        best_f1 = 0
        best = None
        for h_floor in (20, 30, 40, 50, 60):
            h_mask = h_arr >= (h_floor / 100.0)
            for nn_thr in np.arange(0.60, 0.80, 0.005):
                predicted = h_mask & (nn_arr >= nn_thr)
                f1, rec, prec, fp, tp = eval_f1(predicted, labels)
                if f1 > best_f1:
                    best_f1 = f1
                    best = {"hash": hash_name, "h_floor": h_floor, "nn_thr": nn_thr,
                            "f1": f1, "rec": rec, "prec": prec, "fp": fp, "tp": tp}
        if best and best["f1"] > 0.93:
            results.append(best)
            print(f"  {hash_name:25s}  floor={best['h_floor']}  nn>={best['nn_thr']:.3f}  "
                  f"rec={best['rec']:.3f}  prec={best['prec']:.3f}  F1={best['f1']:.4f}  FP={best['fp']}")
    return sorted(results, key=lambda x: -x["f1"])


def search_or_ensemble(nn_arr, labels, hash_arrays):
    print("\n" + "="*70)
    print("OR-ENSEMBLE: NN >= thr1 OR hash >= thr2")
    print("="*70)

    results = []
    for hash_name, h_arr in hash_arrays.items():
        best_f1 = 0
        best = None
        for nn_thr in np.arange(0.68, 0.82, 0.01):
            nn_mask = nn_arr >= nn_thr
            for h_thr in np.arange(0.60, 0.96, 0.05):
                predicted = nn_mask | (h_arr >= h_thr)
                f1, rec, prec, fp, tp = eval_f1(predicted, labels)
                if f1 > best_f1:
                    best_f1 = f1
                    best = {"hash": hash_name, "nn_thr": nn_thr, "h_thr": h_thr,
                            "f1": f1, "rec": rec, "prec": prec, "fp": fp, "tp": tp}
        if best and best["f1"] > 0.93:
            results.append(best)
            print(f"  {hash_name:25s}  nn>={best['nn_thr']:.2f}  h>={best['h_thr']:.2f}  "
                  f"rec={best['rec']:.3f}  prec={best['prec']:.3f}  F1={best['f1']:.4f}  FP={best['fp']}")
    return sorted(results, key=lambda x: -x["f1"])


def main():
    # Load hashes
    hash_sources = {}

    for fname, prefix, nested in [
        ("fimida_hashinator.json", "h_", False),
        ("fimida_cvtest.json", "cv_", False),
        ("fimida_hashinator32.json", "h32_", False),
    ]:
        if os.path.exists(fname):
            raw = json.load(open(fname))
            for name, data in raw.items():
                hash_sources[f"{prefix}{name}"] = normalize_dict(data)

    if os.path.exists("results.json"):
        raw = json.load(open("results.json"))
        for name, data in raw.items():
            hash_sources[f"r_{name}"] = normalize_dict(data["compares"])

    print(f"Loaded {len(hash_sources)} hash methods: {list(hash_sources.keys())}")

    # NN scores
    nn_cache = "nn_bat_resnext26ts_scores.json"
    if os.path.exists(nn_cache):
        print(f"Loading cached NN scores...")
        nn_scores = normalize_dict(json.load(open(nn_cache)))
    else:
        nn_scores = compute_nn_similarities()
        json.dump(nn_scores, open(nn_cache, "w"))

    print(f"NN pairs: {len(nn_scores)}")

    # Filter hash sources to those with good overlap with NN pairs
    nn_keys = set(nn_scores.keys())
    usable = {}
    for name, data in hash_sources.items():
        overlap = len(nn_keys & set(data.keys()))
        if overlap > len(nn_keys) * 0.95:
            usable[name] = data
        else:
            print(f"  Skipping {name}: only {overlap}/{len(nn_keys)} overlap")
    print(f"Usable hash methods: {list(usable.keys())}")

    # Build numpy arrays
    pairs, labels, nn_arr, hash_arrays = build_arrays(nn_scores, usable)

    # Searches
    t0 = time.time()

    nn_best = search_nn_only(nn_arr, labels)
    two_results = search_two_signal(nn_arr, labels, hash_arrays)

    top_hashes = set(r["hash"] for r in two_results[:8])
    if top_hashes:
        print(f"\nTop hashes for 3-signal: {top_hashes}")
        three_results = search_three_signal(nn_arr, labels, hash_arrays, top_hashes)
    else:
        three_results = []

    prefilter_results = search_prefilter(nn_arr, labels, hash_arrays)
    or_results = search_or_ensemble(nn_arr, labels, hash_arrays)

    print(f"\nTotal search time: {time.time()-t0:.1f}s")

    # Summary
    print("\n" + "="*70)
    print("TOP 15 OVERALL RESULTS")
    print("="*70)

    all_res = []
    for r in two_results:
        all_res.append(("2-sig", f"NN+{r['hash']} w=[{r['w_nn']:.2f},{r['w_h']:.2f}] thr={r['thr']:.3f}", r))
    for r in three_results:
        all_res.append(("3-sig", f"NN+{r['h1']}+{r['h2']} w=[{r['w_nn']:.2f},{r['w_h1']:.2f},{r['w_h2']:.2f}] thr={r['thr']:.2f}", r))
    for r in prefilter_results:
        all_res.append(("filter", f"{r['hash']}>={r['h_floor']} AND NN>={r['nn_thr']:.3f}", r))
    for r in or_results:
        all_res.append(("OR", f"NN>={r['nn_thr']:.2f} OR {r['hash']}>={r['h_thr']:.2f}", r))

    all_res.sort(key=lambda x: -x[2]["f1"])
    for i, (kind, desc, r) in enumerate(all_res[:15]):
        print(f"  #{i+1:2d} [{kind:6s}] F1={r['f1']:.4f}  rec={r['rec']:.3f}  prec={r['prec']:.3f}  FP={r['fp']:4d}  | {desc}")

    # Compare best combo vs NN-only
    if all_res:
        best = all_res[0][2]
        delta = best["f1"] - nn_best
        print(f"\nBest combo F1={best['f1']:.4f} vs NN-only best F1={nn_best:.4f} → delta={delta:+.4f}")


if __name__ == "__main__":
    main()
