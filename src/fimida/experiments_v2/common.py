"""Спільні дані, розмітка й протокол оцінювання для experiments_v2.

Розмітка: однаковий префікс імені файлу до "_" означає дублікат.
Протокол: групове розбиття за префіксом 70/30, 5 сидів; пороги й ваги підбираються
лише на train-частині, метрики рахуються на test-частині.
"""
import math
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIRS = [os.path.join(ROOT, "data"), os.path.join(ROOT, "data", "data2")]
MODELS_DIR = os.path.join(ROOT, "models")
CACHE = os.path.join(HERE, "cache")
RESULTS = os.path.join(HERE, "results")
SEEDS = range(5)
TRAIN_SHARE = 0.7


def image_paths():
    paths = {}
    for d in DATA_DIRS:
        for f in os.listdir(d):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                paths[f] = os.path.join(d, f)
    return dict(sorted(paths.items()))


def group(name):
    return name.split("_")[0]


class Pairs:
    """Усі неупорядковані пари зображень, еталонні мітки та групові розбиття."""

    def __init__(self, names):
        self.names = list(names)
        self.n = len(self.names)
        self.iu = np.triu_indices(self.n, 1)
        gi = np.array([group(self.names[i]) for i in self.iu[0]])
        gj = np.array([group(self.names[j]) for j in self.iu[1]])
        self.y = gi == gj
        self.all = np.ones_like(self.y)
        groups = sorted({group(f) for f in self.names})
        self.splits = []
        for seed in SEEDS:
            random.seed(seed)
            train = list(set(random.sample(groups, int(TRAIN_SHARE * len(groups)))))
            a, b = np.isin(gi, train), np.isin(gj, train)
            self.splits.append((a & b, ~a & ~b))

    def keys(self):
        return [" - ".join(sorted((self.names[i], self.names[j]))) for i, j in zip(*self.iu)]

    def cosine(self, emb):
        v = emb.astype("float64")
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return (v @ v.T)[self.iu]

    def bit_similarity(self, bits):
        """bits: N×L масив 0/1 → частка однакових бітів (0..1) для кожної пари."""
        b = bits.astype("float64")
        eq = b @ b.T + (1 - b) @ (1 - b).T
        return (eq / bits.shape[1])[self.iu]

    def metrics(self, pred, mask=None):
        mask = self.all if mask is None else mask
        yy, pp = self.y[mask], pred[mask]
        tp = int((pp & yy).sum())
        fp = int((pp & ~yy).sum())
        fn = int((~pp & yy).sum())
        tn = int((~pp & ~yy).sum())
        return dict(F1=200 * tp / (2 * tp + fp + fn), P=100 * tp / max(tp + fp, 1),
                    R=100 * tp / max(tp + fn, 1), TP=tp, FP=fp, FN=fn, TN=tn)

    def best_threshold(self, score, mask=None):
        """Поріг, що максимізує F1 на mask (перебір усіх точок розрізу)."""
        mask = self.all if mask is None else mask
        s, yy = score[mask], self.y[mask]
        order = np.argsort(-s)
        s, yy = s[order], yy[order]
        tp = np.cumsum(yy)
        k = np.arange(1, len(s) + 1)
        f1 = 2 * tp / (tp + k + yy.sum())
        i = int(np.argmax(f1[:-1]))
        # Поріг = найменша прийнята оцінка s[i], округлена вниз до 0,001: пара з s[i] гарантовано
        # проходить, а s[i+1] — ні (для дискретних оцінок гешів округлення вгору відсікало б s[i]).
        t = math.floor(float(s[i]) * 1000) / 1000
        if s[i + 1] >= t:
            t = float((s[i] + s[i + 1]) / 2)
        return t, self.metrics(score >= t, mask)["F1"]

    def evaluate(self, fit):
        """fit(mask) -> (predicate: np.ndarray[bool], params). Повертає метрики на всіх парах
        (параметри підібрано на всіх парах) і F1 на test-частинах (параметри — з train)."""
        pred, params = fit(self.all)
        full = self.metrics(pred)
        test, fold_params, sums = [], [], dict(TP=0, FP=0, FN=0)
        for train, test_mask in self.splits:
            p, prm = fit(train)
            m = self.metrics(p, test_mask)
            test.append(m["F1"])
            fold_params.append(prm)
            for k in sums:
                sums[k] += m[k]
        return dict(**full, params=params, test_mean=float(np.mean(test)), test_std=float(np.std(test)),
                    test_folds=test, fold_params=fold_params, test_sum=sums)


def fit_threshold(pairs, score):
    def fit(mask):
        t, _ = pairs.best_threshold(score, mask)
        return score >= t, dict(threshold=round(t, 4))
    return fit
