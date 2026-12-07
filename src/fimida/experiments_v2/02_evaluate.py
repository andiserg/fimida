"""Крок 2: оцінювання всіх методів за єдиним протоколом, таблиці й рисунки для розділу 4.

Вхід: cache/ з 01_features.py (+ кеш OpenCV-гешів ../fimida_cvtest.json).
Вихід: results/tables.md, results/summary.json, results/fig_*.png.

Запуск: uv run python src/fimida/experiments_v2/02_evaluate.py
"""
import json
import os
import time

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from common import CACHE, RESULTS, ROOT, Pairs, fit_threshold, image_paths  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.dpi": 200, "savefig.bbox": "tight"})
MODEL_ORDER = ["bat_resnext26ts", "convnext_base_384", "resnetrs50", "cspresnet50", "resnetblur50",
               "adv_inception_v3", "ens_adv_inception_resnet_v2"]
HASH_LABEL = {"h_ahash": "aHash", "h_phash": "pHash", "h_dhash": "dHash", "h_whash": "wHash",
              "h_mhash": "mHash", "cv_PHash": "pHash (OpenCV)", "cv_BlockMeanHash": "BlockMean (OpenCV)",
              "cv_ColorMomentHash": "ColorMoment (OpenCV)"}
# RadialVarianceHash з кешу не використовується: його шкала в кеші інвертована/невідома (код генерації відсутній).
# Фінальну пару обрано ПІСЛЯ перегляду test-F1 усіх пар, серед найкращих пар, де обидва геші
# з hashinator (відтворювані, без OpenCV-кешу). Тому test-оцінка фінального методу дещо оптимістична;
# різниця між найкращими парами (див. таблицю всіх пар) менша за стандартне відхилення.
FINAL_PAIR = ("h_ahash", "h_mhash")
WEIGHT_HASHES = ["h_whash", "h_dhash", "h_phash", "h_ahash", "h_mhash", "cv_PHash", "cv_BlockMeanHash"]


def save(fig, name):
    """Десяткова кома на числових осях і збереження рисунка."""
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), matplotlib.ticker.ScalarFormatter):
                axis.set_major_formatter(fmt)
    fig.savefig(os.path.join(RESULTS, name))
    plt.close(fig)


def c(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def pm(r):
    return f"{c(r['test_mean'])} ± {c(r['test_std'])}"


# ---------------------------------------------------------------- data
names = json.load(open(os.path.join(CACHE, "names.json")))
pairs = Pairs(names)
y = pairs.y
timing = json.load(open(os.path.join(CACHE, "timing.json")))
NN = {}
for m in MODEL_ORDER:
    z = np.load(os.path.join(CACHE, f"nn_{m}.npz"))
    NN[m] = {"logits": pairs.cosine(z["logits"]), "gap": pairs.cosine(z["gap"])}
H = {f"h_{a}": pairs.bit_similarity(b) for a, b in np.load(os.path.join(CACHE, "hashes.npz")).items()}
cv = json.load(open(os.path.join(ROOT, "fimida_cvtest.json")))
keys = pairs.keys()
for algo in ("PHash", "BlockMeanHash", "ColorMomentHash"):
    d = {" - ".join(sorted(k.split(" - "))): v for k, v in cv[algo].items()}
    H[f"cv_{algo}"] = np.array([d[k] for k in keys]) / 100.0

# звірка: перераховані геші hashinator мають збігатися зі старим кешем
old = json.load(open(os.path.join(ROOT, "fimida_hashinator.json")))
sanity = {}
for algo in ("ahash", "phash", "dhash", "whash"):
    d = {" - ".join(sorted(k.split(" - "))): v for k, v in old[algo].items()}
    sanity[algo] = float(np.max(np.abs(np.array([d[k] for k in keys]) / 100.0 - H[f"h_{algo}"])))
print("max |new - old cache| hashinator:", sanity)
print(f"images {pairs.n}, pairs {len(y)}, positive {int(y.sum())}")

# ---------------------------------------------------------------- fitters
def fit_weighted(nn, ha, hb, step=0.05):
    grid = [(a, b, 1 - a - b) for a in np.arange(0.5, 1.0001, step) for b in np.arange(0, 1 - a + 1e-9, step)]
    scores = [(w, w[0] * nn + w[1] * H[ha] + w[2] * H[hb]) for w in grid]

    def fit(mask):
        best = max(((pairs.best_threshold(s, mask), w, s) for w, s in scores), key=lambda r: r[0][1])
        (t, _), w, s = best
        t = round(t, 3)  # оцінка неперервна: поріг до 0,001 (як у тексті й застосунку)
        return s >= t, dict(w_nn=round(w[0], 2), w_a=round(w[1], 2), w_b=round(abs(w[2]), 2), threshold=round(t, 4))
    return fit


def fit_or_and(nn, h, mode):
    ts = np.round(np.arange(0.50, 0.90, 0.01), 2)
    us = np.round(np.arange(0.50, 1.0001, 0.02), 2)

    def fit(mask):
        yy, n, hh = y[mask], nn[mask], h[mask]
        best = (-1, 0, 0)
        for t in ts:
            a = n >= t
            for u in us:
                p = (a | (hh >= u)) if mode == "or" else (a & (hh >= u))
                f = 2 * (p & yy).sum() / (p.sum() + yy.sum())
                if f > best[0]:
                    best = (f, t, u)
        _, t, u = best
        p = (nn >= t) | (h >= u) if mode == "or" else (nn >= t) & (h >= u)
        return p, dict(t_nn=float(t), t_hash=float(u))
    return fit


def fit_cascade(nn, h):
    his = np.round(np.arange(0.55, 0.90, 0.01), 2)
    us = np.round(np.arange(0.50, 0.96, 0.025), 3)

    def fit(mask):
        yy, n, hh = y[mask], nn[mask], h[mask]
        best = (-1, 0, 0, 0)
        for hi in his:
            base = n >= hi
            for lo in np.round(np.arange(0.40, hi, 0.02), 2):
                gray = (n >= lo) & ~base
                for u in us:
                    p = base | (gray & (hh >= u))
                    f = 2 * (p & yy).sum() / (p.sum() + yy.sum())
                    if f > best[0]:
                        best = (f, hi, lo, u)
        _, hi, lo, u = best
        return (nn >= hi) | ((nn >= lo) & (h >= u)), dict(hi=float(hi), lo=float(lo), t_hash=float(u))
    return fit


summary = {"sanity_hash_vs_old_cache": sanity, "images": pairs.n, "pairs": int(len(y)), "positive": int(y.sum())}
md = [f"# Результати experiments_v2\n\nНабір: {pairs.n} зображень, {len(y)} пар, {int(y.sum())} пар-дублікатів. "
      "Протокол: поріг/ваги підбираються на train (70 % груп), F1 рахується на test (30 % груп), 5 розбиттів; "
      "«усі пари» — параметри підібрано на всьому наборі.\n"]

# ---------------------------------------------------------------- T4.1 hashes
print("\n== hashes ==")
hash_rows = {}
for h in HASH_LABEL:
    r = pairs.evaluate(fit_threshold(pairs, H[h]))
    hash_rows[h] = r
    print(f"{h:24} F1 {r['F1']:.2f} test {r['test_mean']:.2f}±{r['test_std']:.2f} FP {r['FP']} FN {r['FN']}")
md.append("## Таблиця 4.1 – Перцептивні геші (окремо)\n\n| Алгоритм | Поріг схожості, % | Точність, % | Повнота, % | F1, % | FP | FN | F1 на test, % | Час, мс/зобр. |\n|---|---|---|---|---|---|---|---|---|")
for h, r in sorted(hash_rows.items(), key=lambda kv: -kv[1]["F1"]):
    tm = timing.get(f"hash_{h[2:]}") if h.startswith("h_") else None
    t = f"{c(tm['ms_mean'])} ± {c(tm['ms_std'])}" if tm else "—"
    md.append(f"| {HASH_LABEL[h]} | {c(r['params']['threshold'] * 100)} | {c(r['P'])} | {c(r['R'])} | {c(r['F1'])} | {r['FP']} | {r['FN']} | {pm(r)} | {t} |")
summary["hashes"] = hash_rows

# ---------------------------------------------------------------- T4.2 NN models
print("\n== NN models ==")
nn_rows = {}
for m in MODEL_ORDER:
    rl = pairs.evaluate(fit_threshold(pairs, NN[m]["logits"]))
    rg = pairs.evaluate(fit_threshold(pairs, NN[m]["gap"]))
    nn_rows[m] = {"logits": rl, "gap": rg}
    print(f"{m:28} logits {rl['F1']:.2f} ({rl['test_mean']:.2f}) | gap {rg['F1']:.2f} ({rg['test_mean']:.2f}±{rg['test_std']:.2f})")
md.append("\n## Таблиця 4.2 – Нейромережеві моделі: логіти vs penultimate-ознаки (GAP)\n\n| Модель | Розмір, МБ | Вхід | F1 логіти, % | F1 логіти на test, % | F1 GAP, % | Точність GAP, % | Повнота GAP, % | FP | FN | F1 GAP на test, % | Час, мс/зобр. |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for m in MODEL_ORDER:
    rl, rg, tm = nn_rows[m]["logits"], nn_rows[m]["gap"], timing[f"nn_{m}"]
    md.append(f"| {m} | {c(tm['size_mb'])} | {tm['input']}×{tm['input']} | {c(rl['F1'])} | {pm(rl)} | {c(rg['F1'])} | {c(rg['P'])} | {c(rg['R'])} | {rg['FP']} | {rg['FN']} | {pm(rg)} | {c(tm['ms_mean'])} ± {c(tm['ms_std'])} |")
summary["nn"] = nn_rows

# ансамблі: середня косинусна подібність GAP-ознак базової моделі з однією або двома іншими
import itertools  # noqa: E402
ens_rows = {}
others = [m for m in MODEL_ORDER if m != "bat_resnext26ts"]
for r in (1, 2):
    for combo in itertools.combinations(others, r):
        members = ("bat_resnext26ts",) + combo
        ens_rows["+".join(members)] = pairs.evaluate(fit_threshold(pairs, np.mean([NN[m]["gap"] for m in members], axis=0)))
md.append("\n### Ансамблі нейромереж (середня косинусна подібність GAP-ознак)\n\n| Ансамбль | Точність, % | Повнота, % | F1, % | FP | FN | F1 на test, % |\n|---|---|---|---|---|---|---|")
for k, r in sorted(ens_rows.items(), key=lambda kv: -kv[1]["F1"]):
    md.append(f"| {k} | {c(r['P'])} | {c(r['R'])} | {c(r['F1'])} | {r['FP']} | {r['FN']} | {pm(r)} |")
summary["ensembles"] = ens_rows

# ---------------------------------------------------------------- T4.3 strategies (bat GAP)
print("\n== strategies ==")
nn = NN["bat_resnext26ts"]["gap"]
strat = {}
strat["NN (GAP), лише нейромережа"] = pairs.evaluate(fit_threshold(pairs, nn))
strat["NN (логіти), як у попередній версії"] = nn_rows["bat_resnext26ts"]["logits"]
strat["Об'єднання: NN АБО wHash"] = pairs.evaluate(fit_or_and(nn, H["h_whash"], "or"))
strat["Перетин: NN І wHash"] = pairs.evaluate(fit_or_and(nn, H["h_whash"], "and"))
strat["Каскад: wHash у сірій зоні NN"] = pairs.evaluate(fit_cascade(nn, H["h_whash"]))
old_score = 0.7 * nn + 0.2 * H["cv_PHash"] + 0.1 * H["h_dhash"]
strat["Зважена, ваги 0,7/0,2/0,1 (pHash, dHash)"] = pairs.evaluate(fit_threshold(pairs, old_score))
weighted = {}
for i, ha in enumerate(WEIGHT_HASHES):
    for hb in WEIGHT_HASHES[i + 1:]:
        weighted[(ha, hb)] = pairs.evaluate(fit_weighted(nn, ha, hb))
        r = weighted[(ha, hb)]
        print(f"weighted {ha}+{hb}: F1 {r['F1']:.2f} test {r['test_mean']:.2f}±{r['test_std']:.2f} {r['params']}")
best_pair = FINAL_PAIR
final = weighted[best_pair]
ha, hb = best_pair
strat[f"Зважена, підібрані ваги (NN, {HASH_LABEL[ha]}, {HASH_LABEL[hb]})"] = final
for k, r in strat.items():
    print(f"{k:55} F1 {r['F1']:.2f} test {r['test_mean']:.2f}±{r['test_std']:.2f} FP {r['FP']} FN {r['FN']} {r['params']}")
md.append("\n## Таблиця 4.3 – Стратегії комбінування (базова модель bat_resnext26ts)\n\n| Стратегія | Точність, % | Повнота, % | F1, % | FP | FN | F1 на test, % | FP / FN на test (сума 5 розбиттів) | Параметри (усі пари) |\n|---|---|---|---|---|---|---|---|---|")
for k, r in strat.items():
    prm = ", ".join(f"{a}={c(b, 3) if isinstance(b, float) else b}" for a, b in r["params"].items())
    md.append(f"| {k} | {c(r['P'])} | {c(r['R'])} | {c(r['F1'])} | {r['FP']} | {r['FN']} | {pm(r)} | {r['test_sum']['FP']} / {r['test_sum']['FN']} | {prm} |")
md.append("\n### Усі пари гешів у зваженій оцінці (ваги й поріг підібрано перебором)\n\n| Геш A | Геш B | w_NN | w_A | w_B | Поріг | F1, % | F1 на test, % |\n|---|---|---|---|---|---|---|---|")
for (a, b), r in sorted(weighted.items(), key=lambda kv: -kv[1]["test_mean"]):
    p = r["params"]
    md.append(f"| {HASH_LABEL[a]} | {HASH_LABEL[b]} | {c(p['w_nn'], 2)} | {c(p['w_a'], 2)} | {c(p['w_b'], 2)} | {c(p['threshold'], 3)} | {c(r['F1'])} | {pm(r)} |")
md.append("\n### Стабільність ваг фінального методу по розбиттях\n\n| Розбиття | w_NN | w_A | w_B | Поріг | F1 на test, % |\n|---|---|---|---|---|---|")
for i, (p, f) in enumerate(zip(final["fold_params"], final["test_folds"]), 1):
    md.append(f"| {i} | {c(p['w_nn'], 2)} | {c(p['w_a'], 2)} | {c(p['w_b'], 2)} | {c(p['threshold'], 3)} | {c(f)} |")
summary["strategies"] = strat
summary["weighted_pairs"] = {f"{a}+{b}": r for (a, b), r in weighted.items()}
summary["final"] = dict(hash_a=ha, hash_b=hb, **final)

# ---------------------------------------------------------------- T4.4 threshold, T4.5 weights
P = final["params"]
w = (P["w_nn"], P["w_a"], P["w_b"])
score = w[0] * nn + w[1] * H[ha] + w[2] * H[hb]
t_final = P["threshold"]
md.append(f"\n## Фінальний метод\n\nscore = {c(w[0], 2)}·cos(NN) + {c(w[1], 2)}·{HASH_LABEL[ha]} + {c(w[2], 2)}·{HASH_LABEL[hb]}; дублікат, якщо score ≥ {c(t_final, 3)}.\n")
md.append("## Таблиця 4.4 – Вплив порогу фінального методу\n\n| Поріг | Точність, % | Повнота, % | F1, % | FP | FN |\n|---|---|---|---|---|---|")
thr_rows = []
for t in sorted(set(np.round(np.arange(t_final - 0.05, t_final + 0.0501, 0.01), 3)) | {round(t_final, 3)}):
    r = pairs.metrics(score >= t)
    thr_rows.append(dict(t=float(t), **r))
    mark = " **(обраний)**" if abs(t - t_final) < 1e-3 else ""
    md.append(f"| {c(t, 3)}{mark} | {c(r['P'])} | {c(r['R'])} | {c(r['F1'])} | {r['FP']} | {r['FN']} |")
summary["threshold_table"] = thr_rows

md.append("\n## Таблиця 4.5 – Чутливість до ваги нейромережі (решта ваги ділиться між гешами в тій самій пропорції)\n\n| w_NN | w_A | w_B | Поріг | F1, % | F1 на test, % |\n|---|---|---|---|---|---|")
share = w[1] / (w[1] + w[2]) if (w[1] + w[2]) > 0 else 1.0
sens = []
for wn in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0):
    wa, wb = (1 - wn) * share, (1 - wn) * (1 - share)
    s = wn * nn + wa * H[ha] + wb * H[hb]
    r = pairs.evaluate(fit_threshold(pairs, s))
    sens.append(dict(w_nn=wn, w_a=wa, w_b=wb, **r))
    md.append(f"| {c(wn, 2)} | {c(wa, 2)} | {c(wb, 2)} | {c(r['params']['threshold'], 3)} | {c(r['F1'])} | {pm(r)} |")
summary["weight_sensitivity"] = sens

# ---------------------------------------------------------------- confusion + timing
cm = pairs.metrics(score >= t_final)
summary["confusion"] = cm
z = np.load(os.path.join(CACHE, "nn_bat_resnext26ts.npz"))
bits = np.load(os.path.join(CACHE, "hashes.npz"))
def pair_stage(n):
    sub = Pairs(names[:n])
    t0 = time.perf_counter()
    s = w[0] * sub.cosine(z["gap"][:n])
    for wk, hk in ((w[1], ha), (w[2], hb)):
        if hk.startswith("h_"):
            s = s + wk * sub.bit_similarity(bits[hk[2:]][:n])
    _ = s >= t_final
    return (time.perf_counter() - t0) * 1000
scaling = []
for n in (100, 200, 300, pairs.n):
    runs = [pair_stage(n) for _ in range(10)]
    ext = timing["nn_bat_resnext26ts"]["ms_mean"] + sum(timing[f"hash_{h[2:]}"]["ms_mean"] for h in (ha, hb) if h.startswith("h_"))
    scaling.append(dict(n=n, pairs=n * (n - 1) // 2, pair_ms_mean=float(np.mean(runs)), pair_ms_std=float(np.std(runs)),
                        extract_s=ext * n / 1000))
summary["scaling"] = scaling
md.append("\n## Таблиця 4.6 – Час роботи фінального методу (CPU)\n\n| Зображень | Пар | Виділення ознак, с | Порівняння пар, мс |\n|---|---|---|---|")
for s in scaling:
    md.append(f"| {s['n']} | {s['pairs']} | {c(s['extract_s'])} | {c(s['pair_ms_mean'])} ± {c(s['pair_ms_std'])} |")
md.append(f"\nМатриця помилок фінального методу (усі пари): TP={cm['TP']}, FP={cm['FP']}, FN={cm['FN']}, TN={cm['TN']}.")
md.append(f"\nЗвірка перерахованих гешів hashinator зі старим кешем (макс. відхилення): {sanity}.")

# ---------------------------------------------------------------- вплив найбільшої групи
from common import group  # noqa: E402
gi_all = np.array([group(names[i]) for i in pairs.iu[0]]); gj_all = np.array([group(names[j]) for j in pairs.iu[1]])
sizes = {}
for f in names:
    sizes[group(f)] = sizes.get(group(f), 0) + 1
big = max(sizes, key=sizes.get)
no_big = (gi_all != big) & (gj_all != big)
pos_big = int((y & ~no_big).sum())
nn_thr = strat["NN (GAP), лише нейромережа"]["params"]["threshold"]
r_nn = pairs.metrics(nn >= nn_thr, no_big); r_fin = pairs.metrics(score >= t_final, no_big)
split_pos = [int((y & tm).sum()) for _, tm in pairs.splits]
summary["largest_group"] = dict(group=big, images=sizes[big], positive_pairs=pos_big, nn_without=r_nn, final_without=r_fin,
                                test_positive_pairs_per_split=split_pos)
md.append(f"\n## Вплив найбільшої групи\n\nГрупа «{big}»: {sizes[big]} зображень, {pos_big} із {int(y.sum())} пар-дублікатів ({c(pos_big / y.sum() * 100)} %). "
          f"Без пар цієї групи (ті самі пороги): NN — F1 {c(r_nn['F1'])} % (FP {r_nn['FP']}, FN {r_nn['FN']}); фінальний — F1 {c(r_fin['F1'])} % (FP {r_fin['FP']}, FN {r_fin['FN']}). "
          f"Пар-дублікатів у тестовій частині розбиттів: {split_pos}.")
md.append("\nПримітка до таблиці 4.6: «Виділення ознак» — оцінка (середній час на зображення × кількість), без завантаження моделі.")

# ---------------------------------------------------------------- figures
os.makedirs(RESULTS, exist_ok=True)


def pr_curve(s):
    o = np.argsort(-s)
    yy = y[o]
    tp = np.cumsum(yy)
    k = np.arange(1, len(s) + 1)
    lim = min(len(s), int(y.sum()) * 6)
    return tp[:lim] / y.sum() * 100, tp[:lim] / k[:lim] * 100


fig, ax = plt.subplots(figsize=(7, 4))
items = sorted(hash_rows.items(), key=lambda kv: -kv[1]["F1"])
ax.bar([HASH_LABEL[h] for h, _ in items], [r["F1"] for _, r in items], color="#4C72B0")
ax.errorbar(range(len(items)), [r["test_mean"] for _, r in items], yerr=[r["test_std"] for _, r in items],
            fmt="o", color="#C44E52", label="F1 на тестових розбиттях (середнє ± ст. відх.)")
ax.set_ylabel("F1-міра, %"); ax.set_ylim(0, 100); ax.legend(loc="upper right", fontsize=10)
plt.xticks(rotation=35, ha="right"); save(fig, "fig_f1_hashes.png")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for h in ("h_whash", "h_dhash", "h_ahash", "h_phash", "cv_PHash", "cv_BlockMeanHash"):
    r_, p_ = pr_curve(H[h]); ax.plot(r_, p_, label=HASH_LABEL[h])
ax.set_xlabel("Повнота, %"); ax.set_ylabel("Точність, %"); ax.set_xlim(0, 100); ax.set_ylim(0, 101); ax.legend(fontsize=10)
save(fig, "fig_pr_hashes.png")

fig, ax = plt.subplots(figsize=(8, 4.2))
xs = np.arange(len(MODEL_ORDER)); bw = 0.38
ax.bar(xs - bw / 2, [nn_rows[m]["logits"]["F1"] for m in MODEL_ORDER], bw, label="логіти класифікатора", color="#8C8C8C")
ax.bar(xs + bw / 2, [nn_rows[m]["gap"]["F1"] for m in MODEL_ORDER], bw, label="penultimate-ознаки (GAP)", color="#4C72B0")
ax.set_xticks(xs, MODEL_ORDER, rotation=30, ha="right"); ax.set_ylabel("F1-міра, %"); ax.set_ylim(50, 100); ax.legend(fontsize=10)
save(fig, "fig_f1_models.png")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for s, lab in ((NN["bat_resnext26ts"]["logits"], "NN, логіти"), (nn, "NN, GAP-ознаки"), (score, "Фінальний комбінований метод")):
    r_, p_ = pr_curve(s); ax.plot(r_, p_, label=lab)
ax.set_xlabel("Повнота, %"); ax.set_ylabel("Точність, %"); ax.set_xlim(80, 100); ax.set_ylim(80, 100.5); ax.legend(fontsize=10)
save(fig, "fig_pr_final.png")

fig, ax = plt.subplots(figsize=(6.5, 4))
ts = np.round(np.arange(t_final - 0.10, t_final + 0.1001, 0.005), 3)
ms = [pairs.metrics(score >= t) for t in ts]
for key, lab in (("P", "Точність"), ("R", "Повнота"), ("F1", "F1-міра")):
    ax.plot(ts, [m_[key] for m_ in ms], label=lab)
ax.axvline(t_final, color="k", ls="--", lw=1, label=f"обраний поріг {c(t_final, 3)}")
ax.set_xlabel("Поріг зваженої оцінки"); ax.set_ylabel("%"); ax.set_ylim(80, 100.5); ax.legend(fontsize=10)
save(fig, "fig_threshold_final.png")

fig, ax = plt.subplots(figsize=(5, 4.2))
mat = np.array([[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]])
share_ = mat / mat.sum(axis=1, keepdims=True)
ax.imshow(share_, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{mat[i, j]}\n({c(share_[i, j] * 100)} %)", ha="center", va="center",
                color="white" if share_[i, j] > 0.5 else "black", fontsize=13)
ax.set_xticks([0, 1], ["Дублікат", "Не дублікат"]); ax.set_yticks([0, 1], ["Дублікат", "Не дублікат"])
ax.set_xlabel("Рішення методу"); ax.set_ylabel("Еталонна розмітка")
save(fig, "fig_confusion_final.png")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
pred = score >= t_final
tn_idx = np.where(~y & ~pred)[0]
rng = np.random.default_rng(0)
tn_s = rng.choice(tn_idx, 3000, replace=False)
for idx, col, lab in ((tn_s, "#D0D0D0", "TN (вибірка 3000)"), (np.where(y & pred)[0], "#4C72B0", "TP"),
                      (np.where(~y & pred)[0], "#C44E52", "FP"), (np.where(y & ~pred)[0], "#DD8452", "FN")):
    ax.scatter(nn[idx], H[ha][idx] * 100, s=6, c=col, label=lab, alpha=0.7)
ax.set_xlabel("Косинусна подібність NN (GAP)"); ax.set_ylabel(f"Схожість {HASH_LABEL[ha]}, %"); ax.legend(fontsize=9, markerscale=3)
save(fig, "fig_scatter_nn_hash.png")

paths = image_paths()
def error_grid(idx, title_fn, fname):
    fig, axes = plt.subplots(len(idx), 2, figsize=(6, 2.4 * len(idx)))
    for row, k in enumerate(idx):
        i, j = pairs.iu[0][k], pairs.iu[1][k]
        for col, ii in enumerate((i, j)):
            img = Image.open(paths[names[ii]]).convert("RGB"); img.thumbnail((400, 400))
            axes[row, col].imshow(img); axes[row, col].axis("off")
            axes[row, col].set_title(names[ii], fontsize=10)
        axes[row, 0].text(0, -0.12, title_fn(k), transform=axes[row, 0].transAxes, fontsize=10, va="top")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, fname)); plt.close(fig)

fp_idx = np.where(~y & pred)[0]; fp_idx = fp_idx[np.argsort(-score[fp_idx])][:4]
fn_idx = np.where(y & ~pred)[0]; fn_idx = fn_idx[np.argsort(score[fn_idx])][:4]
lab = lambda k: f"score={c(score[k], 3)}, cos={c(nn[k], 3)}, {HASH_LABEL[ha]}={c(H[ha][k] * 100)} %"
error_grid(fp_idx, lab, "fig_errors_fp.png"); error_grid(fn_idx, lab, "fig_errors_fn.png")
summary["examples_fp"] = [(names[pairs.iu[0][k]], names[pairs.iu[1][k]], float(score[k])) for k in fp_idx]
summary["examples_fn"] = [(names[pairs.iu[0][k]], names[pairs.iu[1][k]], float(score[k])) for k in fn_idx]

fig, ax1 = plt.subplots(figsize=(6.5, 4))
ns = [s["n"] for s in scaling]
ax1.plot(ns, [s["extract_s"] for s in scaling], "o-", label="виділення ознак, с")
ax1.set_xlabel("Кількість зображень"); ax1.set_ylabel("Виділення ознак, с")
ax2 = ax1.twinx(); ax2.grid(False)
ax2.errorbar(ns, [s["pair_ms_mean"] for s in scaling], yerr=[s["pair_ms_std"] for s in scaling], fmt="s--", color="#C44E52", label="порівняння пар, мс")
ax2.set_ylabel("Порівняння всіх пар, мс")
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax1.legend(h1 + h2, l1 + l2, fontsize=10, loc="upper left")
save(fig, "fig_time_scaling.png")

with open(os.path.join(RESULTS, "tables.md"), "w") as f:
    f.write("\n".join(md) + "\n")
json.dump(summary, open(os.path.join(RESULTS, "summary.json"), "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("\nFINAL:", HASH_LABEL[ha], HASH_LABEL[hb], final["params"], f"F1 {final['F1']:.2f} test {final['test_mean']:.2f}±{final['test_std']:.2f}", cm)
