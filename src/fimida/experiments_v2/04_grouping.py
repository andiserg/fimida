"""Крок 4: оцінювання групування дублікатів (розділ 4).

Порівнює два способи об'єднати пари-дублікати фінального методу в групи:
  * транзитивний Union-Find на парах зі score ≥ T (попередня версія застосунку);
  * поточна версія застосунку: зв'язні компоненти при нижньому порозі 0,6 (Union-Find),
    усередині кожної компоненти — ієрархічна кластеризація методом середнього зв'язку
    (average linkage), розрізана на порозі T.
Групи порівнюються з еталонними групами (префікс імені файлу) попарно: пара зображень вважається
знайденою, якщо обидва зображення потрапили в одну групу.

Вихід: results/grouping.md, results/grouping.json.
Запуск: ../../../.venv/bin/python 04_grouping.py
"""
import json
import os

import numpy as np

from common import CACHE, RESULTS, Pairs, group

SCAN_FLOOR = 0.6  # нижній поріг, з яким застосунок викликає find_duplicates
THRESHOLDS = [0.60, 0.625, 0.65, 0.66, 0.665, 0.67, 0.675, 0.68, 0.69, 0.70, 0.71, 0.72, 0.75, 0.80, 0.85, 0.90]  # повзунок застосунку: 0,60–0,90

names = json.load(open(os.path.join(CACHE, "names.json")))
pairs = Pairs(names)
n = pairs.n
final = json.load(open(os.path.join(RESULTS, "summary.json")))["final"]
P = final["params"]
T_FINAL = P["threshold"]

z = np.load(os.path.join(CACHE, "nn_bat_resnext26ts.npz"))
bits = np.load(os.path.join(CACHE, "hashes.npz"))
pair_score = (P["w_nn"] * pairs.cosine(z["gap"]) + P["w_a"] * pairs.bit_similarity(bits[final["hash_a"][2:]])
              + P["w_b"] * pairs.bit_similarity(bits[final["hash_b"][2:]]))
S = np.eye(n)
S[pairs.iu] = pair_score
S[(pairs.iu[1], pairs.iu[0])] = pair_score
truth = np.array([group(f) for f in names])


def union_find(edges):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def transitive(t):
    i, j = pairs.iu
    keep = pair_score >= t
    return union_find(zip(i[keep], j[keep]))


def average_linkage_merges(idx):
    """UPGMA усередині компоненти: список злиттів (a, b, середня схожість), за спаданням схожості."""
    clusters = {k: [k] for k in idx}
    sums = {(a, b): S[a, b] for a in idx for b in idx if a < b}
    merges = []
    while len(clusters) > 1:
        best, pair = -np.inf, None
        keys = sorted(clusters)
        for x_i, a in enumerate(keys):
            for b in keys[x_i + 1:]:
                avg = sums[(a, b)] / (len(clusters[a]) * len(clusters[b]))
                if avg > best:
                    best, pair = avg, (a, b)
        a, b = pair
        merges.append((a, b, best))
        for k in keys:
            if k not in (a, b):
                ka, kb = (min(a, k), max(a, k)), (min(b, k), max(b, k))
                sums[ka] = sums[ka] + sums[kb]
                del sums[kb]
        clusters[a] += clusters.pop(b)
        del sums[(min(a, b), max(a, b))]
    return sorted(merges, key=lambda m: -m[2])


comp = transitive(SCAN_FLOOR)
MERGES = []
for root in np.unique(comp):
    idx = list(np.where(comp == root)[0])
    if len(idx) > 1:
        MERGES += average_linkage_merges(idx)


def average_linkage(t):
    return union_find((a, b) for a, b, s in MERGES if s >= t)


def evaluate(labels):
    same_pred = (labels[pairs.iu[0]] == labels[pairs.iu[1]])
    m = pairs.metrics(same_pred)
    sizes = np.unique(labels, return_counts=True)[1]
    groups_pred = [set(np.where(labels == r)[0]) for r in np.unique(labels) if (labels == r).sum() > 1]
    groups_true = [set(np.where(truth == g)[0]) for g in np.unique(truth) if (truth == g).sum() > 1]
    exact = sum(any(gp == gt for gp in groups_pred) for gt in groups_true)
    # скільки предиктованих груп змішують зображення з різних еталонних груп
    mixed = sum(len({truth[k] for k in gp}) > 1 for gp in groups_pred)
    return dict(P=m["P"], R=m["R"], F1=m["F1"], FP=m["FP"], FN=m["FN"], groups=len(groups_pred),
                largest=int(sizes.max()), exact=exact, true_groups=len(groups_true), mixed=mixed)


pair_only = pairs.metrics(pair_score >= T_FINAL)
rows = []
for t in THRESHOLDS:
    rows.append(dict(t=t, transitive=evaluate(transitive(t)), average=evaluate(average_linkage(t))))

c = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
md = [f"# Групування дублікатів\n\nФінальна оцінка: score = {c(P['w_nn'], 2)}·cos + {c(P['w_a'], 2)}·aHash + {c(P['w_b'], 2)}·mHash, "
      f"нижній поріг компонент {c(SCAN_FLOOR, 2)}. Еталонних груп з ≥ 2 зображеннями: {rows[0]['average']['true_groups']}.\n",
      f"Попарна класифікація без групування (поріг {c(T_FINAL, 3)}): P {c(pair_only['P'])}, R {c(pair_only['R'])}, "
      f"F1 {c(pair_only['F1'])}, FP {pair_only['FP']}, FN {pair_only['FN']}.\n",
      "| Поріг | Спосіб | Точність, % | Повнота, % | F1, % | FP | FN | Груп | Найбільша група | Точно відновлено груп | Змішаних груп |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    for key, label in (("transitive", "Транзитивний Union-Find"), ("average", "Середній зв'язок")):
        e = r[key]
        mark = " **(штатний)**" if abs(r["t"] - T_FINAL) < 1e-9 else ""
        md.append(f"| {c(r['t'], 3)}{mark} | {label} | {c(e['P'])} | {c(e['R'])} | {c(e['F1'])} | {e['FP']} | {e['FN']} | "
                  f"{e['groups']} | {e['largest']} | {e['exact']} з {e['true_groups']} | {e['mixed']} |")
open(os.path.join(RESULTS, "grouping.md"), "w", encoding="utf8").write("\n".join(md) + "\n")
json.dump(dict(pair_only=pair_only, rows=rows, scan_floor=SCAN_FLOOR, threshold=T_FINAL),
          open(os.path.join(RESULTS, "grouping.json"), "w"), ensure_ascii=False, indent=1, default=int)
print("\n".join(md))
