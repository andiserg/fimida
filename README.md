# Fimida

Fimida is a cross-platform desktop app that finds **fuzzy duplicate images**: photos of the same scene that were cropped, resized, recompressed, filtered or shot again from a slightly different angle. Everything runs locally, and no files leave the computer.

The project is the practical part of a master's thesis on fuzzy image duplicate detection. Alongside the app, the repository holds the Python scripts used to run the experiments.

## How it works

Every image is described by three features:

- **Neural embedding**: the 2048-d global-average-pooling output of the `bat_resnext26ts` CNN (ImageNet-pretrained, classifier head removed), run with ONNX Runtime and L2-normalised;
- **aHash** and **mHash**: 64-bit perceptual hashes (8×8 grayscale, each bit compared with the mean / median brightness).

Two images are compared with a weighted score:

```
score = 0.75 · cos(embedding) + 0.10 · aHash_similarity + 0.15 · mHash_similarity
duplicate if score ≥ 0.675
```

A hash similarity is the share of equal bits. Pairs above the threshold are first joined into connected components (Union-Find). Each component is then split into groups with average-linkage clustering, so the sensitivity slider can regroup results without rescanning.

On the evaluation set (401 images, 80,200 pairs, 1,827 duplicate pairs) the method scores **precision 96.3 %, recall 96.9 %, F1 96.6 %**. On grouped 70/30 train/test splits it reaches a test F1 of 96.8 ± 2.9 % (5 seeds; weights and threshold fitted on the train part only).

## Repository layout

```
fimida-app/                 desktop app (Tauri 2)
  src/                      UI: vanilla JS + CSS
  src-tauri/src/            Rust core
    scanner.rs              recursive image search
    embedding.rs            ONNX inference, preprocessing
    hashes.rs               aHash / mHash
    similarity.rs           weighted score, Union-Find, average linkage
    fileops.rs              move to Trash, move to folder
    commands.rs             Tauri commands called from the UI
    dataset_eval.rs         end-to-end evaluation on the dataset (ignored test)
src/fimida/
  experiments_v2/           reproducible experiment pipeline
    01_features.py          embeddings of 7 ONNX models + 5 perceptual hashes
    02_evaluate.py          metrics, weight/threshold search, tables and figures
    03_export_app_model.py  exports the GAP-output model used by the app
    04_grouping.py          grouping quality (transitive vs average linkage)
    common.py               dataset pairs, ground truth, grouped splits
  *.py                      earlier exploratory scripts
```

The ONNX models, the image dataset, cached scores and the thesis documents are not in this repository.

## Building the app

Requirements: Rust (stable), Node.js 18+, and the [Tauri 2 prerequisites](https://tauri.app/start/prerequisites/) for your OS.

1. Put the model file at `fimida-app/src-tauri/models/bat_resnext26ts_gap_Opset18.onnx`. To create it, place `bat_resnext26ts_Opset18.onnx` in `src/fimida/models/` and run:
   ```bash
   uv run python src/fimida/experiments_v2/03_export_app_model.py
   ```
2. Install the frontend dependencies and run the app:
   ```bash
   cd fimida-app
   npm install
   npm run tauri dev       # development
   npm run tauri build     # installer / app bundle
   ```

Unit tests:

```bash
cd fimida-app/src-tauri
cargo test --lib
```

## Running the experiments

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cd src/fimida/experiments_v2
uv run python 01_features.py    # features -> cache/
uv run python 02_evaluate.py    # tables and figures -> results/
```

The scripts expect the images in `src/fimida/data/` and the ONNX models in `src/fimida/models/`. `02_evaluate.py` also reads two cached score files from earlier runs, `src/fimida/fimida_cvtest.json` (OpenCV hashes) and `src/fimida/fimida_hashinator.json` (sanity check), which are not in the repository either. The ground truth comes from file names: images that share the prefix before `_` (`cat_1.jpg`, `cat_2.jpg`) are duplicates.

## Tech stack

Rust · Tauri 2 · ONNX Runtime (`ort`) · `image` · `ndarray` · `trash` · JavaScript · Vite · Python · NumPy · `hashinator`
