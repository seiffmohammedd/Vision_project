# CSE480 Machine Vision Project

**Ain Shams University · Faculty of Engineering · Mechatronics Engineering Department · Fall 2026**

Oxford-IIIT Pet: 37-breed classification with handcrafted, transformer and bag-of-visual-words features, mRMR feature selection and our own nearest-neighbour classifiers (Milestone 1), then fine-tuned classifiers and segmentation (Milestone 2).

Updated 10 December 2026. The README file was renamed from `README .md` (with a space) to `README.md`, so GitHub now shows it on the repository page.

---

## Contents

0. [Quick start: finish Milestone 1 in two commands](#0-quick-start-finish-milestone-1-in-two-commands)
1. [Milestone 1 status against the brief](#1-milestone-1-status-against-the-brief)
2. [Setup](#2-setup)
3. [Dataset and fixed splits](#3-dataset-and-fixed-splits)
4. [Repository layout and files](#4-repository-layout-and-files)
5. [Preprocessing (Table 1.1)](#5-preprocessing-table-11)
6. [Method 1: handcrafted descriptors](#6-method-1-handcrafted-descriptors)
7. [Method 2: frozen Swin-Tiny](#7-method-2-frozen-swin-tiny)
8. [Method 3: bag of visual words](#8-method-3-bag-of-visual-words)
9. [Feature matrices, ALL and the feature dictionary](#9-feature-matrices-all-and-the-feature-dictionary)
10. [Nearest-neighbour classifiers (Tables 1.2 and 1.3)](#10-nearest-neighbour-classifiers-tables-12-and-13)
11. [mRMR feature selection (Table 1.4)](#11-mrmr-feature-selection-table-14)
12. [Cost (Table 1.5)](#12-cost-table-15)
13. [Figures checklist](#13-figures-checklist)
14. [Tests](#14-tests)
15. [Demo notebook and report](#15-demo-notebook-and-report)
16. [Rules we follow](#16-rules-we-follow)
17. [Submission and tagging](#17-submission-and-tagging)
18. [Milestone 2 (next phase)](#18-milestone-2-next-phase)

---

## 0. Quick start: finish Milestone 1 in two commands

All Milestone 1 code is in place. The steps that are still missing need the images, so they must run on a machine that has the dataset (section 3). Run everything from the **repository root**. On Windows use `py -3.12` in place of `python`.

```bash
python -m pip install -r requirements.txt          # once (see section 2 for CPU-only PyTorch)

# 1) VAL stage: builds the missing caches, ALL, Tables 1.2/1.3 on VAL, Table 1.4 on VAL, Table 1.5, figures
python src/run_milestone1.py

# 2) Look at results/knn/ and results/mrmr/. When the team agrees nothing will change any more,
#    run the TEST stage ONCE:
python src/run_milestone1.py --final-test
```

What `run_milestone1.py` does, in order (each step prints the exact command, so any step can be run by hand):

| Step | Command it runs | Time (4-core CPU, rough) | Output |
|---|---|---|---|
| 1 | `python -m pytest tests -q` | 10 s | 75 tests |
| 2 | `python src/extract_handcrafted.py` (only if the cache is missing) | 2–4 min | `features/handcrafted/` TRAIN/VAL/TEST |
| 3 | `python src/extract_transformer.py --splits test` (only if missing) | 8–15 min | `features/transformer/transformer_test.npy` + labels/rows |
| 4 | `python src/run_bovw.py` (only if missing; already in the repo) | n/a | `features/bovw/` |
| 5 | `python src/build_all.py` | seconds | `features/all/`, `features/feature_dictionary.json` |
| 6 | `python src/run_knn_tables.py` | under 1 min | `results/knn/` (VAL), frozen choices in `knn_decisions.json` |
| 7 | `python src/run_mrmr.py --knn-k K --knn-metric M` (K, M = choice for ALL from step 6) | 1–3 min | `results/mrmr/` (VAL) |
| 8 | `python src/make_m1_figures.py` | seconds | `results/figures/fig_descriptors_by_breed.png`, `fig_hog_lbp_keypoints.png` |
| 9 | `python src/run_cost_table.py` | seconds | `results/table_1_5_cost.csv`, `results/fig_accuracy_vs_cost_m1.png` |
| TEST | `run_knn_tables.py --evaluate-test`, `run_mrmr.py ... --evaluate-test`, `run_cost_table.py` | about 1 min | TEST columns of Tables 1.2, 1.3 and 1.4 |

The first Swin-Tiny run downloads `swin_t-704ceda3.pth` (about 108 MB) from `download.pytorch.org` into the PyTorch cache. Do not commit it. `--force` re-extracts caches that already exist (normally not needed).

After both stages: commit `features/` and `results/`, re-run the demo notebook (section 15), fill in the report numbers, export the report to PDF and tag `m1-final` (section 17).

---

## 1. Milestone 1 status against the brief

Checked item by item against `Project Description_Fall 26.pdf` (Milestone 1, sections 1–8, and Submission).

| Brief requirement | Implementation | Status |
|---|---|---|
| Splits: trainval → TRAIN/VAL stratified by breed, official test = TEST, index files | `src/make_splits.py`, `splits/*.csv` (2,944 / 736 / 3,669) | ✅ Done |
| 1) Preprocessing from scratch: mean/Gaussian/median, equalisation, stretching, normalisation, 128/96/64 | `src/preprocess.py`, `src/run_table_1_1_all.py`, `src/run_preprocessing_combinations.py` | ✅ Done, Table 1.1 in `results/preprocessing_all/full/` |
| Example images + histograms before/after each step | `src/make_preprocessing_figures.py` → `results/fig_pre_filters.png`, `fig_pre_contrast.png`, `fig_pre_resize.png` | ✅ Done |
| 2) Colour stats + RGB/hue histograms; uniform LBP (global + grid); GLCM; HOG with block norm; pooled HOG; separate tested functions | `src/color.py`, `src/lbp.py`, `src/glcm.py`, `src/hog.py`, `src/handcrafted.py`; tests in `tests/` | ✅ Done |
| Final handcrafted cache (TRAIN/VAL/TEST) with the chosen preprocessing | `src/extract_handcrafted.py` | 🟡 Code done and tested; **run it locally** (needs images) |
| 3) Frozen ImageNet ViT, 224 × 224, ImageNet norm, no head, one vector per image, cached once, network and weights stated | `src/transformer.py`, `src/run_transformer_baseline.py` (TRAIN/VAL), `src/extract_transformer.py` (TEST) | 🟡 TRAIN/VAL cached; **TEST cache: run locally** |
| 4) BoVW: SIFT, TRAIN-only k-means on ≤ 200 descriptors/image, V ∈ {100, 200, 500} on VAL, L1 histogram | `src/bovw.py`, `src/run_bovw.py` | ✅ Done, V = 100, TRAIN/VAL/TEST cached |
| 5) .npy matrices + labels for TRAIN/VAL/TEST per method and ALL; JSON feature dictionary; time per image | `src/build_all.py`, per-method `feature_dictionary.json` and `extraction_cost.json` | 🟡 Code done; ALL is built by step 5 once the caches exist |
| 6) mRMR with a library on ALL, TRAIN only, k ∈ {20, 50, 100} on VAL, original values to the classifier | `src/mrmr_select.py`, `src/run_mrmr.py` | 🟡 Code done; checked on Swin-Tiny + BoVW; official run is step 7 |
| 7) NumPy 1-NN and K-NN, TRAIN standardisation, vectorised, tie → nearest, grid K × distance per set, TEST once | `src/knn.py`, `src/metrics.py`, `src/run_knn_tables.py` | 🟡 Code done; Swin-Tiny and BoVW done on VAL; all nine sets come from step 6 |
| Table 1.2 Feature sets | `results/knn/table_1_2_feature_sets.csv` | 🟡 Produced by the VAL + TEST stages |
| Table 1.3 K-NN grid | `results/knn/table_1_3_knn_grid_val.csv`, `table_1_3_chosen_test.csv` | 🟡 Produced by the VAL + TEST stages |
| Table 1.4 Feature selection | `results/mrmr/table_1_4_mrmr.csv` | 🟡 Produced by the VAL + TEST stages |
| Table 1.5 Cost | `src/run_cost_table.py` → `results/table_1_5_cost.csv` | 🟡 Produced by step 9 |
| Required figures | see section 13 | 🟡 Scripts done; regenerated by the run |
| Repository with src/, tests/, features/, results/, notebooks/, report/ | all present | ✅ |
| Demonstration notebook reproducing one table in a few minutes | `notebooks/m1_demo_table_1_3.ipynb` (Table 1.3 in under a second from the caches) | ✅ Done (re-run after the caches are complete) |
| Report PDF in report/ | `report/milestone1_report_draft.md` (methods, protocol, architecture, JSON schema filled in) | 🟡 Team: add numbers + interpretation, export PDF |
| Tag `m1-final` | n/a | ⬜ After review |

**Why some items are still 🟡:** the dataset is not in the repository (by design) and could not be downloaded in the cloud environment used for this update, so the image-dependent steps could not be executed there. All code for them was tested end to end on a synthetic image set with the same file layout. Running the two commands in section 0 completes them.

---

## 2. Setup

Python 3.12 (team machines, Windows) or 3.13 (tested on Linux).

```bash
python -m pip install -r requirements.txt
# CPU-only PyTorch (smaller download), if you have no NVIDIA GPU:
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -c "import torch, torchvision, cv2, mrmr; print(torch.__version__, torchvision.__version__, cv2.__version__)"
```

Versions used for the results in this repository: Swin-Tiny TRAIN/VAL run with PyTorch 2.15.0+cpu and torchvision 0.29.2+cpu on Windows 10 (Intel CPU). BoVW with OpenCV 4.14.0, scikit-learn 1.6.1 and NumPy 2.4.6. mRMR with `mrmr-selection` 0.2.8. Every result script also writes its own environment and hardware into its metadata JSON.

`scikit-image` is not needed. The descriptors are our own, and the brief does not allow `skimage.feature.hog` and similar functions as the submitted implementation.

---

## 3. Dataset and fixed splits

Dataset: [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), 7,349 RGB images, 37 breeds, with breed labels and trimaps. Download `images.tar.gz` and `annotations.tar.gz` and unpack them so the layout is:

```text
data/
└── oxford-iiit-pet/
    ├── images/          # <image_name>.jpg directly here
    └── annotations/     # trainval.txt, test.txt, trimaps/
```

`torchvision.datasets.OxfordIIITPet(root="data", download=True)` produces the same layout. A different location can be set with the environment variable `PET_DATA` (and `PET_SPLITS` for the split folder). `data/` is git-ignored: never commit the dataset.

| Split | Images | Used for |
|---|---:|---|
| TRAIN | 2,944 | fitting scalers, the BoVW vocabulary and mRMR; K-NN reference set |
| VAL | 736 | every choice: preprocessing, descriptor parameters, vocabulary size, K, distance, mRMR k |
| TEST | 3,669 | one final evaluation after all choices are frozen |
| Total | 7,349 | |

- `splits/train.csv`, `splits/val.csv`, `splits/test.csv` (columns `image_name, label, species, breed`). TRAIN/VAL is stratified by breed from the official `trainval` list (seed 42). TEST is the official `test` list. **Never re-run `make_splits.py` or change these files.**
- Load images only through `src/data.py` (`load_split`, `read_rgb`, `read_trimap`). Every cache keeps the split-file row order and stores `rows_<split>.csv` and `labels_<split>.npy`. `build_all.py` and `run_knn_tables.py` stop if the order or the labels differ.
- Two JPEGs in the dataset produce libjpeg warnings but OpenCV reads them. No row is ever dropped.

---

## 4. Repository layout and files

```text
src/          code and runnable scripts
splits/       train.csv, val.csv, test.csv (final; never change)
tests/        unit tests (pytest)
features/     cached matrices, labels, row manifests, feature dictionaries, extraction cost
results/      CSV tables and figures
notebooks/    demonstration notebook
report/       milestone reports
```

| File | Purpose |
|---|---|
| **Shared** | |
| `src/data.py` | split loading and image/trimap reading |
| `src/m1_config.py` | frozen Milestone 1 settings (seed, final preprocessing, K grid, the nine feature sets and their caches) |
| `src/preprocess.py` | filters, equalisation, stretching, normalisation, resizing (own code) |
| `src/knn.py`, `src/metrics.py` | TRAIN standardiser, vectorised distances, 1-NN, K-NN, grid search; accuracy, confusion matrix, macro-F1 |
| `src/run_milestone1.py` | runs the whole remaining pipeline (section 0) |
| **Preprocessing** | |
| `src/run_table_1_1.py` | original HOG-only comparison (historical) |
| `src/run_table_1_1_all.py` | Table 1.1 with all handcrafted features |
| `src/run_preprocessing_combinations.py` | extra resize × filter/contrast comparison (chooses 64 × 64 + median 3 × 3) |
| `src/make_preprocessing_figures.py` | before/after images and histograms |
| **Method 1** | |
| `src/color.py`, `src/lbp.py`, `src/glcm.py`, `src/hog.py` | the descriptor families, each with a `*_names` function |
| `src/handcrafted.py` | selected parameters; extracts the five descriptors or their concatenation |
| `src/extract_handcrafted.py` | **final cache** for TRAIN/VAL/TEST, per-column dictionary, time per image per descriptor |
| `src/run_handcrafted_baseline.py`, `src/tune_handcrafted.py` | descriptor comparison and parameter tuning (VAL) |
| `src/make_color_figures.py`, `src/make_lbp_figures.py`, `src/make_glcm_figures.py` | early descriptor figures (64 × 64 without median, 16 colour bins) |
| `src/make_m1_figures.py` | descriptor figures with the **final** settings + HOG/LBP/SIFT visualisations |
| **Method 2** | |
| `src/transformer.py` | frozen Swin-Tiny, preprocessing, feature names, `model_summary` (parameters, size) |
| `src/run_transformer_baseline.py` | TRAIN/VAL cache + 1-NN baseline (already run) |
| `src/extract_transformer.py` | caches any split (TEST by default) without scoring; cost and model metadata |
| `src/test_transformer_example.py` | single-image smoke test |
| **Method 3** | |
| `src/bovw.py`, `src/run_bovw.py` | SIFT, vocabulary on TRAIN, V chosen on VAL, TRAIN/VAL/TEST caches, keypoint figure |
| **Integration, classifiers, selection, cost** | |
| `src/build_all.py` | ALL = handcrafted → Swin-Tiny → BoVW with row/label checks and the merged dictionary |
| `src/run_knn_tables.py` | Tables 1.2 and 1.3 (VAL, then TEST once), confusion matrices, VAL-vs-K figure, K-NN cost |
| `src/mrmr_select.py`, `src/run_mrmr.py` | Table 1.4 and mRMR cost |
| `src/run_cost_table.py` | Table 1.5 and the accuracy-vs-cost figure |

---

## 5. Preprocessing (Table 1.1)

Own implementations in `src/preprocess.py`. Only resizing, `cv2.filter2D` (convolution), `np.bincount` (histogram counting) and colour conversion come from libraries. Contrast and normalisation work on the HSV V channel so colours are kept. The order is resize → filter → contrast → normalise.

**Protocol:** change one step at a time. The descriptor (all handcrafted features) and the classifier (Euclidean 1-NN, TRAIN-only standardisation) stay fixed, and the choice is made by VAL accuracy, not by appearance.

| Operation | Resolution | VAL accuracy | Macro-F1 | Features | ms/image |
|---|---|---:|---:|---:|---:|
| Resize only (baseline) | 128×128 | 8.83% | 0.0877 | 8,666 | 26.31 |
| Mean 3×3 | 128×128 | 8.42% | 0.0840 | 8,666 | 38.35 |
| Mean 5×5 | 128×128 | 10.05% | 0.0996 | 8,666 | 28.93 |
| Gaussian 3×3 | 128×128 | 8.02% | 0.0800 | 8,666 | 29.40 |
| Gaussian 5×5 | 128×128 | 8.70% | 0.0861 | 8,666 | 32.68 |
| Median 3×3 | 128×128 | 9.51% | 0.0963 | 8,666 | 31.31 |
| Median 5×5 | 128×128 | 10.60% | 0.1068 | 8,666 | 46.41 |
| Histogram equalisation | 128×128 | 8.29% | 0.0878 | 8,666 | 29.63 |
| Contrast stretching | 128×128 | 8.42% | 0.0859 | 8,666 | 29.76 |
| Intensity normalisation | 128×128 | 8.56% | 0.0880 | 8,666 | 20.75 |
| Resize only | 96×96 | 10.19% | 0.1011 | 4,922 | 13.00 |
| Resize only | 64×64 | **11.55%** | 0.1135 | 2,330 | 8.04 |

Source: `results/preprocessing_all/full/table_1_1_all.csv` and `fig_preprocessing_all.png`. The resolution also changes the HOG length, so the resize rows reflect both effects. The original HOG-only experiment is kept as history in `results/table_1_1.csv` (128 × 128 baseline 6.79%).

**Additional experiment** (`results/preprocessing_combinations/full/`), one filter or contrast step on top of each smaller size:

| Operation | VAL at 64×64 | VAL at 96×96 |
|---|---:|---:|
| Resize only | 11.55% | 10.19% |
| Mean 3×3 | 11.55% | 10.46% |
| Mean 5×5 | 11.82% | 9.78% |
| Gaussian 3×3 | 11.55% | 10.05% |
| Gaussian 5×5 | 10.33% | 10.60% |
| Median 3×3 | **12.36%** | 10.33% |
| Median 5×5 | **12.36%** | 10.19% |
| Equalisation | 11.01% | 10.33% |
| Stretching | 10.46% | 10.60% |
| Normalisation | 11.01% | 10.60% |

**Final configuration: 64 × 64 + median 3 × 3** (12.36 % VAL). The two median kernels tie, and the smaller kernel smooths less. The TA confirmed that low handcrafted 1-NN accuracy is expected: the goal is a fair comparison, not a high score from repeated tuning on VAL. No further preprocessing searches are planned.

```bash
python src/run_table_1_1_all.py               # Table 1.1 (add --limit 100 for a smoke test)
python src/run_preprocessing_combinations.py
python src/make_preprocessing_figures.py      # results/fig_pre_*.png
```

---

## 6. Method 1: handcrafted descriptors

```python
from preprocess import preprocess
from handcrafted import handcrafted_features
x = preprocess(img, size=64, filt="median", ksize=3)
v = handcrafted_features(x)          # (2330,) float32
```

| Descriptor | Selected settings | Features | Columns |
|---|---|---:|---|
| Colour | mean, std, skewness, kurtosis of R, G, B, H, S, V; 8-bin R/G/B and hue histograms (L1) | 56 | 0–55 |
| Uniform LBP | R = 1, P = 16, bilinear circular sampling; global + 4 × 4 grid; P + 2 = 18 bins (L1) | 306 | 56–361 |
| GLCM | 16 grey levels; d = 1, 2, 3; 0°, 45°, 90°, 135°; contrast, homogeneity, energy, correlation, entropy; symmetric, normalised | 60 | 362–421 |
| HOG | [-1, 0, 1] gradients, 8 × 8 cells, 2 × 2-cell blocks (stride 1), 9 unsigned bins, L2-Hys (clip 0.2) | 1,764 | 422–2185 |
| Pooled HOG | 8 × 8-cell histograms summed over a 4 × 4 grid, L2 per region | 144 | 2186–2329 |
| **All handcrafted** | concatenation in this order | **2,330** | |

Notes: kurtosis is E[z⁴] (not excess kurtosis), and the higher moments of a constant channel are set to 0. LBP border pixels without a full neighbourhood are excluded. GLCM offsets are integer row/column shifts, so diagonal offsets are √2 longer than axial ones at the same nominal distance.

Parameter tuning (one factor at a time, 64 × 64, full TRAIN/VAL; `results/handcrafted_tuning/`):

| Descriptor | Configurations (VAL 1-NN) | Selected |
|---|---|---|
| Colour | 8 bins 13.99%; 16: 13.18%; 32: 11.55% | 8 bins |
| LBP | R1/P8/g4 9.78%; R2/P8/g4 8.02%; R1/P16/g4 10.46%; R1/P8/g2 7.61%; R1/P8/g8 8.56% | R1/P16/grid 4 |
| GLCM | L16/d1,2 5.71%; L8 4.48%; L32 5.84%; d1 5.98%; d1,2,3 6.25%; 0°/90° only 5.71% | L16/d1,2,3/4 angles |

HOG settings (8 × 8 cells, 2 × 2 blocks, 9 bins) are the standard Dalal–Triggs choice and were not re-tuned. At 64 × 64 this gives an 8 × 8 cell grid.

**Final cache:**

```bash
python src/extract_handcrafted.py              # features/handcrafted/ (TRAIN/VAL/TEST)
python src/extract_handcrafted.py --limit 20   # smoke test -> features/handcrafted_smoke/
```

Writes `handcrafted_{train,val,test}.npy` (raw float32, 2,330 columns), `labels_*.npy`, `rows_*.csv`, `feature_dictionary.json` (index, name, method, descriptor, calculation, preprocessing, resolution, parameters for every column) and `extraction_cost.json` (ms per image for preprocessing and each descriptor, memory, hardware). The five single-descriptor feature sets of Table 1.2 are column slices of this cache, so they use exactly the same values.

---

## 7. Method 2: frozen Swin-Tiny

torchvision `swin_t`, weights `Swin_T_Weights.IMAGENET1K_V1` (`swin_t-704ceda3.pth`).

Pipeline: RGB → bicubic resize to 224 × 224 → [0, 1] → ImageNet normalisation (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) → frozen Swin-Tiny → final LayerNorm and global average pooling → **768-d vector**. `model.head` is replaced by `nn.Identity()`, every parameter has `requires_grad=False`, the model is in `eval()` and runs under `torch.inference_mode()`. No training or fine-tuning. Method 1's median filter and 64 × 64 resize are **not** used here.

Architecture (for the report's block diagram): 224 × 224 × 3 → 4 × 4 patch embedding (56 × 56 × 96) → stage 1: 2 blocks (56 × 56 × 96) → merge → stage 2: 2 blocks (28 × 28 × 192) → merge → stage 3: 6 blocks (14 × 14 × 384) → merge → stage 4: 2 blocks (7 × 7 × 768) → LayerNorm → average pool → 768. **27,519,354 parameters** in the head-removed backbone (105.2 MB float32). The removed 1000-class head has 769,000. Every layer is pretrained and frozen, and no new head is attached. The names `swin_t_000 … swin_t_767` are learned coordinates with no individual physical meaning.

Results so far (full TRAIN/VAL, `features/transformer/transformer_baseline.csv`): **1-NN VAL accuracy 89.81 %** (661/736), macro-F1 0.8965. Extraction 230.5 ms per image on CPU (Windows 10, Intel, batch 1, excluding image and model loading). The 100-image smoke test (78.00 %) is in `results/transformer/quick_100/` and is not an official result.

```bash
python src/test_transformer_example.py                 # single-image smoke test
python src/extract_transformer.py                      # TEST cache (TRAIN/VAL are already cached)
python src/extract_transformer.py --splits train val test   # only to rebuild everything
```

`extract_transformer.py` never scores anything. It writes `transformer_test.npy`, `labels_test.npy`, `rows_test.csv` and `extraction_cost.json` (ms per image, memory, parameter count, model size, hardware). The TRAIN/VAL matrices in the repository are reused: do not re-run Swin-Tiny on them.

---

## 8. Method 3: bag of visual words

`src/bovw.py`, `src/run_bovw.py` (already run; caches in `features/bovw/`, metadata in `results/bovw_metadata.json`).

- OpenCV SIFT on images resized to 224 × 224 (INTER_AREA) and converted to grey, on average about 315 keypoints per image, and no image without keypoints. An image without keypoints would get an all-zero histogram.
- Vocabulary: `sklearn.cluster.MiniBatchKMeans` (batch 4096, n_init 3, max_iter 100, seed 42) on at most 200 random descriptors per **TRAIN** image.
- Each descriptor is assigned to its nearest word, and the histogram is L1-normalised. Features `bovw_word_000 …`.
- Vocabulary size chosen on VAL with 1-NN:

| V | VAL 1-NN accuracy | Macro-F1 | k-means fit |
|---:|---:|---:|---:|
| **100** | **7.88%** | 0.0755 | 6.3 s |
| 200 | 5.57% | 0.0548 | 8.2 s |
| 500 | 6.25% | 0.0574 | 27.0 s |

SIFT extraction takes about 26–28 ms per image. Keypoint figure: `results/figures/bovw_keypoints.png`.

```bash
python src/run_bovw.py              # full run (about 4 min)
python src/run_bovw.py --limit 50   # smoke test -> features/bovw_smoke/
```

---

## 9. Feature matrices, ALL and the feature dictionary

| Matrix | TRAIN | VAL | TEST | Folder |
|---|---|---|---|---|
| Handcrafted | 2944 × 2330 | 736 × 2330 | 3669 × 2330 | `features/handcrafted/` |
| Swin-Tiny | 2944 × 768 | 736 × 768 | 3669 × 768 | `features/transformer/` |
| BoVW | 2944 × 100 | 736 × 100 | 3669 × 100 | `features/bovw/` |
| ALL | 2944 × 3198 | 736 × 3198 | 3669 × 3198 | `features/all/` |

Every folder has `<prefix>_{train,val,test}.npy` (raw float32 values, before any standardisation), `labels_*.npy`, `rows_*.csv` and `feature_dictionary.json`.

```bash
python src/build_all.py      # features/all/ + global features/feature_dictionary.json
```

`build_all.py` checks every method's rows and labels against `splits/`, concatenates handcrafted → Swin-Tiny → BoVW, refuses non-finite values, duplicate names or dictionary/column mismatches, and re-indexes the dictionaries. Nothing is fitted, so this step cannot leak.

**Feature dictionary JSON schema** (`features/feature_dictionary.json`, one object per ALL column, in column order):

| Key | Type | Meaning |
|---|---|---|
| `index` | int | column in ALL (0-based) |
| `name` | str | unique feature name |
| `method` | str | `Handcrafted`, `Frozen Transformer` or `BoVW` |
| `descriptor` | str | Colour, LBP, GLCM, HOG, Pooled HOG, Swin-Tiny or SIFT-BoVW |
| `calculation` | str | how the value is computed |
| `preprocessing` | str | preprocessing before extraction |
| `resolution` | [int, int] | extractor input size (64 × 64 or 224 × 224) |
| `method_index` | int | column inside the method's own matrix |
| `source` | str | cache folder (`handcrafted`, `transformer`, `bovw`) |
| method-specific | | `parameters` (handcrafted), `weights` (Swin-Tiny), `vocabulary_size`, `seed` (BoVW) |

Example:

```json
{"index": 2330, "name": "swin_t_000", "method": "Frozen Transformer", "descriptor": "Swin-Tiny",
 "calculation": "Learned activation 0 from the global average pooled Swin-Tiny backbone before classification.",
 "preprocessing": "RGB, bicubic resizing, ImageNet normalisation", "resolution": [224, 224],
 "weights": "IMAGENET1K_V1", "method_index": 0, "source": "transformer"}
```

**Extraction time per image** is recorded per method in `features/handcrafted/extraction_cost.json`, `features/transformer/extraction_cost.json` (and `transformer_baseline.csv` for TRAIN/VAL) and `results/bovw_metadata.json`, and is collected in Table 1.5.

---

## 10. Nearest-neighbour classifiers (Tables 1.2 and 1.3)

`src/knn.py` (NumPy only, no scikit-learn neighbours):

- `Standardizer`: z-score with **TRAIN** mean and std. Constant columns get std 1.
- `distance_matrix`: Euclidean via ‖q‖² + ‖t‖² − 2 q·t, cosine via normalised dot products. Vectorised over chunks of 512 query images, with no loop over pairs.
- 1-NN: label of the closest TRAIN image under the Euclidean distance.
- K-NN: uniform majority vote of the K nearest. Ties go to the class of the nearest of the tied neighbours.
- Grid: K ∈ {3, 5, 9, 15} × {Euclidean, cosine}, separately per feature set, on VAL. Chosen = highest VAL accuracy, ties → Euclidean, then the smaller K.

`src/run_knn_tables.py` runs this for the nine feature sets: Colour, LBP, GLCM, HOG, Pooled HOG, All handcrafted, Backbone (Swin-Tiny), BoVW and ALL.

```bash
python src/run_knn_tables.py                    # VAL only; freezes the choices in results/knn/knn_decisions.json
python src/run_knn_tables.py --evaluate-test    # ONCE, after every VAL decision is final
python src/run_knn_tables.py --sets BoVW "Backbone (Swin-Tiny)"   # subset
```

Outputs in `results/knn/`:

| File | Contents |
|---|---|
| `table_1_3_knn_grid_val.csv` | VAL accuracy, macro-F1 and prediction time for all 8 settings per feature set, chosen flag |
| `table_1_2_feature_sets_val.csv` | per set: feature count, 1-NN and tuned K-NN VAL accuracy and macro-F1, chosen setting, TRAIN memory |
| `knn_decisions.json` | frozen choice per set (written before TEST is read), rule, hardware |
| `fig_val_acc_vs_k.png` | **required figure**: VAL accuracy versus K, every feature set, both distances |
| `fig_confusion_val.png`, `confusion_val_<set>.csv` | VAL confusion matrices of the chosen K-NN |
| `table_1_5_knn_cost.csv` | prediction time per image for every K and distance |
| after `--evaluate-test`: `table_1_2_feature_sets.csv` | Table 1.2 with TEST 1-NN and K-NN accuracy and macro-F1 |
| after `--evaluate-test`: `table_1_3_chosen_test.csv` | chosen setting, its VAL accuracy and its TEST accuracy |
| after `--evaluate-test`: `fig_confusion_test.png`, `confusion_test_<set>.csv` | TEST confusion matrices |

With `--evaluate-test` the script reads the frozen choices from `knn_decisions.json` and never re-chooses. It refuses to run if there is no frozen choice for a set.

**Results so far** (Swin-Tiny and BoVW, the caches already in the repository; `results/knn_partial_transformer_bovw/`, VAL only):

| Feature set | Features | 1-NN VAL | Euclid K=3/5/9/15 | Cosine K=3/5/9/15 | Chosen | K-NN VAL | Macro-F1 |
|---|---:|---:|---|---|---|---:|---:|
| Swin-Tiny | 768 | 89.81% | 89.81 / 89.13 / 88.32 / 88.72 | 90.49 / 91.17 / **91.71** / 91.71 | cosine, K = 9 | **91.71%** | 0.9160 |
| BoVW (V = 100) | 100 | 7.88% | 8.15 / 7.20 / 7.07 / 7.88 | 9.78 / 9.51 / **11.01** / 10.33 | cosine, K = 9 | 11.01% | 0.1047 |

Cosine distance suits both. Swin-Tiny activations and L1 word histograms carry their information in the direction of the vector, while the overall magnitude varies from image to image. For the handcrafted sets the comparison comes from the official run.

---

## 11. mRMR feature selection (Table 1.4)

**Library, checked in the installed source of `mrmr-selection` 0.2.8 (`mrmr/pandas.py`, `mrmr/main.py`):**

| Item | Value |
|---|---|
| Package / function | `mrmr-selection` 0.2.8, `mrmr.mrmr_classif` |
| Relevance | ANOVA **F-statistic** between each feature and the breed (`relevance='f'`) |
| Redundancy | **mean absolute Pearson correlation** with the already selected features, floored at 0.001 (`redundancy='c'`, `denominator='mean'`) |
| Combination | **Ratio** F / mean \|corr\| (FCQ), not a difference |
| Search | Greedy. The first pick has the highest F, then each step adds the highest ratio. Constant TRAIN features are never picked |
| Fitted on | TRAIN features and labels only |

**Protocol:** ALL raw values → `mrmr_classif` on TRAIN for k = 20, 50 and 100 → keep the **original values** of those columns → standardise with TRAIN statistics → K-NN with the setting chosen for ALL in Table 1.3 → VAL accuracy. k is chosen on VAL (ties → smaller k) and written to the metadata before TEST is read. Selections are nested (k = 20 ⊂ 50 ⊂ 100), and each k is still run separately so its selection time is measured honestly.

```bash
python src/run_mrmr.py --knn-k K --knn-metric M                   # VAL (K, M from results/knn/knn_decisions.json, set "ALL")
python src/run_mrmr.py --knn-k K --knn-metric M --evaluate-test   # TEST, once
```

`run_milestone1.py` passes K and M automatically. Outputs in `results/mrmr/`: `table_1_4_mrmr.csv` (VAL/TEST accuracy and macro-F1, selection time, prediction time, selected count per method and per descriptor), `table_1_5_mrmr_cost.csv`, `selected_features_k{20,50,100}.csv` (rank, ALL index, name, method, descriptor, F relevance), `selected_features_per_descriptor.csv`, `mrmr_metadata.json`, **`fig_mrmr_val_acc_vs_k.png`** (required figure), `fig_mrmr_selected_per_descriptor.png`, and after TEST `test_predictions_k<k>.csv` and `test_confusion_k<k>.csv`.

**Pipeline check so far** (not Table 1.4: Swin-Tiny + BoVW only, 868 columns, VAL; `results/mrmr_partial_transformer_bovw/`, K-NN cosine K = 9):

| k | VAL accuracy | Macro-F1 | Selection time | Selected: Swin-Tiny / BoVW |
|---:|---:|---:|---:|---|
| 20 | 83.97% | 0.8340 | 4.8 s | 20 / 0 |
| 50 | 89.13% | 0.8879 | 8.7 s | 50 / 0 |
| 100 | **90.49%** | 0.9030 | 16.6 s | 100 / 0 |
| all 868 | 92.53% | n/a | n/a | 768 / 100 |

No BoVW word was selected, because the Swin-Tiny columns have far larger F-statistics. Expect the same for the handcrafted columns on the official ALL.

---

## 12. Cost (Table 1.5)

```bash
python src/run_cost_table.py      # results/table_1_5_cost.csv + results/fig_accuracy_vs_cost_m1.png
```

The script collects (it does not re-time) extraction time per image and matrix memory for each method and each handcrafted descriptor, Swin-Tiny model size, BoVW vocabulary fit time, mRMR selection time and prediction time at each k, and K-NN prediction time per image at each K and distance, each with its hardware string. The figure plots chosen K-NN VAL accuracy against extraction + prediction time per image for every feature set. Timing scopes are stated in each source JSON: batch 1, single process, and image decoding excluded unless the column says so.

---

## 13. Figures checklist

| Required figure (brief) | File | Script |
|---|---|---|
| Example images + histograms before/after each preprocessing step | `results/fig_pre_filters.png`, `fig_pre_contrast.png`, `fig_pre_resize.png` | `make_preprocessing_figures.py` ✅ |
| 1-NN VAL accuracy per preprocessing change | `results/preprocessing_all/full/fig_preprocessing_all.png`, `results/fig_preprocessing_val_acc.png` | `run_table_1_1_all.py` ✅ |
| Colour and LBP histograms and GLCM statistics, several breeds | `results/figures/fig_descriptors_by_breed.png`, `glcm_stats_by_breed.csv` (final settings); older: `color_histograms.png`, `lbp_histograms.png`, `glcm_comparison.png` | `make_m1_figures.py` (run step 8) |
| VAL accuracy versus K for every feature set | `results/knn/fig_val_acc_vs_k.png` | `run_knn_tables.py` (step 6) |
| VAL accuracy versus k for mRMR | `results/mrmr/fig_mrmr_val_acc_vs_k.png` | `run_mrmr.py` (step 7) |
| Confusion matrices | `results/knn/fig_confusion_val.png`, `fig_confusion_test.png` | `run_knn_tables.py` |
| Example images with HOG, LBP and keypoint visualisations | `results/figures/fig_hog_lbp_keypoints.png`, `results/figures/bovw_keypoints.png` | `make_m1_figures.py`, `run_bovw.py` |
| Accuracy versus cost (Milestone 1 part) | `results/fig_accuracy_vs_cost_m1.png` | `run_cost_table.py` (step 9) |

---

## 14. Tests

```bash
python -m pytest tests -q        # 75 tests, about 10 s
```

| Test file | Covers |
|---|---|
| `test_color.py`, `test_lbp.py`, `test_glcm.py`, `test_hog.py` | each descriptor: known values, normalisation, shapes, names |
| `test_handcrafted.py`, `test_extract_handcrafted.py` | combined vector, column ranges, per-column dictionary fields |
| `test_preprocess.py` | kernels, median, own histogram, equalisation, stretching, normalisation |
| `test_knn.py` | TRAIN standardisation, distances against brute force, 1-NN, vote tie-break, grid tie-break, metrics |
| `test_transformer.py` | frozen, eval mode, no head, 768-d finite deterministic output, parameter count (random weights, no download) |
| `test_bovw.py`, `test_build_all.py`, `test_mrmr.py` | BoVW encoding, ALL alignment and dictionary, mRMR behaviour |
| `test_run_knn_tables.py` | end to end on synthetic caches: VAL run never touches TEST, TEST run uses the frozen choice, refuses without one |
| `test_make_splits.py` | split creation |

---

## 15. Demo notebook and report

- `notebooks/m1_demo_table_1_3.ipynb` reproduces **Table 1.3** (the K-NN grid on VAL, chosen setting, VAL-vs-K plot) from the cached features in under a minute. Run it with `jupyter notebook notebooks/m1_demo_table_1_3.ipynb` or `jupyter nbconvert --to notebook --execute --inplace notebooks/m1_demo_table_1_3.ipynb`. It currently shows Swin-Tiny and BoVW. Re-run it after section 0 to include all nine sets.
- `report/milestone1_report_draft.md` has every report section from the brief. Methods, protocol, the Swin-Tiny architecture with its parameter count and the JSON schema are written. Each result points to the CSV or figure it comes from. Export the final version to `report/Milestone1_Report.pdf`. `report/Milestone1_Preprocessing_Section.docx` holds the preprocessing section.

---

## 16. Rules we follow

| Allowed | Not allowed |
|---|---|
| Libraries for I/O, resizing, convolution, histogram counting, colour conversion | Ready-made colour/LBP/GLCM/HOG descriptors (e.g. `skimage.feature.hog`) |
| OpenCV SIFT and k-means for BoVW; library mRMR | Fitting the vocabulary or mRMR on VAL/TEST |
| torchvision pretrained Swin-Tiny as a frozen extractor | Training or fine-tuning it in Milestone 1 |
| NumPy vectorised K-NN | `sklearn.neighbors`, loops over image pairs |
| TRAIN-only fitting, VAL-only choices, one TEST evaluation | Choosing anything after seeing TEST; re-splitting |

Seed 42 everywhere a seed applies. Script entry points are guarded by `if __name__ == "__main__":`. Smoke-test outputs (`--limit`) go to `*_smoke` or `quick_*` folders and are never official results. No row is dropped silently.

---

## 17. Submission and tagging

- Commit `src/`, `tests/`, `features/` (matrices, labels, rows, dictionaries, cost JSON), `results/`, `notebooks/` and `report/`. Never commit `data/`, `__pycache__/`, `.pytest_cache/`, virtual environments or `.pth` weights (all git-ignored).
- Expected cache sizes: handcrafted about 69 MB for all three splits, ALL about 94 MB (`all_test.npy` alone is about 47 MB), all under GitHub's 100 MB per-file limit but above the 25 MB browser-upload limit. Push them with git (command line or GitHub Desktop), not through the web uploader.
- The report is a PDF in `report/` with the sections Summary, Data and splits, Methods, Network architectures, Protocol, Results, Discussion and Individual contributions.
- After review: `git tag m1-final && git push origin m1-final`.
- Oral assessment: every member must be able to explain and modify any part of the code.

---

## 18. Milestone 2 (next phase)

Same splits, PyTorch, our own training and evaluation loops.

- **Classifiers:** fine-tune three ImageNet-pretrained networks at 224 × 224 (one CNN such as ResNet-50 or EfficientNet-B0, one transformer, one of our choice) with the same augmentation, loss, optimiser, epoch budget and VAL early stopping. At most 8 trials per model. Report parameters, size, training and inference time, and compare with the best Milestone 1 K-NN. Then tune at least five hyper-parameters of the best model with a random search of at most 30 trials on VAL, and score its TEST result once.
- **Semantic segmentation:** an encoder-decoder (U-Net, DeepLabV3 or SegFormer) for the three trimap classes at 256 × 256 (nearest-neighbour for masks), pixel-wise cross-entropy. Report mIoU, per-class IoU and pixel accuracy on VAL and TEST.
- **Instance segmentation:** COCO-pretrained torchvision Mask R-CNN, one pet class, targets built from the trimap (state whether border pixels are merged). Report box and mask AP at 0.5 and 0.5:0.95, and compare pet IoU with the semantic model on the same TEST images.
- Tables 2.1–2.4, training and validation curves, VAL accuracy against each hyper-parameter, confusion matrices, predictions next to ground truth, and accuracy against cost for both milestones. Tag `m2-final`.
