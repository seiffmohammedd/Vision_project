# CSE480 — Machine Vision Project

**Ain Shams University · Faculty of Engineering · Mechatronics Engineering Department · Fall 2026**

Oxford-IIIT Pet — 37-breed classification, feature selection and segmentation.

This README is a team handover and progress update for Milestone 1. It explains what has been implemented, how to reproduce the experiments, which settings have been selected, and what remains before submission. Updated 1 December 2026. This handover carries forward the original team README conventions and the official project requirements. The immediate priority is to finish Milestone 1 integration, not to repeat completed feature-extraction experiments.

## Start here — what the team needs to do next

**Method 1 and Method 2 feature extraction and full validation baselines are complete. No more preprocessing trials or transformer optimisation are planned for Milestone 1.** Remaining items below are not claims about teammates' local progress; each owner should confirm their status in the group chat. Owners are intentionally blank until the team agrees.

| Priority | Task / owner | Can start when? | Definition of done |
|---|---|---|---|
| 1A | Final handcrafted cache — Owner: ___ | Now | Raw TRAIN/VAL vectors with selected median preprocessing; individual descriptor slices, matching labels/names, dictionary, cost and tests |
| 1B | Finalise transformer handover — Owner: ___ | Now | Reuse existing TRAIN/VAL cache; read full macro-F1/cost from CSV, verify row order, tests, architecture diagram and publish result files |
| 1C | BoVW — Owner: ___ | Now, in parallel | SIFT, TRAIN-only vocabulary trials (100/200/500), choose on VAL; cache vectors, vocabulary, dictionary, keypoint plots and timings |
| 1D | Report and preprocessing figures — Owner: ___ | Now, in parallel | Verify existing before/after figures, descriptor figures and original/new Table 1.1; draft methods and protocol |
| 2 | Integrate ALL — Owner: ___ | After 1A–1C | Match exact split rows and labels, concatenate raw vectors, generate global feature dictionary and verify dimensions |
| 3 | 1-NN and K-NN grid — Owner: ___ | As each feature set becomes ready; ALL after step 2 | Final VAL baseline and all eight K-NN settings for each of nine feature sets, selected setting and costs |
| 4 | mRMR — Owner: ___ | **Code ready** (`src/build_all.py`, `src/run_mrmr.py`, see section 10); run after ALL and its K-NN grid | TRAIN-only selection at k=20/50/100; VAL comparisons, selected indices, time and method breakdown |
| 5 | Freeze and TEST — Owner: ___ | After all validation decisions are recorded | Extract any missing TEST caches with fixed settings; perform prescribed final TEST evaluations once, no retuning |
| 6 | Final deliverables — Everyone | After results are available | Tables 1.1–1.5, figures, cost, report, demonstration notebook, review, contribution list and `m1-final` tag |

### Current full-split 1-NN comparison

| Feature representation | Features | TRAIN | VAL | VAL accuracy |
|---|---:|---:|---:|---:|
| All handcrafted (64×64 + median 3×3) | 2,330 | 2,944 | 736 | 12.36% |
| Frozen Swin-Tiny | 768 | 2,944 | 736 | **89.81%** |
| BoVW | 100 / 200 / 500 | 2,944 | 736 | Pending |
| ALL | 3,098 + vocabulary size | 2,944 | 736 | Pending |

Same split files, TRAIN-only standardisation and Euclidean 1-NN; different feature extraction pipelines. Improvement is 77.45 percentage points. TEST is not evaluated. The 78% quick transformer result is retained only as a smoke test, not an official comparison. Do not infer missing macro-F1 or timing from the graph.

### Before anyone runs more code

- Pull/download the latest team files without deleting your local work or dataset. Confirm ownership in the group chat; one owner per file.
- Check whether a required cache already exists. Do not rerun Swin-Tiny to recover the graph or the score.
- Run `py -3.12 -m pytest tests -q` on the integrated repository; report failures and resolve them before final evaluation.
- Keep the original split CSVs and result files unchanged. Archive experiment outputs before a rerun.
- Read sections 7–11 for the remaining technical work and section 15 for the final acceptance checklist.

## 1. Current progress

| Component | Status |
|---|---|
| Dataset loader, fixed splits, preprocessing, HOG/pooled HOG, K-NN and metrics | Existing team implementation; reused, not replaced |
| Colour, uniform LBP and GLCM | Implemented, tested and visualised |
| Combined handcrafted extractor | Implemented; selected descriptor settings integrated |
| Handcrafted descriptor comparison and parameter tuning | Full TRAIN/VAL experiments completed |
| Table 1.1 with all handcrafted features | Completed |
| Additional resize + filtering comparison | Completed; selected 64×64 + median 3×3 |
| Final handcrafted cache and dictionary | Still to verify/generate with selected preprocessing |
| Frozen Swin-Tiny | Implemented; pretrained weights loaded and single-image checks passed |
| Swin-Tiny 100-image TRAIN/VAL smoke test | Completed; 78.00% VAL accuracy |
| Swin-Tiny full TRAIN/VAL extraction | Completed; **89.81%** VAL accuracy (661/736 correct); exact macro-F1 and cost still to copy from CSV |
| ALL builder and mRMR (Table 1.4) | Implemented and tested (`src/build_all.py`, `src/mrmr_select.py`, `src/run_mrmr.py`); verified on Swin-Tiny + BoVW TRAIN/VAL. Official run waits for the handcrafted cache and the Swin-Tiny TEST cache (section 10) |
| Final K-NN experiments | Remaining / coordinate with responsible team members |
| TEST evaluation | Not performed in the experiments documented here |
| Final report, notebook and submission | Remaining |

The optional third preprocessing trial is not part of the selected workflow; do not include it in the selected results or rerun it, even if local trial files exist. Do not run further preprocessing searches just to increase the score. The TA confirmed that low handcrafted 1-NN accuracy is expected. The objective is a fair comparison, not achieving a high score by repeatedly tuning on VAL.

## 2. Dataset and fixed splits — do not change

Dataset: [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), 7,349 RGB images, 37 cat/dog breeds, with breed labels and trimap masks (pet, background, border).

| Split | Images | Purpose |
|---|---:|---|
| TRAIN | 2,944 | Fit scalers, vocabulary, selector and models; reference samples for nearest neighbours |
| VAL | 736 | Choose preprocessing, descriptor parameters, vocabulary size, K, distance and mRMR feature count |
| TEST | 3,669 | Final evaluation only after all choices are frozen |
| Total | 7,349 | |

- Use `splits/train.csv`, `splits/val.csv` and `splits/test.csv`, stratified from the official trainval set; use the official TEST set unchanged. Seed: **42** (team convention).
- Do not rerun `make_splits.py`, resplit the data or change labels. Use the exact same splits throughout both milestones.
- Use the shared `src/data.py` loader rather than making a second dataset reader. `data.load_split("train")`, `data.load_split("val")`, `data.load_split("test")` return the existing split rows; `data.read_rgb(image_name)` returns an RGB uint8 image. Existing columns include `image_name`, `label`, `species`, `breed`.
- Save feature rows in the same order as the original split CSV. Never sort filenames or shuffle full matrices independently. Labels must match those rows across every method. Verify `image_name` and labels before concatenating.
- Do not fit anything on VAL or TEST. Do not use TEST images or scores for choosing settings. Fixed, label-independent extraction of TEST features for the required cache is permitted once the pipeline is fixed; this is not TEST evaluation.
- Quick experiments may sample TRAIN and VAL using seed 42, but their matrices/results must stay separate and must not be used as official full-split results.

Expected local dataset layout (keep `splits/` at the repository root):

```text
data/
└── oxford-iiit-pet/
    ├── images/          # JPG files directly here, not a nested images folder
    └── annotations/     # trainval.txt, test.txt, trimaps/
```

## 3. Setup and running the code

Install Python 3.12; verify with `py -3.12 --version`. If using Download ZIP, open the inner folder containing `src/`, `splits/` and `tests/`. Run commands from the repository root in the VS Code terminal. The current development environment is Windows with Python 3.12. Other team members may use `python` in place of `py -3.12` if their interpreter is configured correctly.

```powershell
py -3.12 -m pip install numpy pandas matplotlib opencv-python scipy scikit-image scikit-learn pytest
# mRMR feature selection (section 10); tested with mrmr-selection 0.2.8
py -3.12 -m pip install mrmr-selection
# CPU-only PyTorch installation (for the current Swin-Tiny machine)
py -3.12 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
py -3.12 -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

Use the team's existing requirements file if available; update it jointly rather than replacing it blindly. `scikit-image` can be used for reference checks, not as the submitted handcrafted descriptor implementation. `timm` is not needed for the selected torchvision Swin-Tiny. GPU users should install a matching PyTorch/torchvision build for their hardware. Record actual package versions, hardware, seed, batch size and timing scope for every official run.

## 4. Files and responsibilities

### Existing shared code (do not duplicate or overwrite)

| File | Purpose |
|---|---|
| `src/data.py` | Load saved splits and RGB images/trimaps |
| `src/preprocess.py` | Resizing, filtering, contrast and intensity normalisation |
| `src/hog.py` | From-scratch HOG and pooled HOG, with feature names |
| `src/knn.py` | TRAIN standardisation and nearest-neighbour classifiers |
| `src/metrics.py` | Accuracy and macro-F1 |
| `src/make_splits.py` | Original split creation; **do not rerun** |
| `src/run_table_1_1.py` | Original HOG-only preprocessing comparison; `results/table_1_1.csv`, `results/fig_preprocessing_val_acc.png` |
| `src/make_preprocessing_figures.py` | Existing example images and histograms before/after preprocessing; `results/fig_pre_*.png` |

### Added code — Method 1

| File | Purpose |
|---|---|
| `src/color.py` | RGB/HSV statistical moments and RGB/hue histograms; names for every column |
| `src/lbp.py` | Uniform LBP, circular sampling with bilinear interpolation, global/spatial histograms and names |
| `src/glcm.py` | Grey-level quantisation, symmetric normalised co-occurrence matrices, five statistics and names |
| `src/handcrafted.py` | Selected parameters; extract the five descriptors separately or concatenate them in fixed order |
| `src/make_color_figures.py` | Example RGB and hue histograms |
| `src/make_lbp_figures.py` | Example LBP maps, grid and histograms |
| `src/make_glcm_figures.py` | Example quantised images, GLCM heatmaps and statistics |
| `src/run_handcrafted_baseline.py` | Initial individual/combined descriptor comparison using 1-NN |
| `src/tune_handcrafted.py` | 14 one-at-a-time descriptor parameter configurations |
| `src/run_table_1_1_all.py` | Required one-change-at-a-time preprocessing comparison with all handcrafted features |
| `src/run_preprocessing_combinations.py` | Additional comparison of resizing with one filter/contrast operation |
| `tests/test_color.py` | Colour moments, histogram normalisation, shape and feature names |
| `tests/test_lbp.py` | LBP patterns, histograms, dimensions and range |
| `tests/test_glcm.py` | Quantisation, matrix symmetry/normalisation, known statistics and dimensions |
| `tests/test_handcrafted.py` | Combined dimensions, names, order and numerical validity |

### Added code — Method 2

| File | Purpose |
|---|---|
| `src/transformer.py` | Frozen ImageNet-pretrained Swin-Tiny; input preprocessing, feature extraction and feature names |
| `src/test_transformer_example.py` | Single TRAIN-image smoke test; feature shape/type, finite values, frozen parameters and eval mode |
| `src/run_transformer_baseline.py` | Extract TRAIN/VAL, save raw matrices, run 1-NN and record results, metadata, dictionary and graph |

### Added code — ALL and mRMR (section 10)

| File | Purpose |
|---|---|
| `src/build_all.py` | Concatenate the method caches into ALL with row/label checks and a merged feature dictionary |
| `src/mrmr_select.py` | `mrmr_classif` wrapper, subset K-NN evaluation, k choice and per-descriptor counts |
| `src/run_mrmr.py` | Table 1.4 and mRMR cost rows; figures and metadata in `results/mrmr/` |
| `tests/test_mrmr.py`, `tests/test_build_all.py` | Unit tests for the above |

The `extract_handcrafted.py` final extraction script was discussed but its creation/run is not confirmed. Ensure it uses the final preprocessing before generating any final cache. Do not assume that every historical experiment already used the current selected settings. The figures and latest combined test should also be checked before submission.

## 5. Method 1 — Handcrafted descriptors

### Selected final configuration

```python
# Use the shared preprocess module; no duplicate preprocessing functions.
from preprocess import preprocess
from handcrafted import handcrafted_features

processed = preprocess(img, size=64, filt="median", ksize=3)
vector = handcrafted_features(processed)  # (2330,), float32
```

Apply resize then median filter; no equalisation, stretching or intensity normalisation. Feature standardisation for classification is a separate operation.

| Descriptor | Selected settings | Features at 64×64 |
|---|---|---:|
| Colour | RGB + HSV mean, std, skewness, kurtosis; 8 bins per R/G/B/H histogram | 56 |
| Uniform LBP | Radius 1, 16 neighbours; global + 4×4 grid; 18 bins per histogram | 306 |
| GLCM | 16 grey levels; distances 1, 2, 3; angles 0°, 45°, 90°, 135°; 5 statistics | 60 |
| HOG | Cell 8×8; block 2×2 cells; 9 unsigned orientation bins; L2-Hys normalisation | 1,764 |
| Pooled HOG | Cell 8×8; 9 bins; 4×4 spatial grid | 144 |
| **All handcrafted** | Concatenate in the exact order above | **2,330** |

Column ranges (zero-based, inclusive): colour 0–55, LBP 56–361, GLCM 362–421, HOG 422–2185, pooled HOG 2186–2329. Use names returned by the actual extractor, not manually guessed names.

Implementation notes:
- Colour: 24 statistics (six channels × four moments) + 32 histogram values. Histograms are L1 normalised; undefined higher moments on constant channels are handled safely.
- LBP: compare circular neighbours with the centre, count circular transitions, and use P+2 uniform bins. Border pixels without a valid neighbourhood are excluded; global and grid histograms are L1 normalised.
- GLCM: quantise greyscale, count valid pairs at each offset, symmetrise and normalise, then compute contrast, homogeneity, energy, correlation and entropy. The current offset convention uses integer row/column shifts; diagonal offsets have a longer Euclidean separation than axial offsets at the same nominal distance. Document the convention.
- HOG and pooled HOG reuse the team's gradient implementation. Verify the report's HOG parameter justification; the inherited settings were not newly tuned in these experiments.
- Each descriptor returns a one-dimensional finite `float32` array; feature names must match the array exactly.

### Initial descriptor comparison (before tuning; resize only at 64×64)

| Feature set | Features | Full VAL 1-NN accuracy |
|---|---:|---:|
| Colour | 88 | 13.18% |
| LBP | 170 | 9.78% |
| GLCM | 40 | 5.71% |
| HOG | 1,764 | 8.15% |
| Pooled HOG | 144 | 8.15% |
| All handcrafted | 2,206 | 11.68% |

These are historical baseline results, not final Table 1.2 scores. Colour was strongest individually. More features do not automatically improve nearest-neighbour classification; redundant/noisy dimensions and the large HOG block may influence the distance.

### Descriptor parameter tuning (64×64 resize only, full TRAIN/VAL)

| Descriptor | Parameter configurations and VAL accuracy | Selected |
|---|---|---|
| Colour | 8 bins: 13.99%; 16: 13.18%; 32: 11.55% | 8 bins |
| LBP | R1/P8/grid4: 9.78%; R2/P8/grid4: 8.02%; R1/P16/grid4: 10.46%; R1/P8/grid2: 7.61%; R1/P8/grid8: 8.56% | R1/P16/grid4 |
| GLCM | Levels16/d1,2/all angles: 5.71%; levels8: 4.48%; levels32: 5.84%; d1 only: 5.98%; d1,2,3: 6.25%; angles 0°,90° only: 5.71% | Levels16/d1,2,3/four angles |

These are one-factor experiments around the original settings, not an exhaustive joint search. Although each selected descriptor improved individually, the tuned combined resize-only representation scored 11.55% (vs 11.68% before tuning). Retain that result honestly; the selected median configuration below improved the combined representation.

### Table 1.1 — preprocessing with all tuned handcrafted features

Keep the original HOG-only experiment as historical evidence (128×128 baseline 6.79%, median 5×5 at 128×128 8.02%, 64×64 resize 8.15%). The original README notes two JPEG warnings from slightly damaged images which OpenCV still reads; verify successful reads and never silently drop rows. The required Table 1.1 uses all handcrafted descriptors. Filters/contrast/normalisation were compared at 128×128, and resizing alone at 128, 96 and 64. The classifier remains Euclidean 1-NN with TRAIN-only standardisation.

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

Timing is measured in the experiment and is hardware-dependent. Changing resolution also changes full HOG dimensionality; the result reflects both factors.

### Additional preprocessing experiment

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

**Selected: 64×64 + median 3×3**, giving 12.36% combined 1-NN VAL accuracy (vs 11.55% resize only). Both median kernels tied in accuracy; choose the smaller kernel for less aggressive smoothing. Check the saved CSV for measured extraction time and macro-F1 rather than assuming a value. Keep this experiment separate from the required one-change-at-a-time Table 1.1.

### Reproduce and locate results

```powershell
py -3.12 -m pytest tests/test_color.py tests/test_lbp.py tests/test_glcm.py tests/test_handcrafted.py -q
py -3.12 src/make_color_figures.py
py -3.12 src/make_lbp_figures.py
py -3.12 src/make_glcm_figures.py
py -3.12 src/run_handcrafted_baseline.py
py -3.12 src/tune_handcrafted.py
py -3.12 src/run_table_1_1_all.py
py -3.12 src/run_preprocessing_combinations.py
```

Use `--limit 100` for smoke tests on scripts supporting it; omit it for official experiments. Preserve historical CSVs before rerunning: current shared defaults may differ from the original baseline. Inspect and update the figure scripts to use selected settings and appropriate TRAIN examples. Keep preprocessing before/after examples and histograms separately as required.

| Output location | Contents |
|---|---|
| `results/figures/` | `color_histograms.png`, `lbp_histograms.png`, `glcm_comparison.png` |
| `results/glcm_example_statistics.csv` | Per-example GLCM statistics |
| `results/handcrafted_baseline/full/` | `baseline_accuracy.csv`, `baseline_accuracy.png` |
| `results/handcrafted_tuning/` | `parameter_tuning.csv`, `parameter_tuning.png`, `best_settings.json` |
| `results/preprocessing_all/full/` | `table_1_1_all.csv`, `fig_preprocessing_all.png` |
| `results/preprocessing_combinations/full/` | Additional comparison CSV/plot (same filenames as preceding script unless renamed) |

Six colour and nine LBP tests were reported passed; GLCM tests were completed and combined tests updated. Run the complete test suite on the current shared repository and record the actual pass count before marking this work fully verified.

## 6. Method 2 — Frozen pretrained transformer

Selected architecture: **torchvision Swin-Tiny**, `Swin_T_Weights.IMAGENET1K_V1`, checkpoint `swin_t-704ceda3.pth`.

Pipeline: RGB → direct bicubic resize to 224×224 → convert to [0,1] → ImageNet normalisation (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) → frozen Swin-Tiny → global average pooled features → 768-dimensional vector. Replace `model.head` with `nn.Identity()`, disable gradients, call `eval()` and use inference mode. No training or fine-tuning in Milestone 1. Do **not** apply Method 1's median filter or 64×64 resizing to this method.

Architecture for the report: 224×224×3 input → 4×4 patch embedding → stages 56×56×96, 28×28×192, 14×14×384, 7×7×768 (shifted-window attention and patch merging) → normalisation and global average pooling → 768 features. The original 1,000-class ImageNet head is removed, not replaced by a 37-class learned head. Report actual parameter count and model size (distinguish original network from head-removed backbone), and state pretrained/frozen layers. Feature names `swin_t_000` through `swin_t_767` are learned coordinates, not individually interpretable colour/texture measures.

### Verified results so far

- TRAIN example `Abyssinian_100`: output `(768,)`, `float32`, all finite, frozen parameters, evaluation mode; 0.1248 s for one extraction.
- Smoke test: 100 TRAIN + 100 VAL, seed 42; both matrices `(100,768)`; VAL accuracy **78.00%**; macro-F1 **0.6666**; 121.55 ms/image (CPU). Environment reported PyTorch `2.15.0+cpu`, torchvision `0.29.2+cpu`; CUDA unavailable. Record the full-run environment separately.
- Full experiment completed: 2,944 TRAIN and 736 VAL images, 768 features per image, **89.81% VAL accuracy** (661 correct predictions), compared with 12.36% handcrafted. Confirmed from the saved comparison graph. Exact full-run macro-F1 and extraction time are not yet shared; obtain them from `features/transformer/transformer_baseline.csv`. Do not substitute the smoke-test metrics. TEST remains unevaluated.

### Commands (for reproduction only; do not repeat successful extraction)

```powershell
py -3.12 src/test_transformer_example.py
py -3.12 src/run_transformer_baseline.py --limit 100
py -3.12 src/run_transformer_baseline.py
```

First load downloads pretrained weights to the PyTorch cache. Do not commit those weights. Quick outputs are in `results/transformer/quick_100/`; full outputs are in `features/transformer/`:

```text
transformer_train.npy         # (2944, 768)
transformer_val.npy           # (736, 768)
labels_train.npy
labels_val.npy
rows_train.csv
rows_val.csv
feature_dictionary.json
transformer_baseline.csv
val_predictions.csv
hardware.json
method_comparison.png
```

To recover the already saved full results and graph, run from the repository root:

```powershell
Get-Content features\transformer\transformer_baseline.csv
Get-Content features\transformer\hardware.json
Invoke-Item features\transformer\method_comparison.png
```

The graph was saved before displaying, so closing its window does not delete it. The current script saves TRAIN and VAL only. Add a separate final TEST extraction/cache step, without scoring until settings are frozen. Expected TEST matrix `(3669,768)`. The current script re-extracts vectors when run; reuse saved full matrices for later K-NN/mRMR, not repeated Swin inference. Add formal transformer tests (shape, names, deterministic inference, finite outputs, freeze) as appropriate; the existing example is a smoke test. Move/copy official result CSVs and figures into `results/` for submission while keeping matrices and dictionary under `features/`.

## 7. Method 3 — Bag of Visual Words (remaining)

Follow Section 4 of the official description:

1. Detect keypoints and compute SIFT descriptors on original or 224×224 images. OpenCV SIFT is explicitly allowed. Use one consistent input policy and document it.
2. Use a reproducible subsample of at most 200 local descriptors per TRAIN image to fit a k-means visual vocabulary. Fit on TRAIN only, never VAL/TEST. A library k-means implementation is reasonable; record the implementation, parameters and seed.
3. Try vocabulary sizes **100, 200, 500** on VAL. For each vocabulary, assign each local image descriptor to its nearest visual word; count assignments and L1-normalise the histogram. Handle images with zero detected descriptors explicitly (e.g., zero histogram) and document the choice.
4. Evaluate with the same TRAIN-only standardisation and 1-NN protocol to choose vocabulary size; record the trials, extraction and vocabulary-fit times. Then use the chosen fixed vocabulary to cache TRAIN/VAL/TEST.
5. Return one vector per image, feature names such as `bovw_word_000`, and a dictionary describing the selected vocabulary, assignment and normalisation. Provide example keypoint visualisations. Save the selected vocabulary and settings for reproduction.

Recommended implementation names (coordinate with whoever owns Method 3 before creating files): `src/bovw.py`, `src/run_bovw.py`, `tests/test_bovw.py`. These are suggested, not files confirmed to exist.

## 8. Feature caching and ALL — common team interface

The official description requires TRAIN, VAL and TEST `.npy` feature matrices with labels for each method and for ALL. Table 1.2 also needs colour, LBP, GLCM, HOG and pooled HOG separately; save them individually or obtain them by slicing the final handcrafted cache.

| Matrix | TRAIN | VAL | TEST |
|---|---|---|---|
| Handcrafted | 2944×2330 | 736×2330 | 3669×2330 |
| Swin-Tiny | 2944×768 | 736×768 | 3669×768 |
| BoVW | 2944×V | 736×V | 3669×V |
| ALL | 2944×(3098+V) | 736×(3098+V) | 3669×(3098+V) |

`V` is the selected BoVW vocabulary size (100, 200 or 500); ALL will have 3198, 3298 or 3598 columns respectively. Recommended order: handcrafted → transformer → BoVW. Agree on paths/names with team before merging.

- Save raw feature values (before TRAIN standardisation) as `float32`, labels and row manifests in original split order. No NaNs or infinities. Check shape and unique names.
- Do not regenerate the dataset, fit scalers on combined splits, or concatenate row sets in different orders.
- Fit scalers separately for each feature set on TRAIN only, using shared `knn.Standardizer`. Apply the same fitted statistics to VAL and TEST; handle zero-variance columns safely.
- Reuse cached matrices for classification and mRMR. Track preprocessing and extraction time for each method, separately from I/O, model load, fitting and prediction as appropriate.
- Do not use old 64×64 resize-only handcrafted matrices as final features; they must reflect the frozen 64×64 + median 3×3 setting.

### Feature dictionary schema

Save the merged dictionary at `features/feature_dictionary.json` as required by the original team README. Every column must have a zero-based index, name, method, computation, preprocessing and resolution. Keep method-specific metadata as needed. Example (illustrative; use the actual generated feature name):

```json
{
  "index": 2330,
  "name": "swin_t_000",
  "method": "Frozen Transformer",
  "descriptor": "Swin-Tiny",
  "calculation": "Learned activation 0 after global average pooling, before classification",
  "preprocessing": "RGB, direct bicubic resizing, ImageNet normalisation",
  "resolution": [224, 224],
  "weights": "IMAGENET1K_V1"
}
```

This example uses an ALL column index. In the transformer-only dictionary that same feature has index 0. When concatenating, reindex the dictionaries to match the exact ALL column order and preserve names and metadata. Describe the JSON schema in the report; do not claim that each Swin activation has a named physical meaning.

## 9. Nearest-neighbour experiments — Tables 1.2 and 1.3

Use existing `src/knn.py` and `src/metrics.py`. Confirm their behaviour through unit tests rather than duplicating them.

- Implement 1-NN and K-NN with NumPy only; no scikit-learn nearest-neighbour classifier. Vectorise distance computations (query-image loop allowed, pairwise Python loops not allowed).
- 1-NN: closest TRAIN image using Euclidean distance, no tuned settings.
- K-NN: uniform majority vote; ties broken by the nearest neighbour among tied classes.
- Grid search separately for each feature set: **K = 3, 5, 9, 15** × **Euclidean, cosine** (8 settings per feature set), using VAL only.
- Evaluate colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, backbone, BoVW, and ALL. Use final preprocessing/parameters; recompute individual descriptor scores from the final cache, not the historical tuning results.
- Record VAL accuracy for each setting, selected K/distance, macro-F1, confusion matrices and prediction time. Explain which distance suits each representation. Agree on a deterministic tie-break between settings before selection.
- Once ALL settings are fixed, evaluate the required 1-NN and selected K-NN configurations on TEST once. Do not tune after seeing TEST.

## 10. mRMR feature selection — Table 1.4 (implemented)

What the brief asks (Milestone 1, section 6 and Table 1.4): use a library mRMR, state the package, version, relevance and redundancy measures and whether they are combined as a difference or a ratio; fit the selector on TRAIN only; apply it to **ALL**; choose the number of features **k on VAL from {20, 50, 100}**; feed the **original values** of the selected features to the classifier; report VAL and TEST accuracy with the K-NN setting chosen for ALL in Table 1.3, selection time and selected features per method. Required figure: VAL accuracy versus k.

### Library and what it actually computes

Checked in the installed source of `mrmr-selection` **0.2.8** (`mrmr/pandas.py`, `mrmr/main.py`), not assumed from defaults:

| Item | Value |
|---|---|
| Package / function | `mrmr-selection` 0.2.8 (pip), `import mrmr`, `mrmr.mrmr_classif` |
| Relevance | ANOVA **F-statistic** between each feature and the breed label (`relevance='f'`) |
| Redundancy | **absolute Pearson correlation** with each already-selected feature, floored at 0.001, **averaged** over the selected set (`redundancy='c'`, `denominator='mean'`) |
| Combination | **Ratio** (F / mean \|corr\|, the "FCQ" variant), not a difference |
| Search | Greedy: the first feature has the highest F; every next step adds the feature with the highest ratio. Features with F = 0 or undefined (constant on TRAIN) are never picked |
| Fitted on | TRAIN features + TRAIN labels only. VAL/TEST are never passed to the selector |

F and Pearson correlation do not change under per-feature scaling, so the selector receives raw TRAIN values. Because the search is greedy and deterministic, the k=20 selection is the first 20 features of k=50, which is the first 50 of k=100; the script checks this (`selections_are_nested` in the metadata) but still runs each k separately so the selection time per k is measured honestly.

### Files

| File | Purpose |
|---|---|
| `src/build_all.py` | Builds ALL = handcrafted → transformer → BoVW from the per-method caches. Checks every method's `rows_<split>.csv` and labels against `splits/<split>.csv` before concatenating, merges and re-indexes the feature dictionaries (adds `method_index` and `source`), refuses duplicate names, non-finite values or column/dictionary mismatches. Nothing is fitted, so it cannot leak |
| `src/mrmr_select.py` | Thin wrapper around `mrmr_classif` (returns ALL column indices + selection time), K-NN evaluation of a column subset (TRAIN-only standardisation via `knn.Standardizer`, then `knn.knn_predict`), k choice rule, per-method/descriptor counts, package info |
| `src/run_mrmr.py` | Runs Table 1.4 and the mRMR rows of Table 1.5; writes CSVs, metadata and figures |
| `tests/test_mrmr.py` | Redundant copies are penalised, selection is deterministic and nested, only the rows given are used (TRAIN-only), constant features are never selected, duplicate names rejected, subset evaluation, k tie-break, descriptor grouping, ratio reported |
| `tests/test_build_all.py` | Column order and dictionary re-indexing, rejection of misaligned rows |

### Protocol

1. `build_all.py` concatenates the raw caches (no scaling).
2. K-NN setting = the one chosen for ALL in Table 1.3, passed with `--knn-k` and `--knn-metric`. If they are omitted, the script runs the Table 1.3 grid itself (K ∈ {3, 5, 9, 15} × {Euclidean, cosine}, VAL only, same tie-break as `knn.grid_search`) on the full ALL set and saves it as `all_knn_grid_val.csv`. Use the Table 1.3 value in the final run so the two tables agree.
3. For k = 20, 50, 100: `mrmr_classif` on TRAIN → keep the original values of those columns → standardise with TRAIN mean/std of those columns → K-NN on VAL (accuracy and macro-F1).
4. k is chosen on VAL: highest VAL accuracy, ties go to the smaller k. The decision is written to `mrmr_metadata.json` **before** TEST is opened.
5. TEST is read only with `--evaluate-test`, once, after everything else is frozen. Each k is scored on TEST because Table 1.4 reports TEST for each k, but nothing is chosen from it.

### How to run (repository root)

```powershell
py -3.12 -m pip install mrmr-selection scikit-learn
py -3.12 -m pytest tests/test_mrmr.py tests/test_build_all.py -q

# 1) build ALL once all three method caches exist for TRAIN, VAL and TEST
py -3.12 src/build_all.py
#    -> features/all/all_{train,val,test}.npy, labels_*.npy, rows_*.csv, feature_dictionary.json
#    -> also features/feature_dictionary.json (the global dictionary the brief asks for)

# 2) VAL only: choose k (replace 9/cosine with the Table 1.3 choice for ALL)
py -3.12 src/run_mrmr.py --knn-k 9 --knn-metric cosine

# 3) final TEST evaluation, once, after all VAL decisions are frozen
py -3.12 src/run_mrmr.py --knn-k 9 --knn-metric cosine --evaluate-test
```

Other options: `--ks 20 50 100` (default), `--out results/mrmr` (default), `--all-dir features/all`, `--n-jobs -1` (parallel workers used by the library; record it with the timings), `--limit N` for a quick smoke test. A partial ALL can be built for checks with `--methods` and `--splits`, e.g. `py -3.12 src/build_all.py --methods transformer bovw --splits train val --out features/all_partial`; partial builds never overwrite `features/feature_dictionary.json`.

The handcrafted cache is expected in the same layout as the other methods: `features/handcrafted/handcrafted_{train,val,test}.npy`, `labels_*.npy`, `rows_*.csv` and `feature_dictionary.json` with the names from `handcrafted.handcrafted_names(64)` (the descriptor of each column is recognised from those names: `R_/G_/.../V_` colour, `LBP_`, `GLCM_`, `hog_`, `pooledhog_`). The Swin-Tiny cache needs `transformer_test.npy`, `labels_test.npy` and `rows_test.csv` added.

### Outputs (`results/mrmr/`)

| File | Contents |
|---|---|
| `table_1_4_mrmr.csv` | Per k: chosen flag, K-NN setting, VAL accuracy and macro-F1, (TEST accuracy and macro-F1 after `--evaluate-test`), selection time, prediction ms/image, selected count per method (handcrafted/transformer/BoVW) and per descriptor (colour, LBP, GLCM, HOG, pooled HOG, Swin-Tiny, BoVW) |
| `table_1_5_mrmr_cost.csv` | Per k: selection time, prediction time per image, memory of the selected TRAIN+VAL+TEST matrices (float32) |
| `selected_features_k{20,50,100}.csv` | Rank, ALL column index, name, method, descriptor and TRAIN F relevance of every selected feature (use with the feature dictionary to interpret them) |
| `selected_features_per_descriptor.csv` | Counts per descriptor for each k |
| `all_knn_grid_val.csv` | Only if `--knn-k/--knn-metric` were not given: VAL grid for full ALL |
| `mrmr_metadata.json` | Package/version/measures/ratio, K-NN setting and its source, chosen k and rule, selected indices for every k, nesting check, full-ALL VAL reference, hardware and timing scope, whether TEST was evaluated |
| `fig_mrmr_val_acc_vs_k.png` | **Required figure**: VAL accuracy vs k, with full ALL (no selection) as a dashed reference |
| `fig_mrmr_selected_per_descriptor.png` | Selected features per descriptor for each k |
| `test_predictions_k<k>.csv`, `test_confusion_k<k>.csv` | Only after `--evaluate-test`, for the chosen k |

### Status and results so far

The official ALL could **not** be run yet: the final handcrafted cache (task 1A) is not in the repository, and the Swin-Tiny cache has no TEST split. The Oxford-IIIT Pet download was also blocked in the environment used for this work, so no features were re-extracted. To check the whole pipeline on real data, it was run on the caches that do exist, Swin-Tiny (768) + BoVW (100) = 868 columns, TRAIN/VAL only. This is **not** Table 1.4; outputs are in `results/mrmr_partial_transformer_bovw/` (CPU, `n_jobs=-1`):

| k | VAL accuracy | VAL macro-F1 | Selection time | Selected: Swin-Tiny / BoVW |
|---:|---:|---:|---:|---|
| 20 | 83.97% | 0.8340 | 4.8 s | 20 / 0 |
| 50 | 89.13% | 0.8879 | 8.7 s | 50 / 0 |
| 100 | **90.49%** | 0.9030 | 16.6 s | 100 / 0 |
| all 868 (no selection) | 92.53% | — | — | 768 / 100 |

K-NN setting for this check came from the VAL grid on the 868 columns: K = 9, cosine. Observations to verify on the official ALL: no BoVW word was ever selected, because the Swin-Tiny features have much larger F-statistics; accuracy rises with k and 100 features still trail the full set by about 2 points, so the official run will most likely choose k = 100.

## 11. Official Milestone 1 deliverables

| Table | Required comparison and reported information |
|---|---|
| 1.1 Preprocessing | One change at a time with handcrafted features + 1-NN; VAL accuracy, feature count, time/image |
| 1.2 Feature sets | All nine feature sets listed above; feature count, 1-NN and tuned K-NN accuracy and macro-F1 on VAL/TEST, confusion matrix |
| 1.3 K-NN grid | All K and distance combinations per feature set; VAL accuracy per setting, chosen setting, TEST accuracy once |
| 1.4 Feature selection | mRMR on ALL for k=20,50,100; VAL/TEST accuracy with chosen K-NN setting, selection time, selected features per method |
| 1.5 Cost | Each method, mRMR at each k, K-NN at each K; extraction time, memory, selection time, prediction time/image and hardware |

Required figures checklist:

- [ ] Example images and histograms before and after **each** preprocessing operation.
- [x] 1-NN VAL accuracy for preprocessing changes (all-handcrafted experiment).
- [ ] Colour and LBP histograms and GLCM statistics for several breeds (existing figures; verify selected settings).
- [ ] VAL accuracy versus K for every feature set.
- [ ] VAL accuracy versus k for mRMR (`results/mrmr/fig_mrmr_val_acc_vs_k.png`, generated by `src/run_mrmr.py`; official run pending).
- [ ] Confusion matrices.
- [ ] Example images with HOG, LBP and keypoint visualisations (verify HOG/LBP; BoVW keypoints remaining).
- [ ] Accuracy versus cost, covering configurations of both milestones.

Save numerical tables as CSV as well as plots; report actual measurements, not guessed or preliminary scores. Cost measurements must specify whether loading/preprocessing is included, device, batch size, units and memory measurement method. Model load/download and vocabulary fitting should be reported separately where appropriate. Use consistent timings for comparisons or disclose differences.

## 12. Milestone 2 — keep for the next phase

Keep the same splits. Use PyTorch; pretrained architectures from torchvision, timm, segmentation_models_pytorch or Hugging Face are allowed, but write the training/evaluation loops yourselves.

### Advanced classifiers

- Fine-tune three ImageNet-pretrained classifiers at 224×224 for 37 breeds: one CNN (e.g., ResNet-50/EfficientNet-B0), one transformer, and one of choice (e.g., ConvNeXt-Tiny or another transformer). State frozen/fine-tuned/new layers and classification heads.
- Use the same augmentation, loss, optimiser, epoch budget and VAL early-stopping rule across the three. At most 8 hyperparameter trials per model.
- Compare with best Milestone 1 K-NN. Report parameters, model size, training and inference time, accuracy, macro-F1 and confusion matrices.
- Select the best classifier on VAL, then tune at least five hyperparameters by random search of at most 30 trials on VAL (e.g., LR, weight decay, batch size, dropout, label smoothing, augmentation strength, frozen layers). Report every trial, chosen setting and TEST result once.

### Semantic segmentation

- Train one encoder-decoder (e.g., U-Net with pretrained encoder, DeepLabV3, SegFormer) for three trimap classes: pet, background, border.
- Resize image and mask to 256×256; nearest-neighbour interpolation for masks. Pixel-wise cross-entropy; choose LR and epochs on VAL.
- Report mean IoU, per-class IoU, pixel accuracy on VAL/TEST, training and inference times.

### Instance segmentation

- Fine-tune COCO-pretrained torchvision Mask R-CNN. One pet instance/class plus background. Derive mask and bounding box from trimap; document whether border pixels are merged into pet.
- Use built-in multi-task loss; choose LR and epochs on VAL.
- Report box AP and mask AP at IoU 0.5 and averaged over 0.5:0.95 on VAL/TEST; library AP evaluator allowed (e.g., pycocotools/torchmetrics). Compare pet-class IoU with semantic model on the same TEST images and provide examples.

Required tables: 2.1 classifier comparison; 2.2 semantic segmentation; 2.3 instance segmentation; 2.4 best-classifier hyperparameter tuning. Required figures: training/VAL curves for every model, VAL accuracy versus each tuned hyperparameter, confusion matrices, predictions beside ground truth, accuracy versus cost for both milestones.

## 13. Restrictions and team working rules

| Allowed | Not allowed / avoid |
|---|---|
| Libraries for I/O, resizing, convolution, histogram counting, colour conversion | Ready-made submitted colour/LBP/GLCM/HOG descriptors (e.g., `skimage.feature.hog`) |
| Shared from-scratch preprocessing and descriptors; reference library checks for testing | Replacing required preprocessing with ready-made enhancement algorithms; submitting library descriptors as our own |
| OpenCV SIFT for BoVW; library mRMR | Using VAL/TEST descriptors to fit vocabulary or using VAL/TEST labels to fit selector |
| torchvision/timm pretrained transformer in M1 | Training/fine-tuning the M1 backbone |
| NumPy vectorised nearest-neighbour implementation | `sklearn.neighbors` classifiers or Python loops over every image pair |
| TRAIN-only fitting, VAL-only selection, final TEST evaluation | Data leakage, resplitting or choosing settings after TEST |
| Upload code, tests, reproducible results and required caches | Uploading raw dataset, pretrained checkpoints, virtual environments or files above repository limits |

Practical tips: preserve shared function signatures; use deterministic seed 42 where applicable; keep each script's main execution guarded by `if __name__ == "__main__":`; start with small smoke tests, then run full experiments; document any changed parameters and separate quick results from official results. Avoid duplicate code and hardcoded local absolute paths. Do not suppress failed reads or silently drop rows; investigate and document any data issues. Coordinate with teammates before replacing files.

## 14. GitHub and submission structure

Official required repository structure:

```text
src/          # implementation and runnable scripts
splits/       # train.csv, val.csv, test.csv (final; never change)
tests/        # unit tests
features/     # cached matrices, labels, row manifests, feature dictionary
results/      # CSV tables and figures
notebooks/    # demonstration notebook
report/       # milestone PDF reports
```

Upload only the new/modified files you own into their appropriate existing folders. If committing directly to `main` (as preferred for this handover), confirm team agreement and write permission; check filenames for collisions. Do not overwrite the original README without merging important instructions. Commit with a clear message. Do not upload `data/oxford-iiit-pet/`, `__pycache__/`, `.pytest_cache/`, `.venv/`, downloaded `.pth`/`.pt` files or unnecessary quick runs. **Do not ignore the saved split CSVs.** GitHub ordinary Git has a 100 MiB per-file limit; the browser upload limit is smaller (25 MiB per file). Coordinate required cache transfer using Git LFS or an agreed reproducible alternative if needed. Do not omit required features from the submission merely because they are large. Check actual sizes; never commit a large model checkpoint by mistake.

For browser collaboration: use Add file → Create new file for new source files or Add file → Upload files inside the correct folder; drag folders to preserve their structure. Edit existing files with the pencil only after checking with their owner. Use short descriptive commits, lowercase filenames with underscores and no spaces. If downloading a fresh ZIP, copy the local dataset from the old folder and preserve uncommitted work; GitHub Desktop is an optional alternative. The original README suggests documenting shared large-cache locations in `features/README.md` (e.g., a team Drive link); agree on access and verify that required files remain available.

Official tags: `m1-final`, `m2-final`. Tag the agreed milestone commits only after review.

Each milestone report must be a PDF under `report/` with:

1. Summary (one page with main numbers and finding).
2. Data and splits (dataset, sizes and saved index files).
3. Methods (each extractor, selector, classifier and segmentation model as relevant; settings and justification).
4. Network architectures (block diagrams, input/output sizes, parameter counts, pretrained/frozen/fine-tuned/new layers and heads for all networks used).
5. Protocol (what was fit on which split, seeds, hardware and time budget).
6. Results (every required table/figure plus a paragraph of interpretation each).
7. Discussion (what worked/did not, why, accuracy versus cost and limitations).
8. Individual contributions (who actually did what, supported by files/commits; team of five, marks individual).

A demonstration notebook must reproduce one table in a few minutes. Every team member must be able to explain and modify any part of the code in the oral assessment.

## 15. Next steps — in order

- [x] Full Swin-Tiny TRAIN/VAL run completed: 89.81% VAL accuracy.
- [ ] Read the saved transformer CSV and hardware JSON, record exact full macro-F1 and cost, verify caches/labels/row manifests, add formal tests and report architecture diagram; copy official CSVs and graph to `results/` without rerunning extraction.
- [ ] Verify final handcrafted extraction and figures use 64×64 + median 3×3 and selected descriptor parameters; save final raw TRAIN/VAL matrices and dictionary; rerun tests.
- [ ] Complete/collect BoVW implementation, tests, vocabulary trials and keypoint figures from the responsible member.
- [ ] Verify all TRAIN/VAL row manifests and labels; build ALL in agreed order and merge dictionaries.
- [ ] Recompute final individual/combined 1-NN results on full VAL and perform the full K-NN grid for all feature sets.
- [x] mRMR code, tests and ALL builder added (`src/build_all.py`, `src/run_mrmr.py`); checked on the existing Swin-Tiny + BoVW caches.
- [ ] Run mRMR on the official TRAIN ALL (`python src/build_all.py` then `python src/run_mrmr.py --knn-k K --knn-metric M`), evaluate the required k values on VAL and freeze decisions.
- [ ] Generate any remaining TEST feature caches with fixed extractors and selectors; perform final TEST evaluations only after all decisions are frozen.
- [ ] Complete Table 1.1–1.5, confusion matrices, figures, cost measurements and interpretation.
- [ ] Review the full repository, record dependencies, complete report and demo notebook, verify contributions, and tag `m1-final`.

## References and status notes

- Official course handout: `Project Description_Fall 26.pdf` (CSE480, Fall 2026), Milestones 1 and 2 and Submission sections.
- Existing team conventions carried forward: fixed split counts, seed 42, shared loader, consistent feature vectors/names and no large files in ordinary Git. The original README screenshots (28 November 2026) were reviewed for this update, including split paths, ground rules, existing preprocessing figures, feature dictionary path, mRMR package and browser collaboration rules. The live repository was not inspected; confirm any changes made by teammates since those screenshots.
- Experimental numbers above come from the completed local runs and outputs shared during the work. Unconfirmed items are marked as such. This handover is not a claim that all repository files or every full-run result have already been inspected or uploaded.
