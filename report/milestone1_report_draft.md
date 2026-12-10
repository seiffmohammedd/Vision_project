# CSE480 Machine Vision, Milestone 1 report (draft)

This draft follows the section list in the project description. Text that only depends on the code and the settings is filled in. Every number marked **[from …]** must be copied from the named CSV after `python src/run_milestone1.py` (VAL stage) and `python src/run_milestone1.py --final-test` (TEST stage) have been run. Export the finished report to `report/Milestone1_Report.pdf`. The existing `report/Milestone1_Preprocessing_Section.docx` covers the preprocessing part of section 3.

## 1. Summary (one page)

- Dataset: Oxford-IIIT Pet, 37 breeds, TRAIN 2,944 / VAL 736 / TEST 3,669 images.
- Best feature set on VAL: **[from results/knn/table_1_2_feature_sets.csv]**. So far, frozen Swin-Tiny reaches 89.81 % 1-NN and 91.71 % K-NN (cosine, K = 9) on VAL, against 12.36 % 1-NN for all handcrafted features.
- TEST accuracy of the chosen K-NN for each feature set: **[from results/knn/table_1_3_chosen_test.csv]**.
- mRMR on ALL: chosen k = **[from results/mrmr/mrmr_metadata.json]**, VAL / TEST accuracy **[from results/mrmr/table_1_4_mrmr.csv]**.
- Main finding (fill in once the official numbers exist). Expected: learned transformer features dominate handcrafted descriptors by about 75 points at a cost of about 25× more extraction time per image, and mRMR keeps almost only Swin-Tiny columns.

## 2. Data and splits

- The official `trainval` list was split into TRAIN (80 %) and VAL (20 %), stratified by breed with seed 42 (`src/make_splits.py`). The official `test` list is TEST, unchanged.
- Index files: `splits/train.csv`, `splits/val.csv` and `splits/test.csv` (columns `image_name, label, species, breed`). Every script reads images through `src/data.py` in this row order. Every cache stores `rows_<split>.csv` and `labels_<split>.npy`, and `build_all.py` and `run_knn_tables.py` refuse to run if the order or the labels differ from the split file.

| Split | Images | Used for |
|---|---:|---|
| TRAIN | 2,944 | fitting scalers, the BoVW vocabulary and mRMR; K-NN reference set |
| VAL | 736 | every choice: preprocessing, descriptor parameters, vocabulary size, K, distance, k |
| TEST | 3,669 | one final evaluation after all choices were frozen |

## 3. Methods

### 3.1 Preprocessing (Table 1.1)
Own implementations in `src/preprocess.py`: mean, Gaussian and median filters (kernels built by hand, `cv2.filter2D` only for the convolution, the median uses our own sliding-window code), histogram equalisation and contrast stretching (our own 256-bin histogram and CDF on the HSV V channel), per-image intensity normalisation (target mean 128, std 64 on V), and resizing to 128, 96 or 64 pixels. One change at a time with all handcrafted features and Euclidean 1-NN. **Chosen: 64 × 64 + median 3 × 3**, by VAL accuracy (12.36 % against 11.55 % for resizing only). See README section 5 for the full tables.

### 3.2 Method 1, handcrafted descriptors (2,330 features)
| Descriptor | Settings (chosen on VAL) | Dim | Columns |
|---|---|---:|---|
| Colour | mean, std, skewness, kurtosis of R, G, B, H, S, V; 8-bin R, G, B and hue histograms (L1) | 56 | 0–55 |
| Uniform LBP | R = 1, P = 16, bilinear sampling; global + 4 × 4 grid; 18 bins each (L1) | 306 | 56–361 |
| GLCM | 16 grey levels; d = 1, 2, 3; 0°, 45°, 90°, 135°; contrast, homogeneity, energy, correlation, entropy | 60 | 362–421 |
| HOG | 8 × 8 cells, 2 × 2-cell blocks (stride 1), 9 unsigned bins, L2-Hys | 1,764 | 422–2185 |
| Pooled HOG | cell histograms summed over a 4 × 4 grid, L2 per region | 144 | 2186–2329 |

### 3.3 Method 2, frozen transformer
torchvision `swin_t` with `Swin_T_Weights.IMAGENET1K_V1`. RGB → bicubic 224 × 224 → ImageNet normalisation → backbone → 768-d pooled vector. The head is replaced by `nn.Identity`, every parameter is frozen and the model is in eval mode. No training.

### 3.4 Method 3, bag of visual words
OpenCV SIFT on 224 × 224 greyscale images. MiniBatchKMeans (seed 42) fitted on at most 200 random descriptors per TRAIN image. Vocabulary size chosen on VAL from {100, 200, 500} with 1-NN: **V = 100** (7.88 % against 5.57 % and 6.25 %). Hard assignment to the nearest word, L1-normalised histogram.

### 3.5 Feature matrices and dictionary
Raw float32 matrices per method and for ALL (handcrafted → Swin-Tiny → BoVW, 3,198 columns) in `features/<method>/<method>_<split>.npy` with labels and row manifests. Extraction time per image is recorded in `features/handcrafted/extraction_cost.json`, `features/transformer/extraction_cost.json` and `results/bovw_metadata.json`.

**JSON schema of `features/feature_dictionary.json`:** a list with one object per ALL column, in column order.

| Key | Type | Meaning |
|---|---|---|
| `index` | int | column in ALL (0-based) |
| `name` | str | unique name, e.g. `R_mean`, `LBP_cell_0_3_bin_5`, `GLCM_d2_a45_entropy`, `hog_block0_0_cell01_ori4`, `swin_t_017`, `bovw_word_042` |
| `method` | str | `Handcrafted`, `Frozen Transformer` or `BoVW` |
| `descriptor` | str | Colour, LBP, GLCM, HOG, Pooled HOG, Swin-Tiny, SIFT-BoVW |
| `calculation` | str | how the value is computed |
| `preprocessing` | str | preprocessing before extraction |
| `resolution` | [int, int] | input size of the extractor |
| `method_index` | int | column inside the method's own matrix |
| `source` | str | cache folder it came from |
| others | | method-specific: `parameters`, `weights`, `vocabulary_size`, `seed` |

### 3.6 mRMR
`mrmr-selection` 0.2.8, `mrmr_classif`. Relevance is the ANOVA F-statistic. Redundancy is the mean absolute Pearson correlation with the features already selected. They are combined as a **ratio** (FCQ). The selector is fitted on TRAIN only and applied to ALL with k ∈ {20, 50, 100}, chosen on VAL. The classifier receives the original values of the selected columns, standardised with TRAIN statistics.

### 3.7 Nearest-neighbour classifiers
`src/knn.py`, NumPy only. Features are z-scored with TRAIN statistics. Distances are computed by matrix products in chunks of 512 query images, with no loop over pairs. 1-NN uses Euclidean distance. K-NN uses a uniform majority vote, and ties go to the class of the nearest tied neighbour. The grid is K ∈ {3, 5, 9, 15} × {Euclidean, cosine}, run separately per feature set and chosen on VAL (ties: Euclidean, then the smaller K).

## 4. Network architectures
**Frozen Swin-Tiny** (block diagram to draw): input 224 × 224 × 3 → patch partition 4 × 4 + linear embedding (56 × 56 × 96) → stage 1: 2 Swin blocks (56 × 56 × 96) → patch merging → stage 2: 2 blocks (28 × 28 × 192) → patch merging → stage 3: 6 blocks (14 × 14 × 384) → patch merging → stage 4: 2 blocks (7 × 7 × 768) → LayerNorm → global average pool → **768-d output**. Parameters: 27,519,354 in the backbone without the head (105.2 MB float32). The removed ImageNet head (768 → 1000) has 769,000. Every layer is pretrained and frozen. No layer is fine-tuned, and no head was attached (the features go to K-NN).

## 5. Protocol
- Fitted on TRAIN only: the standardisation of each feature set, the BoVW vocabulary and mRMR. Nothing is fitted on VAL or TEST.
- Chosen on VAL only: preprocessing, descriptor parameters, V, K and distance per feature set, and k for mRMR. The choices are written to `results/knn/knn_decisions.json` and `results/mrmr/mrmr_metadata.json` before TEST is read.
- TEST is extracted with fixed, label-independent extractors and scored once (`--final-test`).
- Seed 42 for the splits, the k-means vocabulary and descriptor subsampling. Every other step is deterministic.
- Hardware and timing scope: **[from the `hardware` fields of the JSON files above and results/table_1_5_cost.csv]**.

## 6. Results (one interpretation paragraph after each)
- Table 1.1: `results/preprocessing_all/full/table_1_1_all.csv`, figures `results/fig_pre_*.png`, `results/preprocessing_all/full/fig_preprocessing_all.png`
- Table 1.2: `results/knn/table_1_2_feature_sets.csv`, confusion matrices `results/knn/fig_confusion_{val,test}.png`
- Table 1.3: `results/knn/table_1_3_knn_grid_val.csv`, `results/knn/table_1_3_chosen_test.csv`, figure `results/knn/fig_val_acc_vs_k.png`
- Table 1.4: `results/mrmr/table_1_4_mrmr.csv`, figures `results/mrmr/fig_mrmr_val_acc_vs_k.png`, `results/mrmr/fig_mrmr_selected_per_descriptor.png`
- Table 1.5: `results/table_1_5_cost.csv`, figure `results/fig_accuracy_vs_cost_m1.png`
- Descriptor figures: `results/figures/fig_descriptors_by_breed.png`, `results/figures/fig_hog_lbp_keypoints.png`, `results/figures/bovw_keypoints.png`

Points to discuss: which distance suits which set (so far cosine helps Swin-Tiny and BoVW, which suggests the direction of the vector matters more than its length for activations and for L1 histograms), why ALL is not automatically better than Swin-Tiny (thousands of weak handcrafted dimensions dilute the Euclidean distance), and why mRMR selects only Swin-Tiny columns (much larger F-statistics).

## 7. Discussion
What worked, what did not and why. Accuracy against cost. Limitations: one fixed split, CPU timings, handcrafted descriptors at 64 × 64, and a SIFT vocabulary that ignores colour.

## 8. Individual contributions
One row per member: files and commits.
