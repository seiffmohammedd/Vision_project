# CSE480 Machine Vision, Milestone 1 report (draft)

This draft follows the section list in the project description. All numbers come from the official run of 10 December 2026 (`python src/run_milestone1.py`, then `--final-test` once) and the CSV each one comes from is named. The team should review the wording, insert the figures listed in section 6, write section 8 and export the result to `report/Milestone1_Report.pdf`. The existing `report/Milestone1_Preprocessing_Section.docx` covers the preprocessing part of section 3.

## 1. Summary (one page)

- Dataset: Oxford-IIIT Pet, 37 breeds, TRAIN 2,944 / VAL 736 / TEST 3,669 images. Every choice was made on VAL, and TEST was evaluated once.
- **Best feature set: frozen Swin-Tiny**, with K-NN (cosine, K = 9) at **91.71% VAL and 90.41% TEST** accuracy (macro-F1 0.902 on TEST). 1-NN gives 89.81% VAL and 87.41% TEST.
- All handcrafted descriptors together reach 13.86% VAL and 8.72% TEST (K-NN, cosine, K = 5). The best single handcrafted descriptor is colour on VAL (13.45%) and HOG on TEST (7.85%). BoVW reaches 11.01% VAL and 8.20% TEST. Chance is 2.7%.
- ALL (3,198 columns) is worse than Swin-Tiny alone (81.28% TEST), because thousands of weak handcrafted dimensions dilute the distance. **mRMR on ALL keeps only Swin-Tiny columns.** k = 50, chosen on VAL, gives 89.54% VAL and 86.37% TEST, beating full ALL with 1.6% of its columns.
- Cosine distance beats Euclidean for every feature set.
- Cost: Swin-Tiny takes 120.8 ms per image on CPU against 17.0 ms for all handcrafted features (about 7×), for about 10× the TEST accuracy. K-NN prediction takes under 0.3 ms per image.
- **Main finding:** learned transformer features dominate. Handcrafted VAL scores are inflated by near-duplicate photos (adjacent image numbers) shared between TRAIN and VAL, and the effect disappears on the official TEST set.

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
- Hardware and timing scope: Windows 10, Intel CPU (Family 6 Model 158, 12 logical cores), Python 3.10.11, NumPy 2.2.6, PyTorch 2.14.1+cpu, no GPU, for the official run. Timings use batch 1, a single process and `time.perf_counter`, and exclude image decoding and model loading unless stated (BoVW includes image loading). Each `extraction_cost.json` / metadata JSON records its own hardware.

## 6. Results (one interpretation paragraph after each)
### Table 1.1: preprocessing (all handcrafted features, Euclidean 1-NN, VAL)
Copy from README section 5 / `results/preprocessing_all/full/table_1_1_all.csv`. Figures: `results/fig_pre_filters.png`, `fig_pre_contrast.png`, `fig_pre_resize.png`, `results/preprocessing_all/full/fig_preprocessing_all.png`.

*Interpretation:* at 128 × 128, smoothing (mean 5 × 5, median 5 × 5) helps a little and contrast or normalisation changes do not. Reducing the resolution helps most (8.83% → 11.55% from 128 to 64), because the full HOG shrinks from 8,666 to 2,330 total columns and the remaining features are less noisy. A 3 × 3 median at 64 × 64 adds a further 0.8 points (12.36%). All differences are a few images out of 736, so the choice is made by VAL accuracy, not by appearance, as the brief requires.

### Table 1.2: feature sets
| Feature set | Features | 1-NN VAL | K-NN VAL | 1-NN TEST | K-NN TEST (F1) | K-NN setting |
|---|---:|---:|---:|---:|---:|---|
| Colour | 56 | 12.77% | 13.45% | 5.45% | 5.70% (0.057) | cosine, 5 |
| LBP | 306 | 8.56% | 10.46% | 5.89% | 7.28% (0.066) | cosine, 9 |
| GLCM | 60 | 7.07% | 8.56% | 4.72% | 5.40% (0.052) | cosine, 15 |
| HOG | 1,764 | 7.88% | 11.96% | 6.19% | 7.85% (0.078) | cosine, 3 |
| Pooled HOG | 144 | 8.02% | 9.38% | 4.72% | 6.43% (0.063) | cosine, 15 |
| All handcrafted | 2,330 | 12.36% | 13.86% | 6.43% | 8.72% (0.086) | cosine, 5 |
| Swin-Tiny | 768 | 89.81% | 91.71% | 87.41% | 90.41% (0.902) | cosine, 9 |
| BoVW | 100 | 7.88% | 11.01% | 5.94% | 8.20% (0.078) | cosine, 9 |
| ALL | 3,198 | 73.37% | 85.19% | 70.56% | 81.28% (0.807) | cosine, 15 |

Source: `results/knn/table_1_2_feature_sets.csv` (VAL macro-F1 is there too). Confusion matrices: `results/knn/fig_confusion_{val,test}.png`.

*Interpretation:* the frozen transformer is about ten times better than any handcrafted or BoVW representation, and its errors concentrate on visually similar breeds. Its most frequent TEST confusions are American pit bull terrier → Staffordshire bull terrier (28), Bengal → Egyptian Mau (26), Abyssinian → Bengal (20) and Ragdoll → Birman (19), out of 352 errors (`confusion_test_backbone_swin_tiny.csv`). The handcrafted sets lose 25–60% of their VAL accuracy on TEST, while Swin-Tiny loses about 1 point. `src/check_val_test_gap.py` explains this. 99.2% of VAL images have a same-breed TRAIN image within three image numbers (often the same pet or photo series), against 10.8% of TEST images. 30% of the correct handcrafted 1-NN VAL predictions are such adjacent-number matches, against 1% on TEST, and without them handcrafted 1-NN VAL accuracy would be 8.7%, close to TEST. ALL is worse than Swin-Tiny alone because the 2,330 handcrafted columns, standardised to the same variance, dominate the distance.

### Table 1.3: K-NN grid (VAL accuracy %)
| Feature set | Euc 3 | Euc 5 | Euc 9 | Euc 15 | Cos 3 | Cos 5 | Cos 9 | Cos 15 | Chosen | TEST |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Colour | 13.18 | 13.32 | 10.46 | 11.68 | 13.32 | 13.45 | 12.23 | 11.55 | cos 5 | 5.70 |
| LBP | 8.97 | 9.38 | 8.56 | 8.83 | 8.97 | 9.78 | 10.46 | 10.19 | cos 9 | 7.28 |
| GLCM | 7.07 | 6.39 | 7.07 | 6.25 | 6.66 | 6.52 | 7.20 | 8.56 | cos 15 | 5.40 |
| HOG | 8.15 | 7.61 | 7.34 | 7.20 | 11.96 | 11.01 | 10.60 | 11.14 | cos 3 | 7.85 |
| Pooled HOG | 7.88 | 7.74 | 6.25 | 7.34 | 8.70 | 8.42 | 8.15 | 9.38 | cos 15 | 6.43 |
| All handcrafted | 12.64 | 11.41 | 11.28 | 11.68 | 13.32 | 13.86 | 12.91 | 13.45 | cos 5 | 8.72 |
| Swin-Tiny | 89.81 | 89.13 | 88.32 | 88.72 | 90.49 | 91.17 | 91.71 | 91.71 | cos 9 | 90.41 |
| BoVW | 8.15 | 7.20 | 7.07 | 7.88 | 9.78 | 9.51 | 11.01 | 10.33 | cos 9 | 8.20 |
| ALL | 77.31 | 78.67 | 78.53 | 78.26 | 80.03 | 82.20 | 83.42 | 85.19 | cos 15 | 81.28 |

Source: `results/knn/table_1_3_knn_grid_val.csv`, `table_1_3_chosen_test.csv`. Figure: `results/knn/fig_val_acc_vs_k.png`.

*Interpretation:* cosine wins for every set. After standardisation, cosine compares which features are high or low relative to each other and ignores the vector's overall length. That length mostly reflects contrast and brightness (colour, HOG), the number of keypoints (BoVW) or activation scale (Swin-Tiny), none of which identify the breed. ALL gains the most (+6.5 points over its best Euclidean setting). Among single descriptors, HOG gains the most (+3.8 points), because its 1,764 block-normalised values form long vectors in which a few strong edges dominate the Euclidean length. Larger K helps the noisier sets (GLCM, Pooled HOG, ALL), where single neighbours are unreliable and averaging over more votes reduces variance. Swin-Tiny is flat in K, because its neighbourhoods are already clean.

### Table 1.4: mRMR on ALL (K-NN cosine, K = 15 from Table 1.3)
| k | VAL acc | TEST acc | TEST F1 | Selection time | Handcrafted / Swin-Tiny / BoVW |
|---:|---:|---:|---:|---:|---|
| 20 | 84.24% | 81.14% | 0.804 | 24.9 s | 0 / 20 / 0 |
| **50** | **89.54%** | 86.37% | 0.858 | 40.5 s | 0 / 50 / 0 |
| 100 | 89.13% | 88.31% | 0.880 | 81.2 s | 0 / 100 / 0 |
| all 3,198 | 85.19% | 81.28% | 0.807 | n/a | 2,330 / 768 / 100 |

Package: `mrmr-selection` 0.2.8, F-statistic relevance, mean absolute Pearson correlation redundancy, combined as a ratio. Source: `results/mrmr/table_1_4_mrmr.csv`. Figures: `results/mrmr/fig_mrmr_val_acc_vs_k.png`, `fig_mrmr_selected_per_descriptor.png`.

*Interpretation:* every selected feature is a Swin-Tiny activation, because their F-statistics are far larger than those of any handcrafted or BoVW column, so the relevance term decides. Selecting 50 columns removes the handcrafted dimensions that dilute the distance and beats full ALL by 4.4 points on VAL and 5.1 on TEST, at 1.6% of the memory. k = 100 is slightly better on TEST, but k was chosen on VAL (k = 50), and that choice is kept. Selection time grows roughly linearly with k.

### Table 1.5: cost
| Item | Extraction ms/image | Memory | Other |
|---|---:|---:|---|
| Handcrafted (all) | 16.95 | 65.3 MB matrices | resize + median 3.2 ms; colour 6.9, LBP 8.3, GLCM 5.5, HOG 4.5, pooled HOG 4.7 (each incl. preprocessing) |
| Swin-Tiny | 120.8 (CPU, batch 1) | 21.6 MB matrices; 105.2 MB model | 27.5 M parameters |
| BoVW (V = 100) | 27.4 | 2.8 MB | vocabulary fit 6.3 s |
| mRMR k = 20 / 50 / 100 | n/a | 0.6 / 1.4 / 2.8 MB | 24.9 / 40.5 / 81.2 s |
| K-NN | n/a | n/a | 0.07–0.29 ms per query, nearly independent of K |

Hardware: Windows 10, Intel CPU (12 logical cores), Python 3.10, PyTorch 2.14.1+cpu. The Swin-Tiny TRAIN/VAL extraction (230.5 ms per image) and BoVW ran on different machines. Source: `results/table_1_5_cost.csv`. Figure: `results/fig_accuracy_vs_cost_m1.png`.

*Interpretation:* extraction dominates the cost, since K-NN prediction is two to three orders of magnitude cheaper. Swin-Tiny is the most expensive extractor but has by far the best accuracy per millisecond. mRMR adds a one-off TRAIN cost of under 1.5 minutes and makes prediction cheaper.

### Required figures
`results/fig_pre_*.png`; `results/preprocessing_all/full/fig_preprocessing_all.png`; `results/figures/fig_descriptors_by_breed.png`; `results/knn/fig_val_acc_vs_k.png`; `results/mrmr/fig_mrmr_val_acc_vs_k.png`; `results/knn/fig_confusion_{val,test}.png`; `results/figures/fig_hog_lbp_keypoints.png`, `results/figures/bovw_keypoints.png`; `results/fig_accuracy_vs_cost_m1.png`.

## 7. Discussion
What worked: frozen Swin-Tiny features with a cosine K-NN (90.4% TEST without any training), and mRMR as a way to discard weak dimensions from ALL. What did not: handcrafted descriptors and BoVW stay below 9% on TEST. Global colour and texture statistics at 64 × 64 cannot separate 37 breeds whose differences are in shape and fine detail, against varied backgrounds. Concatenating everything (ALL) hurt, because unweighted K-NN gives every standardised column the same say.

Accuracy against cost: the best accuracy per millisecond is Swin-Tiny. Handcrafted features are 7× cheaper but about 10× less accurate.

Limitations: one fixed split, and a VAL set that shares near-duplicate photo series with TRAIN, so VAL overestimates generalisation for weak features (see Table 1.2). CPU timings measured on more than one machine. Handcrafted descriptors computed at 64 × 64 on the whole image, background included. A greyscale SIFT vocabulary that ignores colour.

## 8. Individual contributions
One row per member: files and commits.
