# Milestone 2, section 2: semantic segmentation

Section for the Milestone 2 report. All numbers come from the run of 25 December 2026 (`python src/run_semantic_segmentation.py`, then `--final-test` once). Figures and CSV files are in `results/semantic_segmentation/`.

**Main result:** a U-Net with an ImageNet-pretrained ResNet-34 encoder reaches a **mean IoU of 0.815 on TEST** (0.811 on VAL) and 93.7% pixel accuracy. The pet class reaches an IoU of 0.891. The thin border class is the hardest, with 0.612.

## Data

- Splits of Milestone 1, unchanged: TRAIN 2,944, VAL 736, TEST 3,669 images, read from `splits/*.csv` through `src/data.py`.
- Every pixel has one of three classes: pet (trimap value 1), background (2) or border (3), stored as class 0, 1 and 2.
- Images are resized to 256 × 256 with area interpolation (bilinear if a side has to grow). Masks are resized with **nearest neighbour**, because interpolating class numbers would create labels that do not exist.
- The classes are unbalanced. In TRAIN, 58.6% of the pixels are background, 30.0% pet and 11.3% border.
- 14 trimaps of the dataset contain no pet pixel although the photo shows a pet (5 in TRAIN, 2 in VAL, 7 in TEST, for example `Persian_259`). They were kept, because the brief fixes the data.

## Method

| Setting | Value | How it was set |
|---|---|---|
| Loss | pixel-wise cross-entropy, no class weights | required by the brief |
| Learning rate | **1e-4**, cosine decay to 0 | chosen on VAL from {3e-5, 1e-4, 3e-4, 1e-3} |
| Epochs | **budget 16, weights of epoch 12** | chosen on VAL (budgets 8 and 16, every epoch scored) |
| Optimiser | AdamW, weight decay 1e-4 | fixed |
| Batch size | 16 | fixed (fits the 4 GB GPU) |
| Augmentation, TRAIN only | horizontal flip, zoom-in crop 1.0–1.5×, brightness and contrast ±20% | fixed |
| Seed | 42 | fixed |

The training loop, the evaluation loop, the decoder and the metrics are our own code. Only the ResNet-34 encoder and its weights come from torchvision.

**Metrics.** One pixel confusion matrix is summed over the whole split. For each class, IoU = TP / (TP + FP + FN). Mean IoU is the average over the three classes. Pixel accuracy is the share of correct pixels.

## Network architecture

![Architecture](../results/semantic_segmentation/fig_architecture.png)

- **Input and output:** 3 × 256 × 256 image in, 3 × 256 × 256 class scores out. The class with the highest score is the prediction.
- **Encoder:** ResNet-34 with `ResNet34_Weights.IMAGENET1K_V1`, classification head removed. It shrinks the image to 8 × 8 and learns what is in it. 21,284,672 parameters, all pretrained and all fine-tuned.
- **Decoder:** five blocks. Each one doubles the resolution (nearest neighbour) and applies two 3 × 3 convolutions with batch normalisation and ReLU. The first four blocks also receive the encoder map of the same size through a skip connection, which brings back the fine detail lost by shrinking.
- **Head attached:** a 1 × 1 convolution from 32 channels to the 3 classes. Decoder and head are new, 3,237,091 parameters.
- **Total:** 24,521,763 parameters, 93.6 MB. No layer is frozen.

A U-Net was chosen because the border class is only a few pixels wide, so the network needs the high-resolution skip connections. The pretrained encoder is there because 2,944 training images are few for a network of this size.

## Protocol

- Weights are fitted on TRAIN only. The learning rate, epoch budget and epoch are chosen by VAL mean IoU and written to `decisions.json`.
- The first grid was {1e-4, 3e-4, 1e-3}. Its lowest value won, so 3e-5 was added before TEST was read, to check that the optimum is not outside the grid. It is not.
- TEST was scored once with the frozen model. The script refuses a second run.
- Hardware: NVIDIA Quadro P1000 (4 GB), Intel CPU with 12 logical cores, Windows 10, Python 3.10.11, PyTorch 2.14.0+cu126.
- Total training time of the five trials: 122.7 minutes (without VAL scoring).

## Results

### Table 2.2: settings tried on VAL

| Learning rate | Epoch budget | Best epoch | Mean IoU | Pet IoU | Background IoU | Border IoU | Pixel accuracy | Training time |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3e-5 | 8 | 8 | 0.793 | 0.876 | 0.935 | 0.567 | 92.7% | 20.4 min |
| 1e-4 | 8 | 8 | 0.805 | 0.887 | 0.942 | 0.586 | 93.4% | 20.5 min |
| 3e-4 | 8 | 7 | 0.803 | 0.885 | 0.941 | 0.583 | 93.3% | 20.4 min |
| 1e-3 | 8 | 8 | 0.779 | 0.862 | 0.927 | 0.548 | 92.2% | 20.4 min |
| **1e-4** | **16** | **12** | **0.811** | **0.893** | **0.944** | **0.597** | **93.7%** | **40.9 min** |

Source: `table_2_2_val_trials.csv`.

![VAL mean IoU against each setting](../results/semantic_segmentation/fig_val_vs_settings.png)

*Interpretation:* the best learning rate is in the middle of the grid. 3e-5 learns too slowly for 8 epochs, and 1e-3 is too large for pretrained weights and starts from a worse point after the first epoch (0.702 against 0.764 for 1e-4). 1e-4 and 3e-4 differ by only 0.002, which is too small to call one better from a single seed. Doubling the epochs doubles the training time and gains 0.007.

### Table 2.2: chosen model on VAL and TEST

| Split | Mean IoU | Pet IoU | Background IoU | Border IoU | Pixel accuracy |
|---|---:|---:|---:|---:|---:|
| VAL | 0.811 | 0.893 | 0.944 | 0.597 | 93.7% |
| **TEST** | **0.815** | **0.891** | **0.942** | **0.612** | **93.7%** |

| Cost | Value |
|---|---|
| Training time | 40.9 min on the GPU |
| Inference time, batch size 1 | 34.7 ms per image on the GPU, 237 ms on the CPU |
| Size | 24.5 M parameters, 93.6 MB |

Source: `table_2_2_test.csv`. Inference time is the median from a 256 × 256 image in memory to its class map, without reading the file.

*Interpretation:* TEST and VAL agree within 0.004, so choosing the settings on VAL did not overfit it. Pet and background are segmented well. The border is much lower because it is a thin band: a shift of one or two pixels changes little for a large pet but a large part of the band. If pet and border are merged into one foreground class, the TEST IoU is 0.920. That is the number to compare with if the Mask R-CNN targets merge the border.

### Training and validation curves

![Curves](../results/semantic_segmentation/fig_training_curves.png)

*Interpretation:* VAL is better than TRAIN in the first epochs because the TRAIN scores are measured on augmented images while the weights are still changing. In the 16-epoch run the VAL mean IoU is flat from epoch 12 (0.810 to 0.811) while TRAIN keeps rising to about 0.84. This is mild overfitting, and more epochs would probably not help.

### Confusion matrices

![Confusion](../results/semantic_segmentation/fig_confusion.png)

*Interpretation:* pet and background are almost never confused with each other (0.8% of the TEST pet pixels are called background, 0.7% the other way round). About 90% of the wrong TEST pixels involve the border class, on one side or the other. 73.4% of the true border pixels are found.

### Predictions next to ground truth

![Random](../results/semantic_segmentation/fig_predictions_random.png)

*Interpretation:* for six randomly drawn TEST images the errors are mostly thin lines along the outline. Larger errors appear at tails, paws and legs, and where the ground truth marks a wide uncertain region as border (`havanese_34`).

![Worst](../results/semantic_segmentation/fig_predictions_worst.png)

*Interpretation:* these are the six TEST images with the lowest pet IoU, and in all six the label is at fault, not the model. Five trimaps contain no pet at all, and in `Maine_Coon_268` pet and background are swapped. Leaving out the seven TEST images without pet pixels would raise the mean IoU only from 0.815 to 0.817. The official number keeps every image.

## Discussion

- **What worked:** the pretrained encoder gives a VAL mean IoU of 0.76 after one epoch at the chosen learning rate. The median pet IoU per TEST image is 0.90, and only 34 of 3,669 images are below 0.5.
- **What did not:** the border class. Class weights or a boundary loss might help, but the brief asks for plain cross-entropy.
- **Limitations:** one seed, so differences of a few thousandths between settings are not reliable. Resizing to 256 × 256 changes the aspect ratio and removes detail. Some labels are wrong.

## For the instance segmentation comparison

The brief asks to compare the Mask R-CNN pet IoU with this model on the same TEST images. Two files are ready for it:

- `test_predictions_256.npz`: arrays `names` and `masks` (3,669 × 256 × 256, 0 pet, 1 background, 2 border), in the order of `splits/test.csv`.
- `test_pet_iou_per_image.csv`: the pet IoU of every TEST image (border not merged). `seg_metrics.class_iou_per_image` computes the same measure for other masks.
