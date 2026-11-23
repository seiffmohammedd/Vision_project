Image recognition project

We're building and comparing image-recognition pipelines on the **Oxford-IIIT Pet** dataset (7,349 colour photos of 37 cat and dog breeds).

- **Milestone 1:** turn each photo into numbers using three different methods (handcrafted descriptors, a frozen transformer, bag of visual words), pick the useful ones with mRMR, and classify with our own 1-NN and K-NN.
- **Milestone 2:** fine-tune three image classifiers, then train semantic and instance segmentation models.

---

## Where we are (updated 23 Nov 2026)

### Done
| Part | Files | Notes |
|---|---|---|
| Fixed data split | `splits/train.csv`, `val.csv`, `test.csv`, `src/make_splits.py` | TRAIN 2,944 / VAL 736 / TEST 3,669. Same share of every breed in each, seed 42. **Never regenerate it.** |
| Loading images | `src/data.py` | Everyone loads images through this file. |
| Preprocessing, written from scratch | `src/preprocess.py` | Mean, Gaussian and median filters, histogram equalisation, contrast stretching, intensity normalisation, resize. |
| Preprocessing experiment (Table 1.1) | `src/run_table_1_1.py`, `results/table_1_1.csv`, `results/fig_preprocessing_val_acc.png` | HOG features + 1-NN, checked on VAL only. |
| Before/after figures | `src/make_preprocessing_figures.py`, `results/fig_pre_*.png` | Example images and histograms before and after each step. |
| HOG and pooled HOG, from scratch | `src/hog.py` | Matches the reference library (1e-4) in the tests. |
| 1-NN and K-NN, from scratch | `src/knn.py` | NumPy only. Standardiser, Euclidean and cosine distance, nearest-neighbour tie-break, grid search. |
| Metrics | `src/metrics.py` | Accuracy, confusion matrix, macro-F1. |
| Tests | `tests/` | Run with `py -3.12 -m pytest tests`. |

### What we found so far (Table 1.1: HOG + 1-NN, VAL accuracy)
The baseline (128 x 128, no extra step) gets 6.79 %. All 12 settings land between 6.3 % and 8.2 %. With only 736 VAL images the noise is about 1 percentage point, so no filter or contrast step clearly helps. The best were **resize to 64 x 64 (8.15 %)** and median 5 x 5 (8.02 %, but 4x slower).

**Our default preprocessing for now: resize to 64 x 64, nothing else.** It's provisional, because we only tested it with HOG. We'll rerun the table once all the handcrafted descriptors exist.

You'll see "Corrupt JPEG data" warnings when scripts run. Ignore them: two images in the dataset have slightly damaged data, and OpenCV still reads them fine.

### Not done yet
Colour statistics, LBP, GLCM, transformer features, bag of visual words, feature matrices and the feature dictionary, mRMR, Tables 1.2 to 1.5, the Milestone 1 report, the demo notebook, and all of Milestone 2.

---

## What's in the repo ( Till now )
```
src/          all the code
tests/        unit tests (one file per module)
splits/       train.csv, val.csv, test.csv (final, don't touch)
results/      tables (CSV) and figures (PNG)
report/       report notes and the final PDFs
**(data/)** ------>         the raw dataset. NOT on GitHub, everyone downloads their own
```

## Getting it running on your PC (Windows)
1. **Install Python 3.12.** Get the Python Install Manager, open Command Prompt, run `py install 3.12`, then check with `py -3.12 --version`.
2. **Download the code.** On GitHub click **Code, Download ZIP** and extract it. Heads up: the ZIP puts a folder inside a folder with the same name. **The project folder is the inner one**, the one that has `src`, `splits` and `tests` in it.
3. **Download the dataset** (images and annotations) from https://www.robots.ox.ac.uk/~vgg/data/pets/ and put it here:
   ```
   <project folder>\data\oxford-iiit-pet\images\Abyssinian_1.jpg ...   (7,390 files)
   <project folder>\data\oxford-iiit-pet\annotations\trainval.txt, test.txt, trimaps\
   ```
   Check that the .jpg files sit directly inside `images`, not inside another `images` folder. Extracting often adds an extra level, and then nothing works.
4. **Open Command Prompt in the project folder.** Open the folder in File Explorer, click the address bar, type `cmd`, press Enter.
5. **Install the packages.** This is enough for Milestone 1; the deep-learning ones come later.
   ```
   py -3.12 -m pip install numpy pandas matplotlib opencv-python scikit-image scipy pytest
   ```
6. **Check it works:** `py -3.12 -m pytest tests` should pass.

On Mac or Linux, use `python3` instead of `py -3.12`.

## Running things
Always run from the project folder.
```
py -3.12 src/run_table_1_1.py --limit 300     # quick test, about a minute
py -3.12 src/run_table_1_1.py                 # full Table 1.1, about 6 minutes
py -3.12 src/make_preprocessing_figures.py    # the before/after figures
py -3.12 -m pytest tests                      # all the tests
```
Don't click inside the black window while a script is running, because that pauses it (the title bar says "Select"). Press Esc to un-pause.

## Using our code
```python
import sys; sys.path.insert(0, 'src')
import data, preprocess as pp, hog, knn, metrics

df = data.load_split('train')                  # image_name, label (0-36), species, breed
img = data.read_rgb(df.image_name[0])          # RGB uint8 image
img = pp.preprocess(img, size=64)              # our default preprocessing
v = hog.hog(img, cell=8, block=2, nbins=9)     # a 1-D feature vector

sc = knn.Standardizer().fit(X_train)           # statistics from TRAIN only
rows, best = knn.grid_search(sc.transform(X_train), y_train, sc.transform(X_val), y_val)
```

## Ground rules (these affect our marks, so please stick to them)
1. **TRAIN / VAL / TEST.** Fit everything (scaling, vocabularies, mRMR, classifiers) on TRAIN only. Pick every setting on VAL. **TEST is used once, for the final chosen setting, and never to decide anything.**
2. **Never change `splits/`.** Everyone uses the same split, always through `src/data.py`.
3. **"From scratch" means from scratch.** HOG, LBP, GLCM, colour statistics, filters and K-NN are our own code: no `skimage.feature.hog`, no scikit-learn neighbours. Libraries are fine only where the brief allows them (reading files, resizing, convolution, histogram counting, colour conversion, SIFT, k-means, mRMR). Using a library inside a **test** to compare against is fine.
4. **Seed 42** everywhere. Note the hardware and the time per image for each method, because the cost table needs it.
5. **Everyone has to be able to explain any file in the oral exam.** Read each other's code, and keep it simple and clear rather than clever.

---

## What's next (Milestone 1)
Owners are blank on purpose. Write names next to each item once you've agreed.

**1. Colour and texture descriptors (Families A and B).** Owner: ___
Each one is its own function: image in, 1-D `float32` vector out. Each also needs a matching `*_names()` function (one name per column, for the feature dictionary), a test file in `tests/`, and its settings chosen and justified on VAL. Use `src/hog.py` as the template.
- *Colour:* mean, standard deviation, skewness and kurtosis for each RGB and HSV channel, a histogram per RGB channel, and a hue histogram. Choose the number of bins.
- *Texture:* uniform LBP histograms on the whole image and on a grid of cells (choose radius, neighbours and grid), plus GLCM statistics (contrast, homogeneity, energy, correlation, entropy; choose distances and angles).

**2. Frozen transformer features.** Owner: ___
One ImageNet-pretrained ViT (Swin-Tiny, ViT-B/16 or DeiT-S from timm). Resize to 224 x 224, apply the ImageNet normalisation, drop the classification layer, take one vector per image, and save them to disk once. Write down which network and weights you used. Needs `pip install torch torchvision timm`.

**3. Bag of visual words.** Owner: ___
SIFT keypoints with OpenCV, at most 200 descriptors per TRAIN image for the k-means vocabulary, vocabulary size picked on VAL from {100, 200, 500}, then L1-normalised word histograms.

**4. Feature matrices and the feature dictionary.** Owner: whoever makes each method
For each method, and for ALL (the three joined together), save `.npy` matrices for TRAIN, VAL and TEST plus the labels, in the same row order as `splits/*.csv`. Write `features/feature_dictionary.json` with, for every column: index, name, method, how it's computed, preprocessing used, and resolution. Record the extraction time per image.
**Careful with size:** GitHub rejects files over 100 MB, and the full HOG matrix is about 240 MB. Use smaller settings, `float16` or compression, and agree on how to share the big files (for example a Drive link listed in `features/README.md`).

**5. Rerun Table 1.1 with all the handcrafted features,** then confirm or change the preprocessing choice. Owner: ___

**6. mRMR and the K-NN grid.** Owner: ___
K in {3, 5, 9, 15} and distance in {Euclidean, cosine} for each feature set on VAL. mRMR on ALL with k in {20, 50, 100}, using the `mrmr_selection` package (write down the version and the measures it uses). Then Tables 1.2 to 1.5 and all the required figures.

**7. Report and demo notebook.** Everyone
One PDF per milestone with the sections the brief asks for, including who did what. The notebook has to reproduce one table in a few minutes. Tag the final commit `m1-final`.

After Milestone 1 comes Milestone 2 (three fine-tuned classifiers, a hyper-parameter search, semantic and instance segmentation). We'll plan that once Milestone 1 is handed in.

## Working together on GitHub (in the browser)
- **Don't edit the same file at the same time.** One owner per file, and say in the group chat what you're working on.
- **Add a new file:** **Add file, Create new file**. Type `src/yourfile.py` as the name (the `/` makes the folder), paste the code, and click **Commit changes**.
- **Upload files or a folder:** **Add file, Upload files**, then drag the whole folder (for example `results`) onto the page. Dragging the folder keeps its structure, but the "choose your files" button doesn't.
- **Change an existing file:** open it, click the pencil, edit, commit. Write a short message about what you changed.
- **Get everyone's latest work:** download the ZIP again. Your big `data` folder isn't in it, so copy `data` over from your old folder. If that gets annoying, install GitHub Desktop (free), which does the syncing for you.
- **Never upload** the dataset, the `data/` folder, or any file over 100 MB.
- Keep file names simple: lower case, underscores, no spaces.

## Common problems
- *"File not found" for an image:* there's an extra `images` folder inside `data\oxford-iiit-pet\images`. Move the files up one level.
- *"Corrupt JPEG data" lines:* ignore them.
- *`python` or `pip` not recognised:* use `py -3.12` and `py -3.12 -m pip`.
- *A script stopped printing:* you clicked inside the black window. Press Esc.
