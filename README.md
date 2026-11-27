# Plant Disease Lab: closing the lab-to-field gap

Reproduces a **GoogLeNet baseline** in the spirit of Mohanty et al. (2016), *Using Deep Learning for
Image-Based Plant Disease Detection*, and compares it with an **improved EfficientNet-B0** model.
Both are evaluated on:

1. the held-out **PlantVillage** test split (lab-style images), and
2. **PlantDoc** (real-field images) as an external test set, restricted to classes shared with PlantVillage.

## Limitation addressed
Mohanty et al. report ~99% accuracy on PlantVillage but note that accuracy drops sharply (to roughly 30–50%)
on images taken under conditions different from the training set. PlantVillage photos show a single leaf on
a uniform background under controlled light; field photos have clutter, varied lighting, scale and pose.
The improved model targets this domain gap with a stronger backbone, strong augmentation (random resized
crops, rotation, colour jitter, blur, random erasing), label smoothing and head dropout.

| | Baseline | Improved |
|---|---|---|
| Model | GoogLeNet (ImageNet-pretrained) | EfficientNet-B0 (ImageNet-pretrained) |
| Augmentation | resize + horizontal flip | RandomResizedCrop(0.6–1), flip, rotation ±25°, ColorJitter(0.3/0.3/0.3/0.05), GaussianBlur, RandomErasing(p=0.3) |
| Label smoothing | 0.0 | 0.1 |
| Head dropout | built-in | 0.2 |

Identical for both: AdamW, cosine annealing, 10 epochs, batch size 64, seed 42, lr 3e-4, weight decay 0.01,
same `splits/split.json`, 224×224 input, ImageNet normalisation.

## Setup
```bash
pip install -r requirements.txt
```
Runs on CUDA (with mixed precision) if available, otherwise on CPU.

## Datasets (Kaggle)
Install the Kaggle CLI and place `kaggle.json` in `~/.kaggle/`.
```bash
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data/plantvillage --unzip
kaggle datasets download -d abdulhasibuddin/plant-doc-dataset  -p data/plantdoc --unzip
```
* PlantVillage contains `color/`, `grayscale/` and `segmented/`; this project uses **`color/`**
  (default `plantvillage_dir: data/plantvillage/color`; adjust to the folder that directly contains class folders).
* PlantDoc should end up as `data/plantdoc/{train,test}/<class>/*.jpg` (or class folders directly in
  `data/plantdoc`). Both `train` and `test` are used, since PlantDoc is only an external test set here.
* If your unzip layout differs, edit the paths in `configs/*.yaml` or pass `--set plantvillage_dir=... plantdoc_dir=...`.

## Commands (run from the repository root, in this order)
```bash
# 1. Fixed, class-stratified, group-aware split (shared by every run)
python scripts/make_split.py --plantvillage_dir data/plantvillage/color --output splits/split.json --seed 42

# 2. PlantDoc -> PlantVillage class mapping (prints unmatched classes)
python scripts/prepare_plantdoc.py --plantdoc_dir data/plantdoc --plantvillage_dir data/plantvillage/color --output splits/plantdoc_mapping.csv

# 3. Train
python -m src.train --config configs/baseline.yaml
python -m src.train --config configs/improved.yaml          # add --resume to continue an interrupted run

# 4. Evaluate both models on both datasets (final-epoch checkpoint last.pt)
python -m src.evaluate --config configs/baseline.yaml --checkpoint results/baseline/last.pt --dataset plantvillage
python -m src.evaluate --config configs/baseline.yaml --checkpoint results/baseline/last.pt --dataset plantdoc
python -m src.evaluate --config configs/improved.yaml --checkpoint results/improved/last.pt --dataset plantvillage
python -m src.evaluate --config configs/improved.yaml --checkpoint results/improved/last.pt --dataset plantdoc
```
Any config value can be overridden, e.g. `--set epochs=1 num_workers=0 batch_size=16` for a quick CPU smoke test.

## CPU smoke test (synthetic data)
The end-to-end CPU smoke test passed using 20 generated blank 64×64 JPEGs (10 each in
`ClassA` and `ClassB`). These are synthetic test labels, not PlantVillage classes. The split contained
16 training and 4 test images. Training ran for one epoch with `pretrained=false` to avoid downloading
uncached ImageNet weights; evaluation accuracy on this tiny synthetic test split was 0.5000.

The test artifacts are in `tests/fixture/results/`, including `last.pt`, `best.pt`, `log.csv`,
`run_info.json`, and evaluation outputs. The checkpoint is at `tests/fixture/results/last.pt`.
`tests/fixture/` is ignored by Git. This confirms the pipeline runs, but it does **not** mean the
project model has been fully trained or evaluated on the real datasets; real-data results are still pending.

## Google Colab
Open `notebooks/colab_run.ipynb` in Colab (Runtime → GPU). Set `REPO_URL` in the clone cell to your GitHub
repo. The notebook clones, installs requirements, mounts Drive, downloads the data to `/content/data` with
your `kaggle.json`, runs the commands above, and copies `results/` and `splits/` to Drive. Data paths are passed
to the scripts via `--set plantvillage_dir=... plantdoc_dir=...`, so no config edits are needed.

## Expected outputs
```
splits/split.json                    train/test file lists (relative to plantvillage_dir)
splits/plantdoc_mapping.csv          plantdoc_class, plantvillage_class
results/<run>/log.csv                epoch, train_loss, train_acc, test_acc, lr, epoch_time_s
results/<run>/run_info.json          config copy, torch/CUDA/device info, timestamp, parameter count
results/<run>/last.pt, best.pt       checkpoints (git-ignored)
results/<run>/eval_<dataset>.json    accuracy, macro/weighted P/R/F1, ms per image, #params, kept/dropped (PlantDoc)
results/<run>/eval_<dataset>_per_class.csv
results/<run>/eval_<dataset>_confusion.png
```

## Split grouping rule
PlantVillage files are named `<uuid>___<code> <n>.JPG`; files sharing the part before `___` come from the same
source leaf and form one group. Files without `___` have augmentation suffixes (`_flipLR`, `_180deg`, ...)
stripped and are grouped by the remaining stem. Groups are scoped per class and never divided between train
and test. Per class, groups are shuffled (seed 42) and moved to the test set until it holds ≈20% of the class
images (stratified). See `src/data.py`.

## Limitations
* **Reporting protocol.** `test_acc` is logged every epoch on the test split, and `best.pt` is chosen by it,
  which is optimistic (test-set selection). The **reported result is the final-epoch model (`last.pt`)**.
* **Lab vs. field gap.** PlantVillage is lab-style; even with grouping, the test split shares the capture
  conditions of the training data, so high PlantVillage accuracy says little about field performance.
  PlantDoc is small and noisy, so its accuracies have wide uncertainty and differences between models may not be significant (single seed).
* **Possible split leakage.** Grouping relies on file-name conventions. Different photos of the same plant or
  leaf with different names, or near-duplicate images, can still land on both sides, inflating PlantVillage scores.
* **Class mapping limits.** Only classes with a PlantDoc counterpart are evaluated (the mapping is in
  `scripts/prepare_plantdoc.py`, editable); the rest are dropped and the kept/dropped counts are reported.
  Models still predict among all 38 PlantVillage classes, so predictions on non-shared classes count as errors.
* **Label mismatch caveat (4 classes).** A few PlantDoc labels are only approximate matches to PlantVillage
  diseases (e.g. `Bell_pepper leaf spot` → *Bacterial_spot*, `Corn leaf blight` → *Northern_Leaf_Blight*,
  `Corn Gray leaf spot` → *Cercospora/Gray leaf spot*, `Apple rust leaf` → *Cedar_apple_rust*). Review these in the mapping, and
  consider dropping them to see how accuracy changes.
* PlantDoc "healthy" classes are generic `<crop> leaf` folders, which may include unlabeled symptoms.
