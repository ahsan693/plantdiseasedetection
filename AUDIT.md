# Project audit

## 1. Files that exist and look complete
- `README.md` — describes setup, datasets, commands, outputs, and limitations.
- `requirements.txt` — lists the Python dependencies.
- `configs/baseline.yaml` — configures the GoogLeNet baseline.
- `configs/improved.yaml` — configures the EfficientNet-B0 model.
- `notebooks/colab_run.ipynb` — provides a Colab workflow for setup, training, and evaluation.
- `scripts/make_split.py` — creates and saves a grouped PlantVillage train/test split.
- `scripts/prepare_plantdoc.py` — maps PlantDoc class names to PlantVillage classes.
- `src/__init__.py` — marks `src` as a Python package.
- `src/config.py` — loads YAML config and CLI overrides.
- `src/data.py` — implements image datasets, transforms, and loaders.
- `src/evaluate.py` — evaluates checkpoints and writes metrics and plots.
- `src/models.py` — builds the supported classifier models.
- `src/seed.py` — configures random seeds.
- `src/train.py` — trains models and saves checkpoints/logs.
- `src/utils.py` — provides shared device, timing, and file-writing helpers.
- `results/.gitkeep` — preserves the otherwise empty results directory.

## 2. Files that exist but are empty, broken, or fail to compile
- `results/.gitkeep` — zero bytes; appears to be an intentional directory placeholder.
- No Python files failed syntax compilation. The YAML configs and notebook JSON parsed successfully.
- `configs/baseline.yaml`, `src/seed.py`, and `src/__init__.py` are under 1 KB, but are not empty.

## 3. Missing files from the intended structure
None. All requested paths exist: `configs/baseline.yaml`, `configs/improved.yaml`, `src/config.py`, `src/seed.py`, `src/data.py`, `src/models.py`, `src/train.py`, `src/evaluate.py`, `src/utils.py`, `scripts/make_split.py`, `scripts/prepare_plantdoc.py`, `requirements.txt`, `README.md`, and `.gitignore`.

## 4. Placeholders, TODOs, or invented content found
- `notebooks/colab_run.ipynb:5` — `YOUR_USER` in the repository URL is a placeholder.
- No TODO/FIXME markers or `example.com` matches found. Dataset/class mappings cannot be verified because the data folder is absent.

## 5. Hardcoded absolute paths found
- `notebooks/colab_run.ipynb:5` — `/content/plant-disease-lab`.
- `notebooks/colab_run.ipynb:7` — `/content/drive/...`.
- `notebooks/colab_run.ipynb:8-9` — `/content/...` data paths.
- No matches in Python or YAML files.

## 6. Git state
- Not a Git repository; status and last commit are unavailable.

## 7. Libraries available locally
- Installed: `torch`, `torchvision`, `sklearn`, `yaml`, `pandas`, `matplotlib`, `tqdm`.

## 8. Data folder status
- `data/` is absent; no data subfolders were found. `splits/` is also empty.

## 9. Recommended first step
Confirm the canonical GitHub clone URL to replace `YOUR_USER`; stop when the exact URL is confirmed.
