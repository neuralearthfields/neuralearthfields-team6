# AGENTS.md

Project instructions for AI-assisted development in `neuralearthfields-team6`.

## Project Overview

This repository is the starter codebase for the **Neural Earth Fields** benchmark and hackathon (`neuralearthfields-starter`), a competition task to train neural fields mapping geographic coordinates `(longitude, latitude)` in degrees to one of 11 [ESA WorldCover](https://esa-worldcover.org) (10 m 2021 v200) land-cover classes.

Models are evaluated on two tracks:

1. **Most Efficient Overfitter:** Memorize all 5,504,940 land training points with minimal stored values in the exported ONNX model. Score is `S = P + E²` (lower is better; `E = 0` fits rank first), where `P` is the total number of stored scalar values in the ONNX file and `E` is the number of misclassified training points.
2. **Overparameterized Interpolator:** Classification accuracy on held-out locations with no model-size penalty (higher is better). `starter.ipynb` evaluates locally on 2,655 random test points; final competition scoring runs remotely on a larger held-out set.

### Current Architecture

Currently, the entire pipeline lives in a single Jupyter notebook, [`starter.ipynb`](starter.ipynb), implementing a baseline **Wrap + MLP** model (~1,001,435 parameters):

- **Data loading (`WorldCoverDataset`):** Downloads `worldcover_train.parquet` (34 MB, 5,504,940 points) and `worldcover_test.parquet` (2,655 points) from Google Drive into `data/` on first run.
- **Model (`Wrap` + `nn.Sequential`):** `Wrap` converts `[lon, lat]` degrees to `[cos(lon), sin(lon), cos(lat), sin(lat)]` (4 features), followed by a 4-layer ReLU MLP (`4 -> 992 -> 496 -> 992 -> 11`).
- **Training (`LandCoverTask`):** PyTorch Lightning `LightningModule` using cross-entropy loss, `Adam` optimizer, and `MulticlassAccuracy(num_classes, average="micro")`, with hash-based checkpoint caching in `checkpoints/`.
- **Export & Packaging:** Exports to ONNX (`dynamo=True`) at `outputs/model.onnx` (and optionally `outputs/model.onnx.data`) and packages `outputs/submission.zip`.
- **Evaluation & Submission:** Computes local Overfitter (`S = P + E²`) and Interpolator (test accuracy vs. spherical 1-nearest-neighbour and majority-class references) tables, then optionally uploads `outputs/submission.zip` to the Hugging Face competition Space.

## Repository Structure

All tracked files reside at the repository root:

- [`starter.ipynb`](starter.ipynb) — End-to-end training, visualization, ONNX export, local scoring, and Hugging Face submission notebook.
- [`pyproject.toml`](pyproject.toml) — Project metadata, pinned/minimum dependencies, `uv` non-package setting, and `ruff` configuration.
- [`uv.lock`](uv.lock) — Locked Python dependency graph (uv lockfile version 1).
- [`README.md`](README.md) — Competition summary, quickstart commands, ONNX submission spec, and submission workflow.
- [`.gitignore`](.gitignore) — Excludes `.venv/`, `__pycache__/`, `*.py[cod]`, `.ipynb_checkpoints/`, `.ruff_cache/`, `.env`, `.DS_Store`, `data/`, `outputs/`, and `checkpoints/`.
- [`LICENSE`](LICENSE) — MIT License.

Gitignored directories created at runtime by [`starter.ipynb`](starter.ipynb):

- `data/` — Cached Parquet datasets (`worldcover_train.parquet`, `worldcover_test.parquet`).
- `checkpoints/` — Cached model state dicts (`wrap_mlp_<sha1[:8]>.pt`) and training metric logs (`.csv`).
- `outputs/` — Lightning `CSVLogger` logs (`outputs/wrap_mlp/`), `model.onnx`, optional `model.onnx.data`, and `submission.zip`.

## Technology Stack & Dependencies

Defined in [`pyproject.toml`](pyproject.toml):

- **Python:** `>=3.12,<3.15` (notebook metadata recorded Python `3.13.8`)
- **Environment manager:** `uv` with `[tool.uv] package = false` (no installable Python package in this repo)
- **Core ML & data:** `torch==2.14.0`, `lightning==2.6.5`, `torchmetrics==1.9.0`, `numpy==2.5.3`, `pyarrow>=26.0.1`
- **Export & visualization:** `onnx>=1.23.2`, `onnxscript>=0.7.2`, `matplotlib==3.11.1`, `jupyterlab==4.6.3`
- **Competition upload:** `huggingface-hub>=2.5.0`, `requests>=2.34.2`
- **Dev dependencies:** `ruff>=0.16` (configured for `target-version = "py312"`, excluding `outputs` and `data`)

Note: When running in Google Colab (`"google.colab" in sys.modules`), cell 2 of [`starter.ipynb`](starter.ipynb) installs `lightning`, `torchmetrics`, `onnx`, `onnxscript`, and `pyarrow` via `pip`.

## Setup & Execution

### Local Development

```sh
uv sync
uv run jupyter lab starter.ipynb
```

`Config` automatically creates `outputs/` and `checkpoints/`, and `WorldCoverDataset` downloads the Parquet datasets into `data/` if missing (requires network access).

### Competition Submission

Submitting from the final notebook cells requires a Hugging Face account registered for the hackathon and a Read token:

- Locally: run `hf auth login` once in a terminal, or paste the token into `notebook_login()` when prompted.
- In Colab: save the token as the `HF_TOKEN` secret.
- Target endpoint: `https://taylor-geospatial-neural-earth-fields-competition.hf.space` (`new_submission` and `my_submissions`).
- Each submission needs a unique `submission_name` within the team and should be logged against the git commit that produced it so runs remain reproducible.

## Testing, Linting, & Validation

- **Automated tests & CI:** None exist in the repository (no `tests/` directory, test runner configuration, build scripts, or CI workflows).
- **Linting / formatting:** `ruff>=0.16` is declared in `[dependency-groups] dev` with `[tool.ruff]` settings in [`pyproject.toml`](pyproject.toml). No wrapper scripts exist; standard commands when dev dependencies are synced are `uv run ruff check` and `uv run ruff format` (note: [`starter.ipynb`](starter.ipynb) is the only code file currently).
- **Runtime validation in [`starter.ipynb`](starter.ipynb):**
  - Cell 14 asserts the exported ONNX graph's input name (`["coords"]`) and output name (`["logits"]`).
  - Cell 16 computes local Overfitter metrics (`P`, `E`, `P + E²`, training accuracy) against majority-class and full-lookup baselines.
  - Cell 18 computes local Interpolator test accuracy against spherical 1-nearest-neighbour and majority-class baselines.

## Implementation Details & Component Contracts

Respect these invariants when modifying the model, data pipeline, or export flow:

1. **Class code ordering:** `WORLDCOVER` maps ESA codes `[10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]` to 11 classes. `WorldCoverDataset` maps raw `worldcover` codes to indices `0..10` using `np.searchsorted(class_codes, codes)`. Output `logits` (`[batch, 11]`) **must** match this ascending WorldCover code order.
2. **Coordinate format:** `WorldCoverDataset` reads `geometry.x` (longitude) and `geometry.y` (latitude) as `float32` `[lon, lat]` in degrees.
3. **ONNX input/output contract:**
   - Input tensor name: `coords`, dtype `float32`, shape `[batch, 2]` with dynamic batch dimension (`min=1`).
   - Output tensor name: `logits`, shape `[batch, 11]`.
   - Exported with `torch.onnx.export(..., dynamo=True, external_data=cfg.external_weights)`.
4. **Submission ZIP format:** `outputs/submission.zip` must use `zipfile.ZIP_STORED` (uncompressed) with `model.onnx` at the archive root, plus `model.onnx.data` **only** if `cfg.external_weights = True`. When `cfg.external_weights = False`, stale `outputs/model.onnx.data` must be removed (handled in cell 13).
5. **ONNX parameter counting (`stored_values`):** `P` sums `math.prod(t.dims)` over both `graph.initializer` and any `onnx.AttributeProto.TENSOR` constant attributes inside `graph.node`s (loaded with `load_external_data=False`).
6. **Checkpoint caching caveat:** Checkpoint filenames use `hashlib.sha1` over `repr(model) + repr((cfg.train_steps, cfg.batch_size, cfg.learning_rate, cfg.seed))`. If you alter training logic, loss, optimizer, or dataset preprocessing without changing `repr(model)` or those four `Config` fields, set `cfg.retrain = True` or include the changed setting in the hash key—otherwise an old checkpoint will be loaded silently.
7. **Device & precision:** Device selection checks `cuda` -> `mps` -> `cpu`, sets `torch.manual_seed(cfg.seed)`, and calls `torch.set_float32_matmul_precision("high")`. Note that ONNX export runs on a `copy.deepcopy(model).cpu().eval()`.

## Guidelines for Making Changes

- **Keep [`starter.ipynb`](starter.ipynb) and [`pyproject.toml`](pyproject.toml) aligned:** If you introduce new Python dependencies or extract notebook code into Python modules, update [`pyproject.toml`](pyproject.toml) (including `[tool.uv] package` if turning the repo into an installable package) and refresh `uv.lock`, and keep the Colab `pip install` cell in sync if Colab compatibility is desired.
- **Keep notebook outputs clean or intentional:** [`starter.ipynb`](starter.ipynb) currently includes baseline cell outputs and plots; avoid introducing noisy or broken partial outputs if editing the notebook programmatically.
- **Track experiments:** When preparing a new competition submission, update `submission_name` (and optional `description`) in [`starter.ipynb`](starter.ipynb) and record which git commit produced it.

## Undocumented / Unverified Externals

The following cannot be established from the files in this repository:

- Exact server-side evaluation code, resource/size limits, and team allowlist behavior inside the remote Hugging Face Space (`taylor-geospatial-neural-earth-fields-competition.hf.space`).
- Contents and distribution of the final remote held-out evaluation dataset used for the Overparameterized Interpolator score.
- Team-specific branching, experiment logging, or code-extraction conventions (the git history currently has only the initial starter commit).
