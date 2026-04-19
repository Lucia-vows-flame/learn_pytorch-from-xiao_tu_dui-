# Repository Guidelines

## Project Structure & Module Organization
This repository is a tutorial-style PyTorch workspace organized by numbered lesson folders such as `1.using_dataset/` through `14.verification_models/`. Each lesson usually contains one or more runnable `.py` examples plus a matching explanatory `.md` file. Model-based lessons keep a local `model.py` beside the training or inference script, for example in `12.train_models/`, `13.train_with_gpu/`, and `14.verification_models/`. Shared sample data lives in `dataset/`; `dataset/train/` contains `ants_image/`, `ants_label/`, `bees_image/`, and `bees_label/`, while `dataset/val/` contains `ants/` and `bees/`.

## Build, Test, and Development Commands
Run scripts from the lesson directory they belong to, because many paths are relative.

- `cd 12.train_models && python train.py`: trains the CIFAR-10 example and writes checkpoints to `../model` plus TensorBoard logs to `../logs_train`.
- `cd 13.train_with_gpu && python train_with_gpu2.py`: runs the GPU-aware training variant using `torch.device(...)`.
- `cd 14.verification_models && python test.py`: loads a saved checkpoint and performs a single-image inference check.
- `tensorboard --logdir logs_train`: views training metrics from the repository root after a training run.

## Coding Style & Naming Conventions
Keep scripts simple, lesson-scoped, and import local modules explicitly. Use snake_case for files and variables (`train_with_gpu2.py`, `total_test_step`), and preserve existing tutorial naming where it already appears, including lower-case `cnn` class names. Existing files use space-only indentation and sometimes mixed line endings; match the surrounding file to keep diffs small. No formatter or linter config is checked in, so keep changes minimal and readable.

## Testing Guidelines
There is no automated `pytest` suite or coverage gate in this snapshot. Validate changes by running the affected lesson script end to end. For model or checkpoint changes, also run `cd 14.verification_models && python test.py`. For quick syntax checks, use `python -m py_compile <file.py>` on edited files.

## Commit & Pull Request Guidelines
This workspace snapshot does not include `.git`, so local history is unavailable. Use short imperative commit subjects such as `add device-based GPU training` or `fix checkpoint load path`. In pull requests, state which lesson folders changed, list the commands you ran, note any required local artifacts such as `dataset5/`, `model/`, or `logs_train/`, and avoid committing downloaded datasets, checkpoints, or TensorBoard logs.
