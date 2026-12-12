# Augment

## What it is for
Random geometric augmentation (shifts / tilts for digits, crops and flips for objects) on the training images. All three classifiers are retrained with it, so the baselines move too.

## Setup
`ablation: augment` in `src/ablations.py`.

Run from the repo root:
```
python src/run_main.py --config_fname experiments/ablations/augment/meta.yaml
```
Results land in `results/<identifier>/runs/<run_id>/`; read them with `python src/show_run.py results/<identifier>`.
Generated per-pair configs are in `configs/` next to this file.

## Results
_Not written up yet. Record the run ids, the test accuracy of the chosen span against the unaligned model, and any `--compare` results here._

## Conclusions
_..._
