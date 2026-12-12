# Unfreeze body

## What it is for
Head fine-tuning also trains the classifier body at 0.01x the head learning rate (BatchNorm stats stay fixed). The paper's Eq. 1 retrains the full classifier.

## Setup
`ablation: unfreeze_body` (`body_lr_scale: 0.01`). `unet.head_fit_blocks` can restrict this to the last N blocks.

Run from the repo root:
```
python src/run_main.py --config_fname experiments/ablations/unfreeze_body/meta.yaml
```
Results land in `results/<identifier>/runs/<run_id>/`; read them with `python src/show_run.py results/<identifier>`.
Generated per-pair configs are in `configs/` next to this file.

## Results
_Not written up yet. Record the run ids, the test accuracy of the chosen span against the unaligned model, and any `--compare` results here._

## Conclusions
_..._
