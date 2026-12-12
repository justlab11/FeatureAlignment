# Basic runs

## What it is for
The method as described: classifier body frozen in head fine-tuning, align / classify repeated until it stops helping (`ablation: normal`). Everything else here is compared against these runs.

## Setup
`meta.yaml` (SVHN <- MNIST and Amazon <- Webcam at 1000 labelled target images). `meta_small_target.yaml` is the small-target variant.

Run from the repo root:
```
python src/run_main.py --config_fname experiments/basic/meta.yaml
```
Results land in `results/<identifier>/runs/<run_id>/`; read them with `python src/show_run.py results/<identifier>`.
Generated per-pair configs are in `configs/` next to this file.

## Results
_Not written up yet. Record the run ids, the test accuracy of the chosen span against the unaligned model, and any `--compare` results here._

## Conclusions
_..._
