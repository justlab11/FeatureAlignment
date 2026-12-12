# Unfreeze body, no inner loop

## What it is for
Both of the above: body trained at a low learning rate, one align + head-fit pass per span.

## Setup
`ablation: unfreeze_no_inner`.

Run from the repo root:
```
python src/run_main.py --config_fname experiments/ablations/unfreeze_no_inner/meta.yaml
```
Results land in `results/<identifier>/runs/<run_id>/`; read them with `python src/show_run.py results/<identifier>`.
Generated per-pair configs are in `configs/` next to this file.

## Results
_Not written up yet. Record the run ids, the test accuracy of the chosen span against the unaligned model, and any `--compare` results here._

## Conclusions
_..._
