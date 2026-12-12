# No inner loop

## What it is for
One align + head-fit pass per span (`max_inner_iterations: 1`), everything else as the basic run. Tests whether the repeated UNet <-> head loop is needed.

## Setup
`ablation: no_inner_loop`.

Run from the repo root:
```
python src/run_main.py --config_fname experiments/ablations/no_inner_loop/meta.yaml
```
Results land in `results/<identifier>/runs/<run_id>/`; read them with `python src/show_run.py results/<identifier>`.
Generated per-pair configs are in `configs/` next to this file.

## Results
_Not written up yet. Record the run ids, the test accuracy of the chosen span against the unaligned model, and any `--compare` results here._

## Conclusions
_..._
