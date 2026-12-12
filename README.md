# Disjoint Dataset Alignment

A small labelled **target** dataset and a larger labelled **source** dataset have different appearance (digits on
house numbers vs. clean digits, product photos vs. webcam photos) and are never seen together. A UNet ("ShiftNet")
translates source images toward the target domain. It is trained against a frozen classifier: the
class-conditional divergence between target and translated-source representations is minimised, layer by layer. The
classifier head is then fine-tuned on target images plus translated source images.

## Method in one page

1. **Three classifiers are pretrained** (or loaded): `base` (target images only), `mixed` (target + raw source), and
   `contrast` (supervised-contrastive body, then a head fit).
2. **Cascade.** For each classifier, the alignment is tried over spans of layers `layers[-i:]`, from the last layer up
   to the input. Each span starts again from the pretrained classifier and a fresh UNet. The idea is that early layers
   carry little class information, so the useful span is found by trying them.
3. **Inner loop** (per span): train the UNet against the frozen classifier, then fine-tune the classifier head on
   target + translated source, and repeat until validation accuracy stops improving (`patience`, `improvement_se`,
   `max_inner_iterations`).
4. **Selection.** The span with the best validation accuracy on the (small) target validation set is chosen; test
   accuracy is reported for it.

## Layout

```
src/            all the code; scripts are run from the repo root as `python src/<script>.py`
experiments/    what to run and what came of it
  basic/          meta.yaml, notes.md, configs/ (the generated per-pair configs)
  ablations/      PLANS.md (git-ignored running list) and one folder per ablation, each with meta.yaml, notes.md, configs/
configs/        hand-written single-run configs (older ones use an outdated schema)
scripts/        data preparation and the Office-31 seed sweep (run_comparisons.py)
notebooks/      exploration notebooks, including the toy 3D divergence experiments
tests/          `python -m pytest tests` (needs `pip install pytest`)
legacy/         git-ignored: old outputs and dead code, kept out of the way
data/ results/  git-ignored: datasets, and the run folders (see "Where results go")
paper/
```

| `src/` file | What it holds |
|---|---|
| `main.py` | One experiment: data, pretraining, cascade, plots, results |
| `run_main.py` | Builds many configs from a meta config and runs them (optionally in parallel, using GPU memory estimates) |
| `trainer.py` | `ClassifierTrainer`, `AlignmentTrainer`, `FullTrainer` (the cascade) |
| `blocks.py` | **Splitting a network into blocks**; the cascade works on this list |
| `objectives.py` | **The alignment loss**: divergence, output anchor, layer weighting |
| `dataset_registry.py` | **The known datasets** and per-family defaults (splits, augmentation) |
| `ablations.py` | Named config overrides (`normal`, `unfreeze_body`, `no_inner_loop`, ...) |
| `runlog.py` | Structured logging: `events.jsonl`, `run_meta.json`, `run.log` |
| `checkpoints.py` | `.pt` files that carry their own metadata |
| `show_run.py` | Reads a run's event stream: summary, curves, paired comparison of spans |
| `models.py`, `losses.py`, `datasets.py`, `samplers.py`, `transforms.py`, `plotters.py`, `estimates.py`, `helpers.py`, `type_defs.py` | Architectures, divergences, data, batch samplers, augmentation, plots, GPU memory estimates, utilities, config models |

## Install

```bash
python -m venv venv
venv\Scripts\activate        # Windows;  source venv/bin/activate on Linux / macOS
pip install -r requirements.txt
```

`setup.sh` also downloads the Office-31 images into `data/`.

## Running

```bash
python src/main.py --config_fname experiments/basic/configs/SVHN=1000+MNIST=49000_small_ebsw_noattn.yaml   # one run
python src/run_main.py --config_fname experiments/basic/meta.yaml                    # generate configs from a meta config and run them
python src/run_main.py --config_fname experiments/ablations/unfreeze_body/meta.yaml  # an ablation
python src/run_main.py --config_fname <meta> --max_parallel 2                        # several at once if the GPU memory estimates fit
python src/main.py --config_fname <config> --estimate_out est.json                   # only write GPU memory estimates
```

Always run from the repo root (data paths in configs are relative to it). Each experiment folder's `notes.md` says what
it is for and is where its results and conclusions get written down.

### Where results go

```
results/<identifier>/               (`results_root` in the config; identifier = classifier.identifier + image size, loss, classifier, unet)
  pretrained/                       base / mixed / contrast classifiers, shared by every run of this experiment
  runs/<run_id>/                    one folder per run, never overwritten
    config.yaml                     the config the run used
    logs/   events.jsonl  run_meta.json  run.log
    models/ files/ images/          per-span checkpoints, results.json and predictions.npz, plots
  latest_run.txt
  estimate/                         GPU-estimate passes (not runs)
```

A rerun creates a new `runs/<run_id>/` and reuses `pretrained/`. A saved classifier is checked against the current
run's settings when it is loaded (see Checkpoints); to force a retrain, delete the file, or to use a specific model, set
`classifier.load_paths`. The `save_locations` entries in configs are not used by `main.py` any more.

## Reading a run

```bash
python src/show_run.py results/<identifier>                # latest run: status, git commit, data, model sources, per-span table
python src/show_run.py results/<identifier>/runs/<run_id>  # a specific run
python src/show_run.py results/<identifier> --curves mixed 3       # epoch curves of the alignment and head fits for one span
python src/show_run.py results/<identifier> --compare mixed pre 3  # exact McNemar test: unaligned model vs span 3 on the same images
python src/show_run.py results/<identifier> --compare mixed 3 8 --split test
```

`events.jsonl` has one JSON object per line, written and flushed as things happen, so it survives a crash and can be
read while a run is going (`runlog.load_events(path)` for pandas). Every event carries the run id, time, and its
scope (`role`, `phase`, `span`, `inner_iter`, `step`). Kinds include `run_start`, `data_summary`, `model_source`,
`checkpoint_load`, `classifier_epoch`, `alignment_epoch`, `inner_iteration`, `span_end`, `cascade_start`,
`cascade_end`, `timing` (with GPU peak), `alignment_nan`, `test_accuracy`, `run_end`. `run_meta.json` records the git
commit and whether the tree was dirty, library versions, seeds and the full config.

`files/<role>-predictions.npz` holds the per-image target predictions of every span (validation and test, with
labels and paths), written after each span. That is what `--compare` uses.

## Configuration

A single-experiment config (see `configs/` for complete examples):

```yaml
dataset:
  target: {name: SVHN, folder: data/house_mnist_32, train_pct: 0.002, val_pct: 0.002, num_classes: 10, test_pct: 0.01}
  source: {name: MNIST, folder: data/mnist_32, train_pct: 0.7, val_pct: 0.15, num_classes: 10}
  image_size: small              # small = 32px, large = 224px
  rng_seed: 72
  batch_size: 32
  paired_source: false           # source is a modified copy of the target (keeps held-out target digits out of the source)
  augment: none                  # none | geometric (training images only)
classifier:
  model: resnet9                 # resnet9/18/34/50/101/152, vgg16
  identifier: SVHN+MNIST
  mixed_num_epochs: 100
  contrast_num_epochs: 100
  train_baseline: false
  strict_checkpoints: false      # true: a saved classifier made with other settings is an error, not a warning
  split: legacy                  # legacy | blocks (see "Other architectures")
  load_paths: {}                 # e.g. {base: path/to/base.pt, mixed: ..., contrast: ...}: use these instead of training
unet:
  loss: ebsw                     # divergence: ebsw | mmdfuse (see objectives.py)
  output_anchor: onehot          # what the logits are compared against
  layer_weighting: sum           # sum | mean over a span's layers
  attention: false
  base_channels: 32
  noise_channels: 8
  num_warm_start_epochs: 20
  num_epochs: 100                # alignment epochs per inner iteration
  patience: 2                    # non-improving align/classify iterations tolerated before a span stops
  improvement_se: 1.0            # a gain must exceed this many standard errors of the val accuracy
  alignment_rel_tol: 0.001
  body_lr_scale: 0.0             # 0: the classifier body is frozen in head fine-tuning; >0: trained at this fraction of the lr
  head_fit_blocks: null          # with body_lr_scale > 0: train only the last N body blocks (needs split: blocks)
  max_inner_iterations: null     # 1 drops the inner loop
save_locations: {model_folder: models, file_folder: files, image_folder: images, logs_folder: logs}   # unused
results_root: results            # run folders are created here
verbose: false
ablation: normal
```

A meta config (`run_main.py`; the generated per-run configs are written to `configs/` next to it) lists datasets, pairs and the axes to sweep. Datasets are looked up in
`dataset_registry.py`, so `folder` and `num_classes` can be left out:

```yaml
datasets:
  - name: SVHN
  - name: MNIST
dataset_pairs:
  - {target: SVHN, source: MNIST, target_train_size: 1000, target_val_size: 1000, target_test_size: 10000}
image_sizes: [small]
unet_loss: [ebsw]
unet_attention: [false]
ablations: [normal]              # names from ablations.py
target_train_sizes: [1000]
```

## Extending

**A new dataset**: add one `Dataset("Name", "data/folder", num_classes, "digits" | "cifar" | "office")` line in
`dataset_registry.py`. The family decides the default train/val/test split and the augmentation. A folder holds one
sub-folder per class (or `train/ val/ test/` with one per class inside). `run_main.py` checks that the folder exists
and that the class count matches the class folders before launching anything.

**Other architectures** (`classifier.split: blocks`): the cascade needs the network as a list of blocks, the input being
representation 0, each block's output the next, and the last block the head. Write a function that returns that list and
register it:

```python
@blocks.register_split("my_net")
def split_my_net(net):
    return [net.stem, net.stage1, net.stage2, nn.Sequential(nn.Flatten(), net.fc)]
```

`blocks.build("resnet18", num_classes)` uses the registered splits for ResNet, VGG and plain `nn.Sequential`. The
number of blocks is the number of layers the cascade sees, so a split sets how fine the spans are.
(`split: legacy` keeps the original hand-written ResNet / VGG wrappers; the two give the same results.)

**A different loss**: the alignment loss is a divergence between target and translated-source representations at each
layer of the span, summed over the span. In `objectives.py`:

```python
@objectives.register_divergence("my_div")      # (n, d), (n, d) -> scalar tensor; optional measure=... for the divergence logs
def my_div(x, y, device): ...

@objectives.register_anchor("my_anchor")       # (labels, num_classes, device) -> (n, num_classes) target for softmax(source logits)
def my_anchor(labels, num_classes, device): ...
```

then set `unet.loss`, `unet.output_anchor` or `unet.layer_weighting` in the config.

**What gets trained**: the UNet is always trained in the alignment step; the classifier is frozen there. In head
fine-tuning, `body_lr_scale` and `head_fit_blocks` choose how much of the classifier trains (head only, last N blocks,
or the whole body at a small learning rate).

**An ablation**: add the config field it needs in `type_defs.py`, the code that reads it, and an entry in `ablations.py`;
it can then be listed under `ablations:` in a meta config.

## Checkpoints

Every `.pt` written by the code is `{"format": 1, "state_dict": ..., "meta": {...}}`. `meta` has the role, the data
and model settings the weights were made with (target and source, image size, augmentation, split fingerprints, batch
size, seed, learning rate, classifier model), epoch and validation score at save time, git commit and timestamp. It is
plain Python values, so it loads with `weights_only=True`. When a finished classifier is loaded instead of trained,
its metadata is compared with the current run field by field; every difference is logged as a warning and recorded in
the event stream (an error with `classifier.strict_checkpoints: true`). Files from before this change are bare state
dicts: they still load, with a warning that nothing could be verified. Any other code can read weights with
`checkpoints.read_state_dict(path)` for either format.

## Notes

- The small image size is 32x32 and the large one is 224x224.
- The no-stride ResNet-9 has very wide early representations, which is what limits the large setting and the memory
  needed by the early spans; `estimates.py` computes the requirement from a CPU-only pass.
- `experiments/ablations/PLANS.md` (git-ignored) tracks what is planned, what needs code and what is done.
