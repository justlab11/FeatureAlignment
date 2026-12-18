# t-SNE demo: four models, then a UNet against the frozen target model

A small, self-contained example of the idea. Nothing in `src/` is changed for it; the scripts here reuse the trainers
and write to `results/tsne_demo/`.

## What it is for
With a small target set (100 labelled MNIST images) and a larger source set that differs only in texture
(`Texture_MNIST`), where does each kind of model put target and source samples?

| Model | Trained on |
|---|---|
| target | the 100 target images |
| source | 5000 source images (model selection on source validation images) |
| mixed | target + source |
| contrast | target + source, supervised-contrastive body, then a head fit |

Stage 2 then freezes the **target** model and trains a UNet against it with no classifier training at all (no head fit,
no inner loop) for every span of layers, and asks whether the translated source lands where the target does.
This is the "UNet alone" baseline against the full align / fine-tune loop.

## Run (from the repo root)
```
python experiments/ablations/tsne_demo/1_pretrain_tsne.py      # models, tsne.png, metrics.json  (3 seeds)
python experiments/ablations/tsne_demo/2_unet_only.py          # UNet against the frozen target model, per span
```
Settings are in `config.yaml` (sizes, epochs, seeds, which model is frozen, which spans get a t-SNE panel). Outputs are
in `results/tsne_demo/seed_<seed>/`: `tsne.png`, `embeddings.npz`, `metrics.json`, `logs/events.jsonl` (same event
stream as the main pipeline), and `unet_only/` for stage 2 (`spans.json`, `spans.png`, `tsne_unet.png`).

## What the numbers mean
- **target test acc**: accuracy on 10,000 held-out target images.
- **source test acc**: the same model on source images (domain gap indicator).
- **cross-domain kNN**: a kNN fitted on target validation embeddings (with labels) is asked about the source
  validation embeddings. High means source samples land in the right class neighbourhood. It uses more target labels
  than the 100 used for training, so it is an analysis probe of the embedding, not a deployable classifier.
- t-SNE is for looking, not for measuring; read it with the two numbers in each panel title.

## Choices worth knowing about
- An epoch of the target / mixed / contrast models is one pass over the 100 target images, each paired with a random
  same-class source image, as in `main.py`. The source model's epoch is a pass over its 5000 images, so it gets 20.
- Stage 2 has no span selection: the frozen model's target accuracy cannot change, so every span is reported.
- Seeds: stage 1 and stage 2 run all seeds in the config for the numbers; the figures come from the first.

## Results (first full run: 3 seeds, 72-74; figures from seed 72 in `results/tsne_demo/seed_72/`)

Stage 1, mean over seeds (std), %:

| Model | Target test acc | Source test acc | Cross-domain kNN |
|---|---|---|---|
| Target only | 85.3 (0.7) | 10.0 (0.2) | 9.8 (0.2) |
| Source only | 65.1 (12.3) | 92.5 (0.6) | 57.1 (11.4) |
| Mixed | 79.4 (1.5) | 29.1 (1.9) | 13.0 (2.2) |
| Contrastive | 27.1 (7.9) | 13.7 (4.8) | 12.9 (3.1) |

- Target only: clean target clusters; source is one separate blob with no class structure.
- Source only: both domains cluster by class, but target accuracy varies a lot between seeds (50 to 80).
- Mixed: the domains stay separate; the source is still a structureless blob.
- Contrastive: weak and mostly unstructured. Not diagnosed; with 100 target images an epoch is only a few updates, so
  it may simply be under-trained. Check before drawing conclusions about contrastive training.

Stage 2 (UNet against the frozen target model, no classifier training), frozen model's accuracy on translated source,
mean over seeds: 11 to 14% for every span against 10% for the raw source (chance is 10%). The t-SNE shows the translated
source still a class-less blob next to the target clusters, for spans 8, 4 and 0.
**Caveat (confirmed below):** each alignment epoch is a pass over the 100 target images (about 10 pure-class batches),
so 30 epochs is only a few hundred UNet updates. That first stage-2 run was under-trained.

Stage 2 again, span 4 only, seed 72, `--epochs 500` (about 5,000 updates; output in `unet_only_e500/`):

| | Frozen target model acc | Cross-domain kNN |
|---|---|---|
| Raw source | 9.9% | 9.8% |
| UNet, 30 epochs (first run) | 14.5% | 15.9% |
| UNet, 500 epochs | **65.2%** | **62.7%** |
| Target images (reference) | 85.3% | - |

The translated source now overlaps the target class clusters in the t-SNE. The alignment validation loss was still
falling at epoch 500 (0.056 at 300, 0.052 at 500), so this is not converged. Single seed, single span.

Command: `python experiments/ablations/tsne_demo/2_unet_only.py --seeds 72 --spans 4 --epochs 500`

## Conclusions
- A UNet trained only against the frozen target model, with no classifier training, does move the source toward the
  target classes once it gets enough updates; the earlier null result was an under-training artefact.
- Still open: other seeds and spans at this budget, convergence (more epochs), and the same budget for the full
  align / fine-tune loop, which is the comparison this stage is the baseline for.

## Joint t-SNE (target / raw source / translated source)

`python experiments/ablations/tsne_demo/3_joint_tsne.py` fits one t-SNE on target, raw source and translated source
(seed 72, span 4, 500 epochs) and shows three panels on the same axes. Output: `results/tsne_demo/seed_72/unet_only_e500/tsne_joint.png`.
Raw source forms a separate blob away from the target clusters; the translated source lands on them, class by class.

## Suite: ResNet-9 and ConvNeXt-Tiny (3 seeds, UNet against a frozen model, no classifier training)

Run with `python experiments/ablations/tsne_demo/suite.py run --config config.yaml` (and `config_convnext.yaml`); `suite.py figures`
rebuilds the figures and `summary.md` from the cached job results. Output: `results/tsne_demo[_convnext]/suite/` (one folder per
job, `figures/`). Span 4 (ResNet) / span 5 (ConvNeXt) and 500 epochs (~5000 updates) unless stated; accuracy = the frozen
model's test accuracy on translated source images; mean (std) over seeds 72-74. Seed-only items (spans, convergence) are seed 72.

| | ResNet-9 | ConvNeXt-Tiny |
|---|---|---|
| target images (upper reference) | 85.3 | 73.5 |
| raw source | 9.9 | 11.3 |
| UNet, main setting | 61.4 (6.0) | 67.0 (6.0) |
| 2000 epochs (seed 72) | 82.1 | 71.0 |
| frozen model: target+source | 60.3 | 66.1 |
| frozen model: contrastive | 20.5 (its own target acc is only 27 / 20) | 15.3 |
| loss: plain sliced Wasserstein / Gaussian MMD | 14.6 / 71.2 | 45.5 / 59.9 |
| layer weighting: mean over span | 50.1 | 65.2 |
| labels 20 / 1000 (updates matched) | 16.9 / 40.9 (std 26) | 42.1 / 73.3 |
| not class-conditioned | 24.8 | 43.5 |

* ResNet: aligning more layers helps steadily (span 0: 78.5, span 4: 62.8, last layers only: 39). ConvNeXt: spans 0-7 are all 59-67,
  no clear depth effect.
* Dropping the class conditioning costs 25-35 points on both networks; the t-SNE shows the source spread over the target region
  without class structure.
* mmdfuse was not run: ~3.5 s per call, days per run. Plain SW and Gaussian MMD are registered in `common.py`.
* ConvNeXt is trained from scratch (2x2 stem for 32 px), SGD lr 1e-3 (diverged at 1e-2): 73% target accuracy vs 85% for ResNet-9.
* ResNet n1000 has very high variance (12-74); it ran 125 epochs to match updates and may be under-trained. Contrastive models are weak
  in both networks, so that row says little about contrastive pretraining itself.
* The alignment validation uses 200 images per epoch, and one seed is behind the span and convergence results.

### Head fit on target + translated source (final step)

For every finished UNet: the classifier body stays frozen, only the head is trained (SGD, 100 epochs) on the 100 target images plus
their translated source partners; the epoch with the best target validation accuracy is kept; accuracy is on the 10000 target test
images. Controls, once per frozen model and seed: head fit on target + raw source, and on target only. Run with
`suite.py headfit --config ...` (cached; 67 fits ResNet, 68 ConvNeXt, 0 failed). Figures: `fig4a_headfit`, `fig4b_headfit_settings`,
and `fig5_span_strip_digit{3,7}` (accuracy by span over one source image translated by each span's UNet; seed 72). `summary.md` has a
head-fit column. Target test accuracy (%), mean (std) over seeds 72-74, main setting:

| | before | target only | + raw source | + translated source |
|---|---|---|---|---|
| ResNet-9 | 85.3 (0.7) | 86.3 (1.8) | 82.5 (1.3) | 87.9 (1.2) |
| ConvNeXt-Tiny | 73.5 (1.9) | 73.5 (1.9) | 73.3 (1.9) | 76.9 (1.3) |

* Translated source helps a little: +1.6 (ResNet) / +3.4 (ConvNeXt) over target-only. The ResNet gap is about one std over 3 seeds.
  Raw source hurts ResNet (-3.8 vs target-only) and does nothing for ConvNeXt, so the gain comes from the alignment.
* Other settings (ConvNeXt): 20 labels 55.6 -> 60.2, 1000 labels 84.1 -> 85.7 (target-only 85.1), Gaussian MMD 77.6, frozen target+source
  model 76.3. ResNet: 2000 epochs 85.8 (accuracy of the frozen model on translated source is 82%, but the head fit gains little);
  not class-conditioned 86.4 vs 86.3 target-only (no gain). Contrastive frozen models: 27 -> 33 (ResNet), 20 -> 27 (ConvNeXt), but
  target-only is as good, so no gain from alignment there.
* By span (seed 72): ResNet head-fit accuracy is 84.6-87.7 for all spans (best 2-4); ConvNeXt 73.2-76.5. Spans 7-8 on ResNet give no gain.
* Caveats: body frozen as in the cascade; epoch chosen on target validation accuracy; control rows repeat across settings that share a
  frozen model and seed; spans/convergence are one seed, so differences of 1-2 points are within noise.

### Head fit with the classifier body training too

Same head fit (100 epochs, target + translated source, best epoch by target validation accuracy), but the body also trains at 0.01x or
0.1x the head's learning rate with BatchNorm statistics fixed (as `body_lr_scale` in main.py). UNets: main (3 seeds), 2000 epochs
(seed 72), 20 labels (3 seeds); controls (raw source, target only) redone for each variant. Run: `suite.py headfit --variants body01,body001`;
figure `fig6_bodyfit`. Target test accuracy (%), mean over seeds:

| | | frozen body | body 0.01x | body 0.1x |
|---|---|---|---|---|
| ResNet-9 main | target only / raw / translated | 86.3 / 82.5 / 87.9 | 86.4 / 77.0 / 88.3 | 77.6 / 23.2 / 79.4 |
| ResNet-9 2000 ep (1 seed) | translated | 85.8 | 87.6 | 87.8 |
| ResNet-9 20 labels | translated | 40.6 | 42.6 | 24.0 |
| ConvNeXt main | target only / raw / translated | 73.5 / 73.3 / 76.9 | 73.5 / 73.3 / 77.0 | 73.5 / 73.3 / 76.8 |
| ConvNeXt 2000 ep (1 seed) | translated | 74.3 | 74.5 | 76.5 |
| ConvNeXt 20 labels | translated | 60.2 | 60.9 | 60.9 |

* ResNet-9: a small body step (0.01x) gives a little more (main +0.4; 2000 epochs 85.8 -> 87.6), but 0.1x is unstable on 100 images
  (collapse in some seeds, large seed spread); raw source gets much worse as the body trains (77 / 23). The alignment is what keeps the
  body from being dragged by the source texture.
* ConvNeXt: with lr 1e-3 the body barely moves at these scales (controls identical to 0.1 pt), so nothing changes; only the 2000-epoch
  UNet gains with body 0.1x (74.3 -> 76.5, one seed).
* Net: letting the body train does not change the picture much; the gain from translated source stays 1-3 points and the 2000 epoch
  UNet is where it is most likely to grow, which needs more seeds to confirm. Last-N-blocks training (`head_fit_blocks`) was not run:
  the ResNet-9 classifier uses the legacy split, which does not support it.

## SVHN (target, 1000 labels) <- MNIST (source): the stress test

Configs `config_svhn.yaml` (ResNet-9) and `config_svhn_convnext.yaml` (ConvNeXt-Tiny); results in `results/tsne_demo_svhn[_convnext]/suite/`.
The MNIST <- Texture_MNIST pair above is kept as the early, easy test. This pair is far apart (no background -> background), and the
setup is deliberately minimal: no span search, no backbone fine-tuning. Treat it as a stress test, not a tuned benchmark.

Setup: SVHN train 1000 / val 1000 / test 10000; MNIST source 5000. With 1000 labels an epoch has ~40 class-pure batches (10 at 100 labels),
so `unet_epochs_scale: 0.25` (125 epochs, ~5000 updates) keeps updates matched. Label ablation 100 / 5000; contrast and mean parts skipped.
ConvNeXt on SVHN stays at chance (~19%) with SGD, so it uses AdamW lr 3e-4 (`classifier_optimizer: adamw`, demo-local patch in
`common._use_adamw`); frozen ConvNeXt target accuracy 53.7%.

Results (3 seeds, mean test accuracy %):

| | ResNet-9 | ConvNeXt-Tiny |
|---|---|---|
| frozen model on target | 67.8 | 53.7 |
| frozen model on raw source | 19.7 | 40.6 |
| frozen model on translated source | 84.9 (2000 epochs 93.9) | 86.0 |
| translated, no class conditioning | 57.8 | - |
| head fit: translated source | 66.8 | 53.7 |
| head fit: target only | 67.8 | 53.9 |
| head fit: raw source | 64.5 | - |

* The alignment works: raw MNIST is at chance on the frozen SVHN model, the translated source is classified 85-94% correctly, and
  class conditioning matters (57.8 without).
* The head fit gains nothing (within ~1 pt of target-only, inside the 2-3 pt seed spread), also at 5000 labels; 100-label rows are near
  chance. Body-training variants (0.01x / 0.1x) give no gain either (ResNet 66.7, ConvNeXt 53-54).
* Visual check (t-SNE, examples): the UNet keeps the clean MNIST digit and tints the background. In t-SNE the source sits inside the
  target cloud and is class-matched when conditioned, but translated classes are tighter and easier than real SVHN. That explains high
  frozen accuracy with no head-fit gain: the translated samples are too easy to teach the head anything new.

### Noise ablation (more variety in the translation)

The stock `SmallCustomUNET` injects noise only at the 2x2 bottleneck, blended with abs-normalised weights (noise 0.05 / latent 0.95,
about 5% share), so outputs look uniform. `common.MultiScaleNoiseUNET` adds a 1x1-conv noise map per decoder scale (rescaled to the
feature RMS) and blends it in. Arms (`config noise_ablation: true`, run `suite.py run --parts 4`, figure `fig7_noise*`):
every scale learned / fixed weights, and coarse (2x2, 4x4, 8x8 at 0.3, 16x16 at 0.15, no 32x32) learned / fixed.

| arm | ResNet frozen on translated | ResNet head fit | ConvNeXt head fit | noise/image pixel std |
|---|---|---|---|---|
| stock | 84.9 | 66.8 | 53.7 | 0.73 ResNet (0.0 / 0.9 / 1.3 by seed), 0.39 ConvNeXt (0.0 / 0.0 / 1.3): some seeds learn to use the bottleneck noise |
| every scale, learned | 87.7 | 67.5 | 53.7 | ~0.9-1.0 |
| every scale, fixed | 85.8 | 67.0 | 53.7 | ~0.9-1.0 |
| coarse, learned | 85.5 | 67.2 | 53.8 | 0.27 |
| coarse, fixed | 88.5 | 67.1 | 53.5 | 0.27 |
| (target only) | | 67.8 | 53.9 | |

* Every-scale noise gives speckle (pixel noise), not realistic variation. Coarse noise gives clean grey-background SVHN-like digits but
  little draw-to-draw variation (learned) or more colour structure (fixed). None produce SVHN's neighbouring digits or blur.
* Learned weights stayed near 0.27-0.30 (no collapse to zero noise).
* Conclusion: variety in the translation did not unlock a head-fit gain. Every arm is within ~1 pt of stock and of target-only.

### Open ideas (not run)

Smoothing the injected noise; weighting or filtering translated samples toward hard ones; 2000-epoch UNet over 3 seeds with body-training
head fits; a stronger frozen model for the 100-label regime; an intermediate-distance pair.

### ConvNeXt figure check

* Translations are more abstract than ResNet-9's: the MNIST digit stays but gets pink/green colour fringes on a grey-green background,
  most of all when conditioned. They look tuned to the frozen classifier more than to SVHN (frozen accuracy 85-87% at spans 4-7, but
  spans 8-9 look most SVHN-like and score only 58-63%). Head fit is flat at about 52-53% for every span, level with target only (53.1).
* `fig7_noise` fixes: value labels for the noise-ratio panel were drawn off the axes, tick labels overlapped, class headers showed floats.

### Diagnostic: fresh classifier on the translated source (SVHN <- MNIST)

Does the translated source carry label information that transfers to real SVHN, independent of the frozen body? A randomly initialised
classifier (whole network trains, 100 epochs, epoch picked on target validation accuracy) is trained on one of five mixes and tested on the
real SVHN test set; the UNet is the main job's per seed and is applied on the fly. Run: `suite.py scratch --config <cfg>`; files in
`suite/scratch/`. Test accuracy (%), mean over 3 seeds:

| trained on | ResNet-9 | ConvNeXt-Tiny |
|---|---|---|
| target only (1000 labels) | 66.5 | 54.0 |
| raw source only | 11.7 | 11.5 |
| translated source only | 15.8 | 15.7 |
| target + raw source | 67.7 | 57.8 |
| target + translated source | 63.1 | 55.1 |

* Translated source alone is at chance (SVHN is 19% class 1): the translation does not carry SVHN-ness to a new network. The UNet matches
  one frozen model's features, and the images are readable to it without looking like SVHN to another model.
* Mixed with the target, translated source hurts ResNet-9 (-3.4, about 2.5 seed stds) and gives ConvNeXt +1.1 (within noise, std 2.5-3.3).
  Raw source is neutral for ResNet and +3.8 for ConvNeXt (std 0.5-3.3).
* Reading: consistent with the head-fit result. This is the hardest synthetic pair (no background -> background, no span search, no
  backbone fine-tuning), so a weak result here is a floor, not a strong negative.
