# Experiment catalog

One row per experiment: what it is, where the code and the results are, and what we learned. Add a row when an experiment is
started and fill in the last column when it is analysed. Details live in the linked notes; this file is the index.

Status: **done** (analysed), **partial** (run, not everything analysed), **not run** (set up only).
Accuracies are test accuracy in %, means over seeds 72, 73, 74 unless stated. "Pair A" = MNIST (100 labels) <- Texture_MNIST,
"pair B" = SVHN (1000 labels) <- coloured-background MNIST, "pair C" = SVHN (1000 labels) <- plain MNIST (stress test).

## Main-pipeline ablations (`src/run_main.py`, one folder each)

| Experiment | Code / config folder | Results | Description | Learned |
|---|---|---|---|---|
| augment | `experiments/ablations/augment/` | `results/<identifier>/runs/` | Random geometric augmentation on training images; all three classifiers retrained with it | Unknown: no results in this checkout and notes.md is still the blank template |
| no_inner_loop | `experiments/ablations/no_inner_loop/` | same | One align + head-fit pass per span (`max_inner_iterations: 1`) | Unknown: no results in this checkout and notes.md is still the blank template |
| unfreeze_body | `experiments/ablations/unfreeze_body/` | same | Head fit also trains the body at 0.01x head lr (paper's Eq. 1 retrains the full classifier) | Unknown: no results in this checkout and notes.md is still the blank template |
| unfreeze_no_inner | `experiments/ablations/unfreeze_no_inner/` | same | Both of the above | Unknown: no results in this checkout and notes.md is still the blank template |

Planned ablations beyond these are in `experiments/ablations/PLANS.md` (git-ignored).

## t-SNE demo (`experiments/ablations/tsne_demo/`, self-contained, `src/` untouched except the ConvNeXt split in `src/blocks.py`)

Code: `suite.py` (runs), `figures.py` (suite figures), `story.py` / `story_ablation.py` (summaries), `common.py`, configs
`config*.yaml`, `make_color_mnist.py` (builds `data/mnist_color_32`). Full write-up: `tsne_demo/notes.md`.

| Experiment | Folder / results | Description | Learned |
|---|---|---|---|
| Four models + t-SNE (pair A) | `tsne_demo/1_pretrain_tsne.py`; `results/tsne_demo/seed_*/` | Target, source, mixed, contrast models; where do target and source samples sit in the embedding | See `tsne_demo/notes.md` (not re-summarised here) |
| UNet vs frozen target model, per span (pair A) | `tsne_demo/suite.py`; `results/tsne_demo/suite/` | Train a UNet (no classifier training) so source features match the frozen target model, for each first-aligned layer | Translated source becomes readable by the frozen model (frozen model on translated source: 61% ResNet-9, 67% ConvNeXt-Tiny) |
| Class conditioning | same suite, `fig3_conditioning` | Same-class batches vs mixed batches, same updates | Alignment needs class labels: conditioned beats unconditioned in 18/18 seed comparisons (gaps +19 to +39 points, all pairs and both architectures). **Final** |
| Head fit | same suite, `fig4a_headfit` | Fine-tune only the classifier head on target + translated source | Gain over target-only on pair A: +1.65 (ResNet-9), +3.36 (ConvNeXt-Tiny), positive in all seeds. Pairs B and C: none |
| Readability vs gain | `results/story_ablation/f2_readability_vs_gain.png` | Does a more readable translation give a bigger head-fit gain | No: readability does not predict gain. **Final** |
| Raw source control | `results/story_ablation/f3_raw_vs_translated_gain.png` | Head fit with raw source vs translated vs target only | Raw source never helps a frozen-body head fit (lowers it in 18/18); translated beats raw in 18/18, beats target-only only on pair A. **Final** |
| Body training / 2000-epoch UNet | same suite, `fig6_bodyfit` (variants `body001`, `body01`) | Head fit that also trains the body, one seed | Not enough to conclude; 3-seed run on the longer UNet not done |
| Span sweep (pair A, ResNet-9, 3 seeds) | `results/tsne_demo/suite/` (spans), `results/story_ablation/f4_spans_pairA.png` | Align only layers from span 0..8 onward | Spans 0-5 give the same gain (+1.1 to +1.7); spans 6-8 (last three layers) lose it and are unstable. A threshold, no single best layer. Scoped to pair A, ResNet-9. **Final** |
| Span sweep on ConvNeXt-Tiny | not run | Same on the other architecture | Open |
| Noise ablation (pair A, ResNet-9, 3 seeds) | `results/tsne_demo/suite/` (`fig7_noise`) | Stock noise (2x2 bottleneck only) vs noise at every decoder scale, learned or fixed, and coarse only | No arm beats stock (frozen 61.4 stock vs 51-58 others; gain +1.65 vs +0.6 to +1.5). Variation barely rose, so the test did not reach high variety; open |
| Noise ablation (pair C, SVHN <- MNIST) | `results/tsne_demo_svhn/suite/` (`fig7_noise`) | Same arms on the stress test | Stock arm unstable on one seed; no arm better. Recorded in `notes.md` |
| SVHN <- MNIST stress test (ResNet-9, ConvNeXt-Tiny) | `results/tsne_demo_svhn[_convnext]/suite/` | Hardest case: plain digits to street-view photos | Frozen model reads translated source (85% / 86%) but head fit does not beat target-only (66.8 vs 67.8; 53.7 vs 53.9) |
| SVHN <- coloured-background MNIST (pair B) | `results/tsne_demo_svhn_color[_convnext]/suite/` | Intermediate source: digits on random colour backgrounds | Plausible backgrounds generated, frozen 79.1 (ResNet) / 67.8 (ConvNeXt), but no head-fit gain (67.0 vs 67.8; 54.1 vs 54.2). Not evidence that background generation is too hard |
| From-scratch diagnostic | `results/*/suite/scratch/` | Fresh classifier trained on target / raw / translated mixes, tested on real target | Translated-only is barely above raw-only; target + raw can help from scratch on pair B (73.6 vs 66.5 ResNet) |
| Story figures | `results/story/` (`story.md`, 26 figures) | Start-to-now walk through the figures in order | Narrative summary; sections 05/09 still quote one-seed span numbers |
| Conclusion tracker | `results/story_ablation/` (`story.md`) | What is final (conclusions 1-4) and what is open | Source of truth for the **Final** marks above |

## Open items (not run)
- Span sweep on ConvNeXt-Tiny, pair A.
- Body training on the 2000-epoch UNet, 3 seeds, pair A.
- A noise variant that forces real variety (not designed).
- Ideas: smoothed injected noise, weighting translated samples toward hard ones, intermediate-distance pairs.
