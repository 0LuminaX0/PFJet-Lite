# PFJet-Lite

Small fixed-point versions of the PFJet-SSD jet detector. Code and trained models for *Narrower, Then Quantized: Compressing PFJet-SSD to 8 Bits Without Losing Accuracy*
(EPFL CS-433, Project 2, 2026; A. Negrub, K. Hassayoune, N. El Ghannouchi).

[PFJet-SSD](https://arxiv.org/abs/2202.04499) is a single-shot detector that finds jets in calorimeter images of
LHC collisions and labels them as top quark, W/Z boson or Higgs boson. We compress it to 8-bit fixed point with
[PQuantML](https://github.com/cern-nextgen/PQuantML), and make it smaller by narrowing, pruning and distillation. This
repository holds the code for every step and the weights of every run in the paper.

<p align="center"><img src="assets/event.png" width="820" alt="One simulated collision as a calorimeter image, with its true jets on the left and the jets found by the 8-bit network on the right"></p>

*One simulated top–antitop collision, as the network sees it: an image of 340 × 360 cells in η and φ, with tracks in
red, photons in green and neutral hadrons in blue. Left: the four true jets (solid: the tops; dashed: the W bosons of
their decays). Right: what the 8-bit, half-width network finds: all four, and nothing else.*

## The model

<p align="center"><img src="assets/model.png" width="820" alt="PFJet-SSD drawn to scale: a stem, eight MobileNet blocks, an attention gate and three detection heads"></p>

PFJet-SSD reads the whole collision at once. A stem and eight MobileNet blocks (depthwise 3 × 3 and pointwise 1 × 1
convolutions) shrink the image to a 44 × 46 grid, an ECA attention gate weighs its channels, and three heads give
each cell two position offsets, four class scores and a transverse momentum. Each slab above is one layer's output,
drawn to scale: most of the arithmetic happens in the first blocks, most of the weights sit in the last ones. We make
the network smaller by scaling every width (0.5× … 0.15×) and by pruning whole channels.

## From float to fixed point

<p align="center"><img src="assets/conversion.png" width="820" alt="Each kind of layer of PFJet-SSD, what PQuantML's automatic conversion gives it, and what this project adds"></p>

On an FPGA every tensor is a fixed-point number of a few bits. [PQuantML](https://github.com/cern-nextgen/PQuantML)
replaces a PyTorch model's layers with quantized ones in one call and trains them with the rounding in the loop. It
is still in development, and a detector like PFJet-SSD needs a few steps it does not take yet; this project adds
them. Each convolution and its BatchNorm become one folded layer (from PQuantML's folded-BatchNorm branch), so the
network trains the weights it will ship; the activation lanes are set by hand where the attention gate does its
arithmetic; the parts that do not map well to fixed point (PReLU, the L2 normalisation) are replaced in the float
network first; and the heads are kept out of pruning. The library changes this needs are in
`third_party/pquantml.patch`. With them, 8 bits lose no accuracy, and a half-width network pruned by half keeps
it within 0.004 with 8 times fewer parameters.

## Models

| Model (all 8-bit except the first two) | Parameters | BOPs | Val mAP | Test mAP |
|---|---:|---:|---:|---:|
| P, float (corrected PFJet-SSD baseline) | 111,228 | 1.1e12 | 0.909 ± 0.002 | 0.908 ± 0.003 |
| P-hw, float (input, activations changed) | 109,434 | 1.1e12 | 0.909 ± 0.006 | 0.909 ± 0.006 |
| Q4b: P-hw at W8A8 | 107,768 | 6.5e10 | 0.913 ± 0.006 | 0.911 ± 0.005 |
| 0.5× width | 31,245 | 1.9e10 | 0.915 ± 0.003 | 0.911 ± 0.002 |
| **0.5× width, 4-bit weights in blocks 1–4** | 31,245 | 1.3e10 | 0.915 ± 0.002 | 0.911 ± 0.002 |
| **0.5× width, pruned 50 % (main model)** | 13,180 | 9.0e9 | 0.907 ± 0.002 | 0.904 ± 0.001 |
| **0.35× width, pruned 40 %, 100 epochs (target A)** | 9,785 | 6.3e9 | 0.908 ± 0.004 | 0.905 ± 0.005 |
| **0.25× width, pruned 60 %, 100 epochs (target B)** | 4,198 | 2.9e9 | 0.872 ± 0.019 | 0.868 ± 0.019 |
| 0.15× width | 4,577 | 2.7e9 | 0.860 ± 0.010 | 0.856 ± 0.010 |

Standard mAP over top, W/Z and Higgs jets, mean ± sd over three seeds. Validation: 12,000 events. Test: 90,000
events, each model scored once after all choices were made. The paper's appendix lists every other version.

## Contents

```
src/pfjetlite/
  data/        reading the Jet-SSD files, splits without the duplicated events, rendering
  models/      ssd_torch.py: PFJet-SSD in PyTorch; ssd_pq.py: its conversion to fixed point with PQuantML
  ssd/         training loop, loss, distillation, both evaluators, BatchNorm recalibration, cost counts, pruning export
  train/       configuration helpers, seeding, provenance
scripts/       command-line entry points (below)
configs/       one YAML file per model in the paper, plus two smoke tests
checkpoints/   220 trained runs: config, per-epoch metrics, summary, provenance and model.pt; index.csv lists them
tests/         pytest suite (data, model, evaluators, conversion, pruning export, feature distillation)
third_party/   pquantml.patch: the changes to PQuantML this project builds on
assets/        the images of this README
```

## Setup

Python 3.11 or 3.12. Install PyTorch for your machine first, then the rest, then the patched PQuantML:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple   # or cu126, cu128, cpu
pip install -r requirements.txt
python scripts/setup_pquantml.py
```

`setup_pquantml.py` clones PQuantML into `third_party/PQuantML`, checks out commit `136a347`, applies
`third_party/pquantml.patch`, checks the result against a fixed tree hash and installs it with `pip install -e`. The
patch adds the folded convolution and BatchNorm layer from PQuantML's branch `add-batchnormdense-layers` and the
source changes this project builds on. PQuantML runs Keras on the PyTorch backend, so TensorFlow is not needed; the scripts
set `KERAS_BACKEND=torch` themselves.

## Data

The [Jet-SSD dataset](https://doi.org/10.5281/zenodo.4883651) (CC BY 4.0): simulated proton collisions with 50 pileup
interactions in a Delphes simulation of the CMS Phase-2 detector, as 340 × 360-cell images with three channels.

```bash
python scripts/download_data.py    # 6.1 GB into data/raw/jet_ssd/, MD5-checked, resumable
python scripts/prepare_data.py     # 3.7 GB into data/processed/jet_ssd_v1/
```

The training and validation files store every event three times. The default split (`data.scheme: dedup`) keeps
each event once: 30,000 training, 12,000 validation and 90,000 test events.

## Evaluate a trained model

```bash
python scripts/evaluate.py checkpoints/ssd-p-hw-x050-q8-kd-j-fixed-pdp50 --split val --score softmax
```

This scores the shipped `model.pt` with the standard AP and with PFJet-SSD's own evaluator, prints a table and writes
`checkpoints/<run>/eval/`. Use `--split test` for the test split and `--limit 2000` for a quick check. In Python:

```python
from pfjetlite.ssd.export import load_exported_ssd

model, cfg, info = load_exported_ssd("checkpoints/ssd-p-hw-x050-q8-kd-j-fixed-pdp50")  # eval mode
loc, cls, reg = model(x)   # x: (batch, 3, 340, 360), scaled as cfg.data.norm says
```

`pfjetlite.ssd.data.make_ssd_dataset` builds inputs with the right scaling, and `scripts/evaluate.py` shows the whole
path from events to detections and AP.

## Reproduce the models

Each run is one command. Outputs go to `runs/<name>/`.

```bash
python scripts/train.py --config configs/<name>.yaml
```

Train in this order, since later runs start from earlier ones (`compress.init`, `distill.teacher`):

1. `ssd-p-baseline`, then `python scripts/recalibrate_bn.py runs/ssd-p-baseline --checkpoint last`.
   The shipped baseline is the recalibrated `last-bn` checkpoint.
2. `ssd-j-hw`: the float teacher.
3. `ssd-p-hw-eca`: P-hw in float.
4. `ssd-p-hw-x050`, `ssd-p-hw-x035`, `ssd-p-hw-x025`, `ssd-p-hw-x015`: the narrow floats.
5. `ssd-p-hw-q8-nodb`: Q4b, 8-bit at full width.
6. `ssd-p-hw-x0{50,35,25,15}-q8-kd-j-fixed-e50`: the narrow 8-bit networks.
7. `ssd-p-hw-x050-q8-kd-j-fixed-pdp50`, `ssd-p-hw-x035-q8-kd-j-fixed-pdp40`, `ssd-p-hw-x035-q8-kd-j-fixed-pdp40-e100`
   (target A), `ssd-p-hw-x025-q8-kd-j-fixed-pdp60-e100` (target B), and
   `ssd-p-hw-x035-q8-kd-j-fixed-pdp40-early10-e100` (10-bit early lanes, for comparison): the pruned networks. They
   write `final-small.pt`, the network without its pruned channels.
8. `ssd-p-hw-x050-mixed-w4b1to4-kd-j-fixed-e50-fscale`: 4-bit weights in blocks 1–4 of the half-width network. Its
   header shows the setting for 4-bit data lanes as well.
9. `ssd-p-hw-x035-q8-kd-j-fixed-pdp40-feature`: the pruned 0.35× network with spatial attention distillation of the
   backbone output added (`distill.feature_weight=1`); its control sets `distill.feature_weight=0`. With seed 0 it
   scores 0.8982 against 0.8988 for the control, both chosen among the fine-tuning epochs: no gain.
10. `ssd-p-hw-x035-q8-kd-x050-fixed-pdp40`: the same pruned 0.35× network taught by the 8-bit half-width model
    (`distill.teacher=checkpoints/ssd-p-hw-x050-q8-kd-j-fixed-e50/model.pt`) instead of J-hw, a teacher assistant;
    `ssd-p-hw-x035-q8-kd-j-fixed-pdp40-t4` keeps J-hw at temperature 4 (`distill.temperature=4`). Both use
    `compress.calibration_batches=256`. Over 3 seeds the smaller teacher gives 0.8869 ± 0.0077 against
    0.9003 ± 0.0074 with J-hw; temperature 4 gives 0.8999 against 0.8988 with seed 0, no effect.

Settings can be overridden on the command line as `section.key=value`. Seeds 1 and 2 add
`run.seed=1 run.name=<name>-s1`, and a compressed run then also starts from the matching float seed with
`compress.init=<float run>-s1/checkpoints/best.pt`. A compressed run can also start from a shipped model:

```bash
python scripts/train.py --config configs/ssd-p-hw-x050-q8-kd-j-fixed-e50.yaml \
    compress.init=checkpoints/ssd-p-hw-x050/model.pt distill.teacher=checkpoints/ssd-j-hw/model.pt
```

On one A100 GPU a float run takes 4 to 8 hours and a compressed run 4.5 to 8 hours (15 for the 100-epoch run). To check an installation first:

```bash
python scripts/train.py --config configs/smoke.yaml       # float, a few batches, about a minute on a CPU
python scripts/train.py --config configs/smoke-qat.yaml   # 8-bit, distillation and pruning, starting from shipped models
```

Other tools:

| Script | Purpose |
|---|---|
| `compare_runs.py` | compare runs with reference runs, using the 0.005 mAP noise threshold |
| `ptq_sensitivity.py` | round a trained float model to fixed point one part at a time, without training |
| `export_channels.py` | rebuild a pruned checkpoint without its removed channels |
| `export_run.py` | copy a finished run into `checkpoints/` |
| `final_model_example.py` | the shortest path to a deployable model: load a checkpoint, apply PQuantML's final compression, run it on a batch from the data loader |
| `compress_for_fpga.py` | write a run's final compressed network for hardware: the weights after final compression and without pruned channels, the bits of every layer and activation lane, and reference inputs with the outputs a port must reproduce; `--fpga-set --out deploy` writes the five models chosen for the FPGA tests (seed 0, 4- and 8-bit, 4.2k–31.2k parameters) with an index |
| `bundle_deploy.py` | make such a folder self-contained (the code that loads the networks, a script that checks each against its reference outputs, setup steps) and zip it |
| `plot_run.py` | training curves of a run |
| `summarize_checkpoints.py` | rebuild `checkpoints/index.csv` |

## Checkpoints

`checkpoints/index.csv` has one row per run, with its width, bits, pruned fraction, teacher, seed, epochs,
parameters, bit operations and validation mAP. A run's name lists its settings:

| Part | Meaning |
|---|---|
| `p`, `j` | PFJet-SSD's pruned widths (P) or its released, ten times larger widths (J) |
| `hw`, `hw-eca` | hardware-friendly: log(1 + E) input, ReLU, no L2 normalisation; `hw-eca` keeps the attention gate |
| `x050` … `x015` | every width scaled by 0.50 … 0.15 |
| `q8`, `w6a8`, `w4a8`, … | trained at 8 bits, or at the named weight and activation bits |
| `mixed-w4b1to4`, `mixed-w4b5` | 4-bit weights in blocks 1–4, or in blocks 5–8 and the heads; 8 bits elsewhere |
| `a4b4` | 4-bit activations from block 4 on |
| `fscale` | quantizer ranges on a float scale instead of powers of two |
| `nodb` | DropBlock off during quantization-aware training |
| `kd-j` | distilled from the float teacher J-hw |
| `kd-x050` | distilled from the 8-bit half-width model `ssd-p-hw-x050-q8-kd-j-fixed-e50` |
| `t4` | distillation temperature 4 instead of 2 |
| `fixed` | activation ranges calibrated once and then fixed |
| `pdp40`, `pdp50`, `pdp60`, … | 40, 50, 60 … % of the pointwise channels pruned with PDP |
| `e50`, `e100` | 50 or 100 epochs of quantization-aware training |
| `early10` | 10-bit activations before the second pooling layer |
| `feature`, `control` | spatial attention distillation added to the output distillation, or the same run without it |
| `s0`, `s1`, `s2` | seed 0, 1 or 2; no suffix is seed 0 |

`model.pt` is the checkpoint with the best validation mAP (`best`). For pruned runs it is the exported network
(`final-small`), and for float runs trained before BatchNorm recalibration it is `last-bn`. Nine runs ship their
metrics only. `provenance.json` gives the library versions and GPU of each run.

## Tests

```bash
python scripts/run_tests.py            # all tests; those that need the data skip without it
python scripts/run_tests.py --fast     # skip the slow ones
```

## External code, data and models

- PFJet-SSD: A. A. Pol et al., *Lightweight Jet Reconstruction and Identification as an Object Detection Task*,
  *Mach. Learn.: Sci. Technol.* 3 (2022) 025016,
  [arXiv:2202.04499](https://arxiv.org/abs/2202.04499). The network, its loss and its evaluator are reimplemented here.
- Jet-SSD: A. A. Pol et al., *Jet Single Shot Detection*, [arXiv:2105.05785](https://arxiv.org/abs/2105.05785), and its dataset,
  [doi:10.5281/zenodo.4883651](https://doi.org/10.5281/zenodo.4883651) (CC BY 4.0).
- PQuantML (Apache-2.0), [github.com/cern-nextgen/PQuantML](https://github.com/cern-nextgen/PQuantML), with HGQ2 and
  Keras 3; patched as described above.
- PyTorch, NumPy, h5py, Matplotlib (see `requirements.txt`).

The models were trained on CERN's machine-learning service and on EPFL's GPU clusters.

## License

Copyright 2026 Andrii Negrub, Kenza Hassayoune and Nada El Ghannouchi.

- **Code** (`src/`, `scripts/`, `tests/`, `configs/`, `third_party/pquantml.patch`): [Apache License 2.0](LICENSE), the
  license of PQuantML, whose code the patch changes. See [NOTICE](NOTICE).
- **Trained models and images** (`checkpoints/`, `assets/`): [CC BY 4.0](LICENSE-CC-BY-4.0), the license of the
  Jet-SSD dataset they come from. Use them freely; credit the authors above and cite the dataset.
