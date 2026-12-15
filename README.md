# PFJet-Lite

Small fixed-point versions of the PFJet-SSD jet detector. Code and trained models for *Narrower, Then Quantized: Compressing PFJet-SSD to 8 Bits Without Losing Accuracy*
(EPFL CS-433, Project 2, 2026; A. Negrub, K. Hassayoune, N. El Ghannouchi).

[PFJet-SSD](https://arxiv.org/abs/2202.04499) is a single-shot detector that finds jets in calorimeter images of
LHC collisions and labels them as top quark, W/Z boson or Higgs boson. We compress it to 8-bit fixed point with
[PQuantML](https://github.com/cern-nextgen/PQuantML), and make it smaller by narrowing, pruning and distillation. This
repository holds the code for every step and the weights of every run in the paper.

| Model (all 8-bit except the first two) | Parameters | BOPs | Val mAP | Test mAP |
|---|---:|---:|---:|---:|
| P, float (corrected PFJet-SSD baseline) | 111,228 | 1.1e12 | 0.909 ± 0.002 | 0.908 ± 0.003 |
| P-hw, float (input, activations changed) | 109,434 | 1.1e12 | 0.909 ± 0.006 | 0.909 ± 0.006 |
| Q4b: P-hw at W8A8 | 107,768 | 6.5e10 | 0.913 ± 0.006 | 0.911 ± 0.005 |
| 0.5× width | 31,245 | 1.9e10 | 0.915 ± 0.003 | 0.911 ± 0.002 |
| **0.5× width, 4-bit weights in blocks 1–4** | 31,245 | 1.3e10 | 0.915 ± 0.002 | 0.911 ± 0.002 |
| **0.5× width, pruned 50 % (main model)** | 13,180 | 9.0e9 | 0.907 ± 0.002 | 0.904 ± 0.001 |
| 0.35× width, pruned 40 %, 10-bit early lanes, 100 epochs | 9,799 | 7.0e9 | 0.904 ± 0.006 | 0.901 ± 0.007 |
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
checkpoints/   203 trained runs: config, per-epoch metrics, summary, provenance and model.pt; index.csv lists them
tests/         pytest suite (data, model, evaluators, conversion, pruning export)
third_party/   pquantml.patch: our changes to PQuantML
```

## Setup

Python 3.11 or 3.12. Install PyTorch for your machine first, then the rest, then the patched PQuantML:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # or cu126, cu128, cpu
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
loc, cls, reg = model(x)   # x: (batch, 3, 352, 480), scaled as cfg.data.norm says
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
7. `ssd-p-hw-x050-q8-kd-j-fixed-pdp50`, `ssd-p-hw-x035-q8-kd-j-fixed-pdp40`, `ssd-p-hw-x035-q8-kd-j-fixed-pdp40-early10-e100`:
   the pruned networks. They write `final-small.pt`, the network without its pruned channels.
8. `ssd-p-hw-x050-mixed-w4b1to4-kd-j-fixed-e50-fscale`: 4-bit weights in blocks 1–4 of the half-width network. Its
   header shows the setting for 4-bit data lanes as well.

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
| `fixed` | activation ranges calibrated once and then fixed |
| `pdp50` | 50 % of the pointwise channels pruned with PDP |
| `e50`, `e100` | 50 or 100 epochs of quantization-aware training |
| `early10` | 10-bit activations before the second pooling layer |
| `s1`, `s2` | seed 1 or 2; no suffix is seed 0 |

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
