# Final compressed networks

One folder per network, each with its own README (files, how to load it, inputs, outputs). A port of a network is correct when it gives its `reference.npz` outputs on its inputs.

| Folder | Run | Parameters (non-zero) | BOPs | Weight memory | Bits (weights / data / biases) | PDP target | Steps | val mAP on 2000 events, final network |
|---|---|---:|---:|---:|---|---:|---|---:|
| `x025-pdp60-w8a8/` | `ssd-p-hw-x025-q8-kd-j-fixed-pdp60-e100` | 4,207 (4,118) | 3.020e+09 | 31.4 kbit | 8 / 8 / 16 | 60% | power of two | 0.8740 |
| `x035-pdp40-w8a8/` | `ssd-p-hw-x035-q8-kd-j-fixed-pdp40-e100` | 9,752 (9,469) | 6.422e+09 | 72.6 kbit | 8 / 8 / 16 | 40% | power of two | 0.9208 |
| `x050-pdp50-w8a8/` | `ssd-p-hw-x050-q8-kd-j-fixed-pdp50` | 13,120 (12,767) | 8.826e+09 | 98.4 kbit | 8 / 8 / 16 | 50% | power of two | 0.9222 |
| `x035-w8a8/` | `ssd-p-hw-x035-q8-kd-j-fixed-e50` | 17,282 (16,925) | 1.056e+10 | 130.7 kbit | 8 / 8 / 16 | — | power of two | 0.9207 |
| `x050-w4b1to4-fscale/` | `ssd-p-hw-x050-mixed-w4b1to4-kd-j-fixed-e50-fscale` | 31,245 (29,545) | 1.321e+10 | 205.7 kbit | 4/8 by group / 8 / 16 | — | float (a multiplier per channel) | 0.9279 |

A run name without `-s1` or `-s2` is seed 0. With power-of-two steps (`scale: pow2`) a value is an integer times 2^-f; with the float scale the step is max|w| / (2^(b-k) - 1) per channel (each network's README, Edge cases). Bits by group: the groups are the stem, blocks 1-8 and the heads, as in `config.yaml` (`compress.group_weight_bits`). To load `model_final.pt` in PyTorch, use the PFJet-Lite repository with its patched PQuantML (`python scripts/setup_pquantml.py`). A port that does not use PyTorch needs only `weights.npz`, `layers.json` and `reference.npz`.

Made with `scripts/compress_for_fpga.py` of PFJet-Lite; `models.csv` holds the same table.

## Setup and check

Everything needed is in this folder: `code/` holds the PFJet-Lite code that loads the networks (see
`code/VERSION.txt`), so the public repository is not needed. In the repository, `code/` and `check_packages.py`
are left out of git: `python scripts/bundle_deploy.py deploy` writes them and zips the folder as `deploy.zip`. Python 3.11 or 3.12, and `git` for the PQuantML build:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
                                          # (or the cu126/cu128/cu130 index for a GPU)
pip install -r code/requirements.txt
python code/scripts/setup_pquantml.py      # clones PQuantML 136a347, applies code/third_party/pquantml.patch, installs it
python check_packages.py                   # loads each network and compares its outputs with reference.npz
```

`check_packages.py` prints `identical` for each network that loads and reproduces its reference outputs. The
references were made on a CPU, and all five networks give them exactly there, with 1 to 8 threads and batches of 1
or 16. On other hardware the float-scale network may differ in a few values: a step that is not a power of two can
put a value on a rounding edge, where the order of float operations decides. The power-of-two networks should not
differ anywhere.
