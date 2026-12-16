# Final compressed network

From `model.pt` (epoch 41, logged standard val mAP 0.9058424438839655); final compression: applied; no channels to remove (the config has no pruning; a `final-small` checkpoint has had its export).

- Parameters 17,282 (16,925 non-zero), BOPs 1.056e+10, weight memory 130.7 kbit, EBOPs 1.239e+08
- Bits: weights 8, data 8, input 8, biases 16, scale pow2

## Files

| File | What |
|---|---|
| `model_final.pt` | the network, loadable with the repository (below) |
| `config.yaml` | its config: widths, bits per group, data scaling |
| `layers.json` | every convolution (shape, weight and input bits, non-zero weights, BOPs), every data lane's [k, i, f] (sign, integer and fraction bits), totals |
| `weights.npz` | every convolution's deployed weight and bias (`<layer>.weight`, `<layer>.bias`) and its weight quantizer's [k, i, f] per output channel (`<layer>.weight_kif`) |
| `reference.npz` | `x`: 16 input images [3, 340, 360], already scaled; `loc`, `cls`, `reg`: the outputs the network gives on them {'loc': [16, 2024, 2], 'cls': [16, 2024, 4], 'reg': [16, 2024, 1]} |

## Load it

```python
from pfjetlite.ssd.train import load_ssd_checkpoint  # KERAS_BACKEND=torch, the repository's corrected PQuantML
model, cfg = load_ssd_checkpoint('model_final.pt', 'cpu')
loc, cls, reg = model.eval()(x, with_aux=False)
```

A port is correct when it gives `reference.npz`'s outputs on its inputs.

## Inputs

Three channels (EFlowTrack, EFlowPhoton, EFlowNeutralHadron) on the 340 × 360 η × φ grid, each cell's energy scaled by `log1p` (`pfjetlite.ssd.data.normalise`). The dataset does it: `pfjetlite.ssd.data.make_ssd_dataset(root, scheme, split, channels, norm=..., ...)` returns (image, jets) pairs; `scripts/evaluate.py` shows the path from events to detections and AP.

## Outputs

One prediction per cell of the last grid (44 × 46 = 2,024 cells, one 46 × 46-pixel anchor each): `loc` the box centre's shift from the anchor (Δη, Δφ), `cls` 4 class scores (background, top, W/Z, H; softmax), `reg` the jet's pT. Detection (score threshold, NMS) runs after the network: `pfjetlite.ssd.boxes.detect`.

## Edge cases

- Folded Conv+BN: the BatchNorm is inside the weights and biases; the biases are stored at 16 bits.
- Structured pruning acts on the pointwise (1 × 1) folds only (and the stem with `prune: pointwise_stem`): never the depthwise folds, the heads or ECA; the last backbone fold feeds the neck and is kept whole. A pruned channel is removed together with the depthwise channel that reads it.
- Weights rounded to zero stay in the tensors: `layers.json` gives the non-zero count per layer, which BOPs count.
- A data lane's [k, i, f] holds for the whole tensor (fixed during training: `dynamic: never`), a weight lane's per output channel. With `scale: float` the step is not a power of two: the grid is max|w| / (2^(b−k) − 1) per channel.
