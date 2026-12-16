# Spatial Attention Feature Distillation

## Method

Training-only spatial attention transfer using
L2-normalized channel-averaged squared activations.
Supports different teacher and student channel widths
without introducing additional inference parameters.

## Experimental setup

- Student: 0.35x Jet-SSD
- Quantization: W8A8
- PDP pruning: 40%
- Training: 50 epochs
- Seed: 0
- Feature loss weight: 0 (control), 1 (feature)

## Results

| Metric | Control | Feature KD |
|---|---:|---:|
| Peak intermediate mAP | 89.8767% | 90.0693% |
| Final compact mAP | 89.8767% | 89.8161% |
| Parameters | 9732 | 9747 |
| EBOPs | 92125840 | 91753920 |
| MACs | 101488239 | 99971530 |
| Final validation loss | 4.7576 | 4.7294 |

## Conclusion

Feature distillation slightly reduced validation loss
and computational cost, but did not improve final mAP.

The control retains class, localization and pT
distillation, disabling only feature-level transfer.

## Limitations

Single-seed comparison with different recorded
PQuantML revisions and training resumption conditions.
The results do not establish a causal effect.

## Validation

Both compact checkpoints successfully loaded and
passed a synthetic CPU inference test in PFJet-Lite.
Reported mAP values come from the CERN training runs,
not from a new local evaluation.
