# DPI Crowd Surveillance — Proposed Work (Dummy Implementation)

Skeleton PyTorch implementation of the three ArcFace loss enhancements proposed in
Chapter 3 of *MTech_Synopsis_DPI_Crowd_Surveillance*. Each module modifies only the
ArcFace loss stage of an InsightFace-style pipeline — detection, alignment, backbone,
and similarity search are left untouched.

| Module | Gap addressed | Idea | Equations |
|---|---|---|---|
| `src/daam.py` | Gap I | Per-sample angular margin that grows with recognition difficulty | (6)-(8) |
| `src/cwer.py` | Gap II | Learnable per-dimension importance weights on the 512-d embedding | (9)-(13) |
| `src/gpma.py` | Gap III | EMA class prototypes that resist manifold drift under distribution shift | (14)-(16) |
| `src/combined_loss.py` | I + II + III | Unified loss applying CWER re-weighting, then DAAM's margin and GPMA's penalty | (17) |

`src/demo.py` wires a dummy backbone and the combined loss into a short synthetic
training loop (random tensors, no real dataset) just to prove the objective is
differentiable and trainable end to end.

## Usage

```bash
pip install -r requirements.txt
python src/demo.py
```

Each module also runs standalone with a tiny synthetic batch:

```bash
python src/daam.py
python src/cwer.py
python src/gpma.py
python src/combined_loss.py
```

## Status

This is placeholder/dummy code for the proposed-work section only — it has not been
trained or evaluated on the real benchmarks (LFW, CPLFW, CFP-FP, IJB-C) referenced in
the synopsis. Chapter 4 of the synopsis covers the actual implementation and results.
