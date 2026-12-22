# SafeDerm: What Do Bias Mitigation, Deferral and Conformal Calibration Buy for Skin-Tone Fairness of Dermatology Foundation Models?

Official code for **SafeDerm** (under review).

Many remedies exist for the weaker performance of dermatology models on dark skin: erasing skin tone from the representation, calibrating concept explanations, deferring uncertain cases, and conformal prediction sets. They are usually evaluated alone and with different metrics. SafeDerm chains them into 16 triage pipelines and compares them under one endpoint:

- a case is **escalated** if it is referred or flagged as possibly malignant;
- **missed malignancy (MM)**: a malignant case that is not escalated;
- **unnecessary escalation (UE)**: a non-malignant case that is escalated.

All thresholds are set on calibration data, and one small set of labeled images of skin types V-VI drives every remedy. No pipeline uses the skin type at deployment.

## Findings

Fitzpatrick17k, 16,040 images, frozen CLIP / MONET / DINOv2, no V-VI images in training, 100 labeled V-VI calibration images. CLIP:

| Pipeline | MM I-II | MM V-VI | Gap | UE |
|---|---|---|---|---|
| Plain classifier, 90% specificity | 24.8 | 32.9 | +8.0 | 9.8 |
| + deferral of 20% | 15.5 | 15.3 | -0.2 | 27.1 |
| Calibrated erasure | 26.6 | 28.3 | +1.6 | 10.1 |
| Class-conditional conformal | 9.9 | 11.7 | +1.8 | 25.3 |
| Mal-Max | 8.3 | 8.3 | 0.0 | 30.4 |
| Mal-Max-PAC | 4.9 | 3.7 | -1.2 | 44.9 |
| Erasure + deferral + Mal-Max | 9.3 | 5.8 | -3.5 | 35.7 |

- **The operating point explains most of the improvement**: 13 to 18 points less MM on types V-VI for 11 to 17 points more UE.
- **Confidence-based deferral is dominated** by a plain threshold shift of equal cost (4.1 to 7.3 points more MM on types V-VI at the same UE).
- **Calibrated erasure is the only component that moves the gap at fixed workload** (6.4 points for CLIP), by redistributing errors between groups.
- **Mal-Max meets its coverage target on average but in only 61 to 68% of calibration sets**; Mal-Max-PAC raises this to 93 to 96% with 12 to 20 points more UE.
- **Concept bottleneck models reach the same safety with up to 11 points more UE** than the black box.

## Repository structure

```
SafeDerm/
├── J01_end_to_end.ipynb         # 16 pipelines, workload matching, factorial effects, calibration budget, per-calibration-set coverage
├── J02_concept_branch.ipynb     # concept bottleneck models (zero-shot, anchored, fully supervised concepts) under the same safety layer
├── results/                     # generated: *_summary.txt, CSV, LaTeX tables (large .npz files are not tracked)
└── figures/                     # generated figures (PDF + PNG)
```

Each notebook writes `results/<name>_summary.txt` with all numbers reported in the paper. Per-fold probabilities are cached, so a notebook can be resumed.

## Requirements

```bash
conda create -n skin311 python=3.11 -y && conda activate skin311
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Tested on a single NVIDIA GTX 1080 Ti (11 GB). J01 takes about 30 to 40 minutes, J02 a few minutes.

## Data and expected layout

No images or annotations are redistributed here. Request [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) and [SkinCon](https://skincon-dataset.github.io/) from their authors.

```
skin/
├── FairDerm/data/               # meta.csv, summary.json, skincon_concepts.csv, features/img_{clip_l14,monet,dinov2_l}.npy
├── ToneCon/results/             # c02/scores_{monet,clip_l14}.npz and c04/concepts_{monet,clip_l14}.npz (needed by J02 only)
└── SafeDerm/                    # this repository
```

`../FairDerm/data` holds the cleaned metadata, folds and frozen features; `../ToneCon/results` holds the concept scores. Both are produced by the corresponding data-preparation and concept notebooks.

## Citation

```bibtex
@article{huang2027safederm,
  title   = {SafeDerm: What Do Bias Mitigation, Deferral and Conformal Calibration Buy for Skin-Tone Fairness of Dermatology Foundation Models?},
  author  = {Huang, Cheng and Li, Yanmei and Hao, Zongbo and Chen, Anlong and Wang, Xiangxiang and Fan, Manping and Yu, Yongbin and Lin, Mao},
  journal = {Under review},
  year    = {2027}
}
```

## License

Code is released for research use. The datasets and pretrained encoders keep their own licenses.
