# Google Isolated Sign Language Recognition

> **Archived.** This was an early exploration (December 2025) on Kaggle's
> [Google – Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs) data.
> The work continues in [Sign-Language-Translation](https://github.com/shravnchandr/Sign-Language-Translation),
> signer-independent recognition research tested on people the model never saw, and ships in the live
> [ASL Guide](https://github.com/shravnchandr/ASL-App) app.

## The data

94,477 short videos of **250 isolated ASL signs**, recorded by 21 signers, already converted to
MediaPipe Holistic landmarks: 543 points per frame across the face, the body pose and both hands.
Download it from the competition page into `Kaggle_Data/`. It isn't redistributed here, and the
folder is gitignored.

## What's here

The idea was to describe each sign with hand-crafted motion and shape features, rather than feed
raw coordinates to a model, then classify the sequence with an LSTM.

**Features** (about 260–280 per frame; the full rationale is in `Claude_Code/features.md`):

| Group | Count | Captures |
|---|---:|---|
| Motion per joint | ~180 | speed, velocity, direction (yaw and pitch), acceleration, jerk and path curvature over ~20 key joints |
| Joint angles | ~12 | elbow, shoulder, hip, knee and spine angles, and how fast they change |
| Pairwise distances | ~9 | hand shapes and body proportions |
| Relative positions | ~50 | where the hands are relative to the face and body |
| Symmetry | ~6 | left–right balance between the hands |

**Model:** a 2-layer LSTM (hidden size 128, dropout 0.3) in PyTorch, with packed variable-length
sequences, a learning-rate schedule on plateau and early stopping.

| File | Role |
|---|---|
| `data_playground.py` / `.ipynb` | Loading and inspecting the sequences and sign labels |
| `features_extraction.py`, `feature_extraction.ipynb` | First version of the motion features (wrist trajectories) |
| `Claude_Code/feature_extraction_v1.py`, `v2.py` | The full feature set above, written with Claude Code |
| `main_gemini.py` | A batch feature-extraction pipeline over all sequences, written with Gemini |
| `lstm_model_training.py` | The LSTM classifier and training loop |

This stage didn't reach a validated score. The research repository above replaced the
hand-crafted features with models that learn from the landmarks directly, and evaluates them on
signers held out from training.

```bash
uv sync    # Python 3.14; dependencies in pyproject.toml
```

---

Part of my [portfolio](https://shravnchandr.github.io/#research-sign) · Shravan Chandra, Machine Learning Engineer
