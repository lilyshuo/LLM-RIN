# LLM-RIN

This repository provides the core implementation for the paper:

**Reasoning-Aware Fake Review Detection via Contextual Integration of Large Language Model-Generated Rationales**

## Contents

The repository contains:

- the core LLM-RIN model and loss functions;
- training and evaluation entry points;
- paper-aligned configurations for YelpZip and YelpNYC-20K;
- the motivational-intent and commonsense-plausibility prompts;
- instructions for preparing the processed JSON splits.

## Environment

```bash
pip install -r requirements.txt
```

The experiments use Python 3.10, PyTorch 1.11.0, Transformers 4.26.0, and scikit-learn 1.2.1.

## Data

The Yelp datasets are not redistributed because of data-access and licensing restrictions. Obtain the source datasets from their original providers and organize the processed files according to [`data/README.md`](data/README.md).

YelpNYC and YelpChi are different benchmarks. The external configuration in this repository is for **YelpNYC-20K**. LLM-generated rationales are not redistributed; the exact prompt templates are provided in `prompts/`.

## Training

YelpZip:

```bash
bash scripts/run_yelpzip.sh
```

YelpNYC-20K:

```bash
bash scripts/run_yelpnyc20k.sh
```

The paper-facing YelpZip setting uses `lambda_judge=1.0`, `lambda_use=1.5`, `lambda_align=0.05`, temperature 0.1, mean pooling, batch size 64, learning rate `5e-5`, weight decay `5e-5`, and maximum sequence length 170. The validation PR-AUC selects the checkpoint.

Component removals can be run without maintaining separate configuration files:

```bash
python src/train.py --config configs/yelpzip.yaml --disable_judgment_loss
python src/train.py --config configs/yelpzip.yaml --disable_usefulness
python src/train.py --config configs/yelpzip.yaml --disable_contrastive
```

## Evaluation

```bash
python src/evaluate.py \
  --config configs/yelpzip.yaml \
  --checkpoint path/to/checkpoint.pt
```

The decision threshold is selected on the validation split according to Macro-F1 and then applied once to the test split. Evaluation writes `metrics.json`, `predictions.json`, `pr_curve.csv`, and `threshold_sweep.csv`.

## Notes

Rationales are generated offline and cached before classifier training. No LLM API call is made during classifier-stage training or inference.

The configuration files retain all settings required to reproduce the corresponding runs, including alignment and class-weighting details that are intentionally not duplicated throughout this README.
