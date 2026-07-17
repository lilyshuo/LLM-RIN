import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from model import LLMRIN


LABELS = {
    "real": 0,
    "fake": 1,
    "genuine": 0,
    "truthful": 0,
    "recommended": 0,
    "deceptive": 1,
    "filtered": 1,
    0: 0,
    1: 1,
}
JUDGMENTS = {"real": 0, "fake": 1, "other": 2, 0: 0, 1: 1, 2: 2}
REQUIRED_FIELDS = (
    "content",
    "label",
    "td_rationale",
    "cs_rationale",
    "td_pred",
    "cs_pred",
    "td_acc",
    "cs_acc",
)


def load_config(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RationaleDataset(Dataset):
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("r", encoding="utf-8") as handle:
            records = json.load(handle)
        if not isinstance(records, list) or not records:
            raise ValueError("{} must contain a non-empty JSON list".format(self.path))

        self.records = []
        for index, item in enumerate(records):
            missing = [field for field in REQUIRED_FIELDS if field not in item]
            if missing:
                raise ValueError(
                    "{} record {} is missing {}".format(self.path, index, missing)
                )
            try:
                label = LABELS[item["label"]]
                motivation_pred = JUDGMENTS[item["td_pred"]]
                commonsense_pred = JUDGMENTS[item["cs_pred"]]
            except KeyError as error:
                raise ValueError(
                    "{} record {} contains unsupported label {}".format(
                        self.path, index, error
                    )
                ) from error
            self.records.append(
                {
                    "source_id": item.get("source_id", item.get("id", index)),
                    "content": str(item["content"]),
                    "motivation": str(item["td_rationale"]),
                    "commonsense": str(item["cs_rationale"]),
                    "label": label,
                    "motivation_pred": motivation_pred,
                    "commonsense_pred": commonsense_pred,
                    "motivation_acc": int(item["td_acc"]),
                    "commonsense_acc": int(item["cs_acc"]),
                }
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]

    def class_counts(self):
        return {
            0: sum(record["label"] == 0 for record in self.records),
            1: sum(record["label"] == 1 for record in self.records),
        }


class RationaleCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def _encode(self, texts):
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        return encoded["input_ids"], encoded["attention_mask"]

    def __call__(self, records):
        content_ids, content_mask = self._encode([row["content"] for row in records])
        motivation_ids, motivation_mask = self._encode(
            [row["motivation"] for row in records]
        )
        commonsense_ids, commonsense_mask = self._encode(
            [row["commonsense"] for row in records]
        )
        return {
            "source_ids": [row["source_id"] for row in records],
            "content_ids": content_ids,
            "content_mask": content_mask,
            "motivation_ids": motivation_ids,
            "motivation_mask": motivation_mask,
            "commonsense_ids": commonsense_ids,
            "commonsense_mask": commonsense_mask,
            "labels": torch.tensor([row["label"] for row in records], dtype=torch.long),
            "motivation_pred": torch.tensor(
                [row["motivation_pred"] for row in records], dtype=torch.long
            ),
            "commonsense_pred": torch.tensor(
                [row["commonsense_pred"] for row in records], dtype=torch.long
            ),
            "motivation_acc": torch.tensor(
                [row["motivation_acc"] for row in records], dtype=torch.float
            ),
            "commonsense_acc": torch.tensor(
                [row["commonsense_acc"] for row in records], dtype=torch.float
            ),
        }


def make_loader(dataset, tokenizer, config, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=shuffle,
        num_workers=0,
        collate_fn=RationaleCollator(tokenizer, config["max_length"]),
    )


def move_batch(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def model_inputs(batch, config, disable_usefulness=False):
    alignment = config["alignment"]
    return {
        "content_ids": batch["content_ids"],
        "content_mask": batch["content_mask"],
        "motivation_ids": batch["motivation_ids"],
        "motivation_mask": batch["motivation_mask"],
        "commonsense_ids": batch["commonsense_ids"],
        "commonsense_mask": batch["commonsense_mask"],
        "pooling": alignment["pooling"],
        "alignment_target": alignment["target"],
        "disable_usefulness": disable_usefulness,
    }


def calculate_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= float(threshold)).astype(int)
    result = {
        "threshold": float(threshold),
        "auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "fake_f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "fake_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "fake_precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
    }
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    result["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return result


def threshold_values(config):
    start = float(config.get("threshold_min", 0.05))
    stop = float(config.get("threshold_max", 0.95))
    step = float(config.get("threshold_step", 0.01))
    count = int(round((stop - start) / step))
    return [round(start + index * step, 10) for index in range(count + 1)]


def build_threshold_sweep(labels, scores, config):
    return [calculate_metrics(labels, scores, threshold) for threshold in threshold_values(config)]


def select_threshold(labels, scores, config):
    metric = config.get("threshold_metric", "macro_f1")
    rows = build_threshold_sweep(labels, scores, config)
    return max(
        rows,
        key=lambda row: (
            row[metric],
            row["macro_f1"],
            row["fake_f1"],
            -abs(row["threshold"] - 0.5),
        ),
    )


@torch.no_grad()
def predict(model, loader, config, device, disable_usefulness=False):
    model.eval()
    labels = []
    scores = []
    source_ids = []
    for batch in loader:
        batch = move_batch(batch, device)
        outputs = model(**model_inputs(batch, config, disable_usefulness))
        scores.extend(torch.sigmoid(outputs["logits"]).cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())
        source_ids.extend(batch["source_ids"])
    return source_ids, labels, scores


def build_model(config, device):
    return LLMRIN(
        backbone=config["backbone"],
        projection_dim=int(config["alignment"]["projection_dim"]),
    ).to(device)


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_evaluation(output_dir, source_ids, labels, scores, threshold_row, config):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold = threshold_row["threshold"]
    metrics = calculate_metrics(labels, scores, threshold)
    metrics["threshold_selection"] = {
        "split": "validation",
        "metric": config.get("threshold_metric", "macro_f1"),
        "selected_validation_metrics": threshold_row,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    predictions = [
        {
            "source_id": source_id,
            "label": int(label),
            "score": float(score),
            "prediction": int(score >= threshold),
            "threshold": threshold,
        }
        for source_id, label, score in zip(source_ids, labels, scores)
    ]
    (output_dir / "predictions.json").write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    precision, recall, pr_thresholds = precision_recall_curve(labels, scores)
    pr_rows = []
    for index, (cur_precision, cur_recall) in enumerate(zip(precision, recall)):
        pr_rows.append(
            {
                "precision": float(cur_precision),
                "recall": float(cur_recall),
                "threshold": "" if index >= len(pr_thresholds) else float(pr_thresholds[index]),
            }
        )
    write_csv(output_dir / "pr_curve.csv", pr_rows, ["precision", "recall", "threshold"])

    sweep_rows = build_threshold_sweep(labels, scores, config)
    flat_rows = []
    for row in sweep_rows:
        flat = {key: value for key, value in row.items() if key != "confusion"}
        flat.update(row["confusion"])
        flat_rows.append(flat)
    write_csv(
        output_dir / "threshold_sweep.csv",
        flat_rows,
        [
            "threshold",
            "auc",
            "pr_auc",
            "macro_f1",
            "fake_f1",
            "fake_recall",
            "fake_precision",
            "accuracy",
            "mcc",
            "tn",
            "fp",
            "fn",
            "tp",
        ],
    )
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an LLM-RIN checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.data_dir:
        config["data_dir"] = args.data_dir
    device = resolve_device(args.device)
    seed_everything(int(config["training_seed"]))

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = build_model(config, device)
    model.load_state_dict(checkpoint["model_state"])
    tokenizer = AutoTokenizer.from_pretrained(config["backbone"], use_fast=True)

    data_dir = Path(config["data_dir"])
    validation = RationaleDataset(data_dir / "val.json")
    test = RationaleDataset(data_dir / "test.json")
    validation_loader = make_loader(validation, tokenizer, config)
    test_loader = make_loader(test, tokenizer, config)

    _, val_labels, val_scores = predict(model, validation_loader, config, device)
    selected = select_threshold(val_labels, val_scores, config)
    source_ids, test_labels, test_scores = predict(model, test_loader, config, device)
    output_dir = args.output_dir or str(Path(config["output_dir"]) / "evaluation")
    metrics = write_evaluation(
        output_dir,
        source_ids,
        test_labels,
        test_scores,
        selected,
        config,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
