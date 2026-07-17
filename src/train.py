import argparse
import json
from pathlib import Path

import torch
from torch.nn import BCEWithLogitsLoss
from tqdm import tqdm
from transformers import AutoTokenizer

from evaluate import (
    RationaleDataset,
    build_model,
    calculate_metrics,
    load_config,
    make_loader,
    model_inputs,
    move_batch,
    predict,
    resolve_device,
    seed_everything,
    select_threshold,
    write_evaluation,
)
from losses import QualityAwareAlignmentLoss, compute_training_loss


def validate_config(config):
    required = [
        "dataset",
        "data_dir",
        "backbone",
        "max_length",
        "batch_size",
        "epochs",
        "early_stopping_patience",
        "learning_rate",
        "weight_decay",
        "lambda_judge",
        "lambda_use",
        "lambda_align",
        "alignment",
        "class_weight",
        "checkpoint_metric",
        "threshold_metric",
        "training_seed",
        "output_dir",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("Configuration is missing {}".format(missing))
    alignment_required = [
        "objective",
        "temperature",
        "pooling",
        "target",
        "quality_source",
        "quality_threshold",
        "class_balance",
        "projection_dim",
        "warmup_epochs",
    ]
    missing_alignment = [
        key for key in alignment_required if key not in config["alignment"]
    ]
    if missing_alignment:
        raise ValueError("Alignment configuration is missing {}".format(missing_alignment))
    if config["alignment"]["objective"] != "quality_supervised":
        raise ValueError("This release implements the paper's quality_supervised objective")
    if config["alignment"]["quality_source"] != "predicted":
        raise ValueError("This release expects predicted rationale-quality scores")


def classification_loss(config, class_counts, device):
    class_weight = config["class_weight"]
    mode = class_weight.get("mode", "none")
    if mode == "none":
        return BCEWithLogitsLoss()
    if mode != "auto":
        raise ValueError("class_weight.mode must be none or auto")
    real_count = float(class_counts[0])
    fake_count = float(class_counts[1])
    if fake_count <= 0:
        raise ValueError("Training data contains no fake examples")
    scale = float(class_weight.get("scale", 1.0))
    pos_weight = torch.tensor([real_count / fake_count * scale], device=device)
    return BCEWithLogitsLoss(pos_weight=pos_weight)


def checkpoint_score(metrics, key):
    if key not in metrics:
        raise ValueError("Unsupported checkpoint metric: {}".format(key))
    return float(metrics[key])


def train_one_epoch(
    model,
    loader,
    optimizer,
    config,
    device,
    classification_criterion,
    alignment_criterion,
    epoch,
    disable_usefulness,
):
    model.train()
    totals = {
        "total": 0.0,
        "classification": 0.0,
        "judgment": 0.0,
        "usefulness": 0.0,
        "alignment": 0.0,
    }
    steps = 0
    alignment_active = epoch >= int(config["alignment"]["warmup_epochs"])
    for batch in tqdm(loader, desc="train epoch {}".format(epoch + 1)):
        batch = move_batch(batch, device)
        outputs = model(**model_inputs(batch, config, disable_usefulness))
        losses = compute_training_loss(
            outputs,
            batch,
            classification_criterion,
            alignment_criterion,
            config["lambda_judge"],
            config["lambda_use"],
            config["lambda_align"],
            alignment_active,
        )
        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()
        for key in totals:
            totals[key] += float(losses[key].detach().cpu())
        steps += 1
    return {key: value / max(steps, 1) for key, value in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser(description="Train the paper implementation of LLM-RIN.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--disable_judgment_loss", action="store_true")
    parser.add_argument("--disable_usefulness", action="store_true")
    parser.add_argument("--disable_contrastive", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.backbone:
        config["backbone"] = args.backbone
    if args.disable_judgment_loss:
        config["lambda_judge"] = 0.0
    if args.disable_usefulness:
        config["lambda_use"] = 0.0
    if args.disable_contrastive:
        config["lambda_align"] = 0.0
    validate_config(config)

    data_dir = Path(config["data_dir"])
    paths = {split: data_dir / "{}.json".format(split) for split in ("train", "val", "test")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing processed data files: {}".format(missing))
    if args.dry_run:
        print(json.dumps(config, indent=2, ensure_ascii=False))
        print("Configuration and data paths are valid.")
        return

    device = resolve_device(args.device)
    seed_everything(int(config["training_seed"]))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    train_dataset = RationaleDataset(paths["train"])
    validation_dataset = RationaleDataset(paths["val"])
    test_dataset = RationaleDataset(paths["test"])
    class_counts = train_dataset.class_counts()

    tokenizer = AutoTokenizer.from_pretrained(config["backbone"], use_fast=True)
    train_loader = make_loader(train_dataset, tokenizer, config, shuffle=True)
    validation_loader = make_loader(validation_dataset, tokenizer, config)
    test_loader = make_loader(test_dataset, tokenizer, config)

    model = build_model(config, device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    classification_criterion = classification_loss(config, class_counts, device)
    alignment_criterion = QualityAwareAlignmentLoss(
        temperature=config["alignment"]["temperature"],
        quality_threshold=config["alignment"]["quality_threshold"],
        class_balance=config["alignment"]["class_balance"],
        class_counts=class_counts,
    )

    best_score = float("-inf")
    stale_epochs = 0
    history = []
    checkpoint_path = output_dir / "best_checkpoint.pt"
    for epoch in range(int(config["epochs"])):
        train_losses = train_one_epoch(
            model,
            train_loader,
            optimizer,
            config,
            device,
            classification_criterion,
            alignment_criterion,
            epoch,
            args.disable_usefulness,
        )
        _, validation_labels, validation_scores = predict(
            model,
            validation_loader,
            config,
            device,
            disable_usefulness=args.disable_usefulness,
        )
        validation_metrics = calculate_metrics(validation_labels, validation_scores, 0.5)
        current_score = checkpoint_score(validation_metrics, config["checkpoint_metric"])
        history.append(
            {
                "epoch": epoch + 1,
                "train_losses": train_losses,
                "validation_metrics": validation_metrics,
            }
        )
        print(json.dumps(history[-1], indent=2, ensure_ascii=False))

        if current_score > best_score:
            best_score = current_score
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "class_counts": class_counts,
                    "epoch": epoch + 1,
                    "validation_score": best_score,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= int(config["early_stopping_patience"]):
                break

    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    _, validation_labels, validation_scores = predict(
        model,
        validation_loader,
        config,
        device,
        disable_usefulness=args.disable_usefulness,
    )
    selected_threshold = select_threshold(validation_labels, validation_scores, config)
    source_ids, test_labels, test_scores = predict(
        model,
        test_loader,
        config,
        device,
        disable_usefulness=args.disable_usefulness,
    )
    test_metrics = write_evaluation(
        output_dir / "evaluation",
        source_ids,
        test_labels,
        test_scores,
        selected_threshold,
        config,
    )
    print("checkpoint: {}".format(checkpoint_path))
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
