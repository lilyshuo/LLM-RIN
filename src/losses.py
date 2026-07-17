import torch
import torch.nn as nn
import torch.nn.functional as F


class QualityAwareAlignmentLoss(nn.Module):
    """Class-balanced cross-modal supervision with rationale-quality filtering."""

    def __init__(
        self,
        temperature=0.1,
        quality_threshold=0.3,
        class_balance="dataset",
        class_counts=None,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.quality_threshold = float(quality_threshold)
        self.class_balance = class_balance
        self.class_counts = class_counts or {0: 0, 1: 0}

    def _anchor_weights(self, labels):
        weights = torch.ones_like(labels, dtype=torch.float)
        if self.class_balance == "none":
            return weights
        if self.class_balance == "batch":
            counts = torch.bincount(labels, minlength=2).float().to(labels.device)
            present = counts > 0
            number_present = present.sum().clamp(min=1).float()
            return (labels.numel() / (number_present * counts.clamp(min=1.0)))[labels]
        if self.class_balance == "dataset":
            real_count = float(self.class_counts.get(0, 0))
            fake_count = float(self.class_counts.get(1, 0))
            if real_count <= 0 or fake_count <= 0:
                return weights
            total = real_count + fake_count
            class_weights = torch.tensor(
                [total / (2 * real_count), total / (2 * fake_count)],
                device=labels.device,
            )
            return class_weights[labels]
        raise ValueError("Unsupported class balance: {}".format(self.class_balance))

    def _directional_loss(
        self,
        anchors,
        candidates,
        labels,
        candidate_quality=None,
        anchor_quality=None,
    ):
        anchors = F.normalize(anchors, dim=-1)
        candidates = F.normalize(candidates, dim=-1)
        logits = torch.matmul(anchors, candidates.t()) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        exp_logits = torch.exp(logits)

        if candidate_quality is None:
            candidate_quality = torch.ones(
                candidates.size(0), device=candidates.device, dtype=exp_logits.dtype
            )
        else:
            candidate_quality = candidate_quality.detach().float().clamp(0, 1)
        candidate_quality = candidate_quality * (
            candidate_quality >= self.quality_threshold
        ).float()

        same_class = labels[:, None].eq(labels[None, :]).float()
        weighted_candidates = candidate_quality.unsqueeze(0)
        positive_mass = (exp_logits * same_class * weighted_candidates).sum(dim=1)
        all_mass = (exp_logits * weighted_candidates).sum(dim=1)
        valid = (positive_mass > 0) & (all_mass > 0)
        if not valid.any():
            return anchors.sum() * 0.0

        losses = -torch.log(positive_mass.clamp(min=1e-12) / all_mass.clamp(min=1e-12))
        weights = self._anchor_weights(labels)
        if anchor_quality is not None:
            anchor_quality = anchor_quality.detach().float().clamp(0, 1)
            anchor_quality = anchor_quality * (
                anchor_quality >= self.quality_threshold
            ).float()
            weights = weights * anchor_quality
        weights = weights * valid.float()
        return (losses * weights).sum() / weights.sum().clamp(min=1e-6)

    def forward(self, content, rationales, labels, qualities):
        losses = []
        for rationale, quality in zip(rationales, qualities):
            forward_loss = self._directional_loss(
                content,
                rationale,
                labels,
                candidate_quality=quality,
            )
            reverse_loss = self._directional_loss(
                rationale,
                content,
                labels,
                anchor_quality=quality,
            )
            losses.append((forward_loss + reverse_loss) / 2)
        if not losses:
            return content.sum() * 0.0
        return torch.stack(losses).mean()


def compute_training_loss(
    outputs,
    batch,
    classification_loss,
    alignment_loss,
    lambda_judge,
    lambda_use,
    lambda_align,
    alignment_active,
):
    main_loss = classification_loss(outputs["logits"], batch["labels"].float())

    judgment_loss = outputs["logits"].sum() * 0.0
    if lambda_judge > 0:
        judgment_loss = sum(
            F.cross_entropy(logits, target)
            for logits, target in zip(
                outputs["judgment_logits"],
                [batch["motivation_pred"], batch["commonsense_pred"]],
            )
        ) / 2

    usefulness_loss = outputs["logits"].sum() * 0.0
    if lambda_use > 0:
        usefulness_loss = sum(
            F.binary_cross_entropy(prediction, target.float())
            for prediction, target in zip(
                outputs["usefulness_predictions"],
                [batch["motivation_acc"], batch["commonsense_acc"]],
            )
        ) / 2

    align_loss = outputs["logits"].sum() * 0.0
    if alignment_active and lambda_align > 0:
        align_loss = alignment_loss(
            outputs["alignment_content"],
            outputs["alignment_rationales"],
            batch["labels"],
            outputs["usefulness_predictions"],
        )

    total = (
        main_loss
        + float(lambda_judge) * judgment_loss
        + float(lambda_use) * usefulness_loss
        + float(lambda_align) * align_loss
    )
    return {
        "total": total,
        "classification": main_loss,
        "judgment": judgment_loss,
        "usefulness": usefulness_loss,
        "alignment": align_loss,
    }
