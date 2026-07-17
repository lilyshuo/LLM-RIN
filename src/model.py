import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel


class MaskAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1)

    def forward(self, inputs, mask=None):
        scores = self.score(inputs).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), inputs).squeeze(1)
        return pooled, weights


class CrossAttention(nn.Module):
    def __init__(self, hidden_size, num_heads=1, dropout=0.1):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, tensor):
        batch, length, _ = tensor.shape
        return tensor.view(batch, length, self.num_heads, self.head_size).transpose(1, 2)

    def forward(self, key_value, query, key_mask):
        q = self._split_heads(self.query(query))
        k = self._split_heads(self.key(key_value))
        v = self._split_heads(self.value(key_value))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_size)
        scores = scores.masked_fill(key_mask[:, None, None, :] == 0, float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(query.shape)
        return self.output(context), weights


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size=384, dropout=0.2, output_size=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, inputs):
        return self.layers(inputs)


class UsefulnessHead(nn.Module):
    def __init__(self, hidden_size, intermediate_size=384):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.BatchNorm1d(intermediate_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(intermediate_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, inputs):
        return self.layers(inputs)


class BinaryAuxiliaryHead(nn.Module):
    def __init__(self, hidden_size, intermediate_size=384):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.ReLU(),
            nn.Linear(intermediate_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, inputs):
        return self.layers(inputs).squeeze(-1)


class LLMRIN(nn.Module):
    """BERT classifier with two cached rationale streams and auxiliary supervision."""

    def __init__(self, backbone="bert-base-uncased", projection_dim=128):
        super().__init__()
        self.content_encoder = BertModel.from_pretrained(backbone)
        self.rationale_encoder = BertModel.from_pretrained(backbone)
        self.hidden_size = self.content_encoder.config.hidden_size

        self._freeze_except_last_layer(self.content_encoder)
        self._freeze_except_last_layer(self.rationale_encoder)

        self.content_attention = MaskAttention(self.hidden_size)
        self.rationale_attention = nn.ModuleList(
            [MaskAttention(self.hidden_size), MaskAttention(self.hidden_size)]
        )
        self.content_from_rationale = nn.ModuleList(
            [CrossAttention(self.hidden_size), CrossAttention(self.hidden_size)]
        )
        self.rationale_from_content = nn.ModuleList(
            [CrossAttention(self.hidden_size), CrossAttention(self.hidden_size)]
        )
        self.usefulness_heads = nn.ModuleList(
            [UsefulnessHead(self.hidden_size), UsefulnessHead(self.hidden_size)]
        )
        self.usefulness_targets = nn.ModuleList(
            [BinaryAuxiliaryHead(self.hidden_size), BinaryAuxiliaryHead(self.hidden_size)]
        )
        self.judgment_heads = nn.ModuleList(
            [MLP(self.hidden_size, output_size=3), MLP(self.hidden_size, output_size=3)]
        )
        self.fusion_attention = MaskAttention(self.hidden_size)
        self.classifier = MLP(self.hidden_size, output_size=1)

        if projection_dim > 0:
            projection_hidden = min(self.hidden_size, 256)
            self.content_projector = nn.Sequential(
                nn.Linear(self.hidden_size, projection_hidden),
                nn.GELU(),
                nn.Linear(projection_hidden, projection_dim),
            )
            self.rationale_projector = nn.Sequential(
                nn.Linear(self.hidden_size, projection_hidden),
                nn.GELU(),
                nn.Linear(projection_hidden, projection_dim),
            )
        else:
            self.content_projector = nn.Identity()
            self.rationale_projector = nn.Identity()

    @staticmethod
    def _freeze_except_last_layer(encoder):
        for parameter in encoder.parameters():
            parameter.requires_grad = False
        for parameter in encoder.encoder.layer[-1].parameters():
            parameter.requires_grad = True

    @staticmethod
    def _masked_mean(sequence, mask):
        weights = mask.unsqueeze(-1).type_as(sequence)
        return (sequence * weights).sum(1) / weights.sum(1).clamp(min=1e-6)

    def _encode(self, encoder, token_ids, attention_mask):
        return encoder(input_ids=token_ids, attention_mask=attention_mask).last_hidden_state

    def forward(
        self,
        content_ids,
        content_mask,
        motivation_ids,
        motivation_mask,
        commonsense_ids,
        commonsense_mask,
        pooling="mean",
        alignment_target="expert",
        disable_usefulness=False,
    ):
        content_tokens = self._encode(self.content_encoder, content_ids, content_mask)
        rationale_tokens = [
            self._encode(self.rationale_encoder, motivation_ids, motivation_mask),
            self._encode(self.rationale_encoder, commonsense_ids, commonsense_mask),
        ]
        rationale_masks = [motivation_mask, commonsense_mask]

        content_pooled = (
            content_tokens[:, 0]
            if pooling == "cls"
            else self._masked_mean(content_tokens, content_mask)
        )
        rationale_pooled = [
            tokens[:, 0] if pooling == "cls" else self._masked_mean(tokens, mask)
            for tokens, mask in zip(rationale_tokens, rationale_masks)
        ]

        content_summary, _ = self.content_attention(content_tokens, content_mask)
        expert_features = []
        usefulness_features = []
        usefulness_scores = []
        usefulness_predictions = []
        judgment_logits = []

        for index, (tokens, mask) in enumerate(zip(rationale_tokens, rationale_masks)):
            rationale_queries_content, _ = self.content_from_rationale[index](
                content_tokens, tokens, content_mask
            )
            expert = rationale_queries_content.mean(dim=1)
            content_queries_rationale, _ = self.rationale_from_content[index](
                tokens, content_tokens, mask
            )
            usefulness_feature = content_queries_rationale.mean(dim=1)

            usefulness_prediction = self.usefulness_targets[index](usefulness_feature)
            if disable_usefulness:
                usefulness_score = torch.ones(
                    usefulness_feature.size(0), 1, device=usefulness_feature.device
                )
            else:
                usefulness_score = self.usefulness_heads[index](usefulness_feature)

            rationale_summary, _ = self.rationale_attention[index](tokens, mask)
            judgment_logits.append(self.judgment_heads[index](rationale_summary))
            expert_features.append(usefulness_score * expert)
            usefulness_features.append(usefulness_feature)
            usefulness_scores.append(usefulness_score.squeeze(-1))
            usefulness_predictions.append(usefulness_prediction)

        fusion_inputs = torch.stack([content_summary] + expert_features, dim=1)
        fused, _ = self.fusion_attention(fusion_inputs)
        classification_logits = self.classifier(fused).squeeze(-1)

        if alignment_target == "expert":
            alignment_content = content_summary
            alignment_rationales = expert_features
        else:
            alignment_content = content_pooled
            alignment_rationales = rationale_pooled

        return {
            "logits": classification_logits,
            "judgment_logits": judgment_logits,
            "usefulness_predictions": usefulness_predictions,
            "usefulness_scores": usefulness_scores,
            "alignment_content": self.content_projector(alignment_content),
            "alignment_rationales": [
                self.rationale_projector(feature) for feature in alignment_rationales
            ],
        }
