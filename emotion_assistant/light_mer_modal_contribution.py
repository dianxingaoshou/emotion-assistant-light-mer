"""Two-axis sentiment head using observed Light-MER feature blocks."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


VERSION = "light-mer-modal-contribution-v1"
MODALITIES = ("audio", "visual", "text")
BLOCKS = (*MODALITIES, "fused")
AXES = ("neutral", "positive_given_polar")
LABELS = ("negative", "neutral", "positive")
FEATURE_CLIP = 8.0
UTILITY_CLIP = 3.0


def _standardize(vector, mean, scale):
    return np.clip((vector - mean) / scale, -FEATURE_CLIP, FEATURE_CLIP)


def _available(iterable):
    names = set(iterable)
    if not names <= set(MODALITIES):
        raise ValueError("Unrecognized Light-MER modality")
    return np.asarray([name in names for name in MODALITIES], dtype=bool)


def make_network(input_dims, hidden=8, estimate_utility=True):
    """Create the CPU training counterpart of the portable inference head."""
    import torch
    from torch import nn

    if set(input_dims) != set(BLOCKS) or any(int(x) < 1 for x in input_dims.values()) or hidden < 1:
        raise ValueError("Invalid feature dimensions")

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.projections = nn.ModuleDict({
                name: nn.Linear(input_dims[name], hidden) for name in BLOCKS
            })
            self.contribution = nn.Linear(4 * hidden + len(MODALITIES), len(MODALITIES) * len(AXES)) if (
                estimate_utility
            ) else None
            if self.contribution is not None:
                nn.init.zeros_(self.contribution.weight)
                nn.init.zeros_(self.contribution.bias)
            self.decision = nn.Linear(4 * hidden + len(MODALITIES), len(AXES))

        def forward(self, features, mask):
            mask = mask.bool()
            encoded = torch.stack([
                torch.tanh(self.projections[name](features[name])) for name in MODALITIES
            ], dim=1)
            observed = encoded * mask.unsqueeze(-1)
            fused = torch.tanh(self.projections["fused"](features["fused"]))
            mask_float = mask.to(observed.dtype)
            common = torch.cat((fused, mask_float), dim=-1)
            context = torch.cat((observed.flatten(1), common), dim=-1)
            if self.contribution is None:
                utility = observed.new_zeros((len(observed), len(MODALITIES), len(AXES)))
            else:
                utility = self.contribution(context).reshape(-1, len(MODALITIES), len(AXES))
            masked = utility.clamp(-UTILITY_CLIP, UTILITY_CLIP).masked_fill(~mask.unsqueeze(-1), -1e4)
            weights = masked.softmax(dim=1) * mask_float.unsqueeze(-1)
            weights = weights * mask_float.sum(dim=-1, keepdim=True).unsqueeze(-1)
            evidence = (observed.unsqueeze(2) * weights.unsqueeze(-1)).transpose(1, 2).flatten(2)
            design = torch.cat((evidence, common.unsqueeze(1).expand(-1, len(AXES), -1)), dim=-1)
            logits = (design * self.decision.weight.unsqueeze(0)).sum(dim=-1) + self.decision.bias
            return logits, utility

    return Network()


def _array(values, shape, description):
    value = np.asarray(values, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid {description}")
    return value


def _sigmoid(value):
    bounded = np.clip(value, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-bounded))


class ModalContributionHead:
    """Load a frozen JSON profile without a Torch dependency at inference."""

    def __init__(self, profile):
        if not isinstance(profile, Mapping) or profile.get("version") != VERSION:
            raise ValueError("Unsupported Light-MER contribution profile")
        self.hidden = int(profile["hidden"])
        self.input_dims = {name: int(profile["input_dims"][name]) for name in BLOCKS}
        if self.hidden < 1 or min(self.input_dims.values()) < 1:
            raise ValueError("Invalid feature dimensions")
        self.estimate_utility = profile["estimate_utility"] is True
        self.normalization = {}
        self.projections = {}
        state = profile["state_dict"]
        for name, size in self.input_dims.items():
            statistics = profile["normalization"][name]
            mean = _array(statistics["mean"], (size,), f"{name} mean")
            scale = _array(statistics["scale"], (size,), f"{name} scale")
            if (scale < 1e-4).any():
                raise ValueError(f"Invalid {name} scale")
            self.normalization[name] = mean, scale
            self.projections[name] = (
                _array(state[f"projections.{name}.weight"], (self.hidden, size), f"{name} weight"),
                _array(state[f"projections.{name}.bias"], (self.hidden,), f"{name} bias"),
            )
        width = len(BLOCKS) * self.hidden + len(MODALITIES)
        self.decision = (
            _array(state["decision.weight"], (len(AXES), width), "decision weight"),
            _array(state["decision.bias"], (len(AXES),), "decision bias"),
        )
        self.contribution = None
        if self.estimate_utility:
            self.contribution = (
                _array(state["contribution.weight"], (len(MODALITIES) * len(AXES), width), "contribution weight"),
                _array(state["contribution.bias"], (len(MODALITIES) * len(AXES),), "contribution bias"),
            )

    def predict(self, features, observed_modalities):
        mask = _available(observed_modalities)
        if not mask.any():
            return {"status": "no_usable_evidence", "label": None, "scores": None}
        required = {name for name, has_input in zip(MODALITIES, mask, strict=True) if has_input} | {"fused"}
        if set(features) != required:
            raise ValueError("Frozen features do not match the observed modalities")
        encoded = {}
        for name in required:
            value = _array(features[name], (self.input_dims[name],), f"{name} feature")
            vector = _standardize(value, *self.normalization[name])
            weight, bias = self.projections[name]
            encoded[name] = np.tanh(weight @ vector + bias)
        missing = np.zeros(self.hidden, dtype=np.float32)
        evidence = np.stack([encoded.get(name, missing) for name in MODALITIES])
        common = np.concatenate((encoded["fused"], mask.astype(np.float32)))
        utility = np.zeros((len(MODALITIES), len(AXES)), dtype=np.float32)
        if self.contribution is not None:
            weight, bias = self.contribution
            context = np.concatenate((evidence.ravel(), common))
            utility = (weight @ context + bias).reshape(len(MODALITIES), len(AXES))
        selected = np.clip(utility, -UTILITY_CLIP, UTILITY_CLIP)
        selected[~mask] = -1e4
        weights = np.exp(selected - selected.max(axis=0))
        weights /= weights.sum(axis=0)
        grouped = (evidence[:, None, :] * weights[:, :, None] * mask.sum()).transpose(1, 0, 2)
        design = np.concatenate((grouped.reshape(len(AXES), -1), np.broadcast_to(common, (len(AXES), len(common)))),
                                axis=-1)
        weight, bias = self.decision
        logits = (weight * design).sum(axis=-1) + bias
        neutral, polarity = _sigmoid(logits).tolist()
        scores = {"negative": (1 - neutral) * (1 - polarity), "neutral": neutral,
                  "positive": (1 - neutral) * polarity}
        return {
            "status": "ok", "label": max(LABELS, key=scores.__getitem__), "scores": scores,
            "used_modalities": [name for name, present in zip(MODALITIES, mask, strict=True) if present],
            "axis_logits": logits.tolist(),
            "modality_utility": {name: dict(zip(AXES, row.tolist(), strict=True))
                                 for name, row in zip(MODALITIES, utility, strict=True) if name in required},
            "modality_weights": {name: dict(zip(AXES, row.tolist(), strict=True))
                                 for name, row in zip(MODALITIES, weights, strict=True) if name in required},
        }
