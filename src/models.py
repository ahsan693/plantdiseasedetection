"""Model factory: GoogLeNet (baseline) and EfficientNet-B0 (improved)."""
import torch.nn as nn
from torchvision import models

SUPPORTED_MODELS = ("googlenet", "efficientnet_b0")


def _build_googlenet(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.GoogLeNet_Weights.IMAGENET1K_V1 if pretrained else None
    # torchvision forces aux_logits=True internally when weights are given and then
    # strips the aux heads; only pass aux_logits explicitly for random init.
    kwargs = {} if pretrained else {"aux_logits": False}
    # transform_input=True is what the pretrained weights expect; keeping it on for
    # random init too means checkpoints behave identically at evaluation time.
    model = models.googlenet(weights=weights, transform_input=True, **kwargs)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _build_efficientnet_b0(num_classes: int, pretrained: bool, dropout: float) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return model


def build_model(name: str, num_classes: int, pretrained: bool = True,
                dropout: float = 0.2) -> nn.Module:
    """Build a classifier by name.

    Args:
        name: 'googlenet' or 'efficientnet_b0'.
        num_classes: size of the new classification head.
        pretrained: load ImageNet weights.
        dropout: head dropout (EfficientNet only; GoogLeNet keeps its built-in dropout).
    """
    if name == "googlenet":
        return _build_googlenet(num_classes, pretrained)
    if name == "efficientnet_b0":
        return _build_efficientnet_b0(num_classes, pretrained, dropout)
    raise ValueError(f"Unknown model '{name}'. Supported models: {', '.join(SUPPORTED_MODELS)}")
