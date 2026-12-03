"""
CNN Models for Knowledge Distillation

ResNet family:
- ResNet-50 (Teacher)
- ResNet-34 (Assistant)
- ResNet-18 (Student)

EfficientNet family:
- EfficientNet-B0

MobileNet family:
- MobileNetV2
- MobileNetV3-Small

Supports:
- ImageNet pretrained weights
- Training from scratch
- Custom number of classes
"""

__version__ = "1.0.0"

import torch.nn as nn
from torchvision import models

from .resnet import get_resnet_model, ResNetConfig


def create_model(arch, num_classes=6, pretrained=True):
    """
    Create a model instance
    
    Args:
        arch: Architecture name (resnet18, resnet34, resnet50, efficientnet_b0, etc.)
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
    
    Returns:
        model: PyTorch model
    """
    
    # ResNet models
    if arch in ['resnet18', 'resnet34', 'resnet50']:
        return get_resnet_model(arch, num_classes=num_classes, pretrained=pretrained)
    
    # EfficientNet models
    elif arch == 'efficientnet_b0':
        if pretrained:
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        else:
            model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    
    elif arch == 'efficientnet_b1':
        if pretrained:
            model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V1)
        else:
            model = models.efficientnet_b1(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    
    # MobileNet models
    elif arch == 'mobilenetv2':
        if pretrained:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        else:
            model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    
    elif arch == 'mobilenetv3_small':
        if pretrained:
            model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        else:
            model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    
    elif arch == 'mobilenetv3_large':
        if pretrained:
            model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        else:
            model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    
    return model


__all__ = [
    'get_resnet_model', 
    'ResNetConfig',
    'create_model'
]
