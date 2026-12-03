"""
EfficientNet models for knowledge distillation
Teacher: EfficientNet-B3
Assistant: EfficientNet-B1
Student: EfficientNet-B0
"""

import torch
import torch.nn as nn
import torchvision.models as models


def get_efficientnet_model(model_name, num_classes=6, pretrained=True):
    """
    Get EfficientNet model
    
    Args:
        model_name: 'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b3'
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
    """
    if model_name == 'efficientnet_b3':
        if pretrained:
            weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1
            model = models.efficientnet_b3(weights=weights)
        else:
            model = models.efficientnet_b3(weights=None)
        
    elif model_name == 'efficientnet_b1':
        if pretrained:
            weights = models.EfficientNet_B1_Weights.IMAGENET1K_V1
            model = models.efficientnet_b1(weights=weights)
        else:
            model = models.efficientnet_b1(weights=None)
        
    elif model_name == 'efficientnet_b0':
        if pretrained:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            model = models.efficientnet_b0(weights=weights)
        else:
            model = models.efficientnet_b0(weights=None)
    
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Modify classifier
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EfficientNetWrapper(nn.Module):
    """Wrapper for EfficientNet with feature extraction"""
    
    def __init__(self, model_name, num_classes=6, pretrained=True):
        super().__init__()
        self.model = get_efficientnet_model(model_name, num_classes, pretrained)
        self.model_name = model_name
        
    def forward(self, x):
        return self.model(x)
    
    def get_features(self, x):
        """Extract intermediate features"""
        features = self.model.features(x)
        features = self.model.avgpool(features)
        features = torch.flatten(features, 1)
        return features


if __name__ == "__main__":
    # Test models
    print("Testing EfficientNet models...")
    
    models_list = [
        'efficientnet_b3',
        'efficientnet_b1',
        'efficientnet_b0'
    ]
    
    for name in models_list:
        model = get_efficientnet_model(name, num_classes=6, pretrained=True)
        params = count_parameters(model)
        
        # Test forward pass
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        
        print(f"\n{name}:")
        print(f"  Parameters: {params:,}")
        print(f"  Output shape: {out.shape}")
