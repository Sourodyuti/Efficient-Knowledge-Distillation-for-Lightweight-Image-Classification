"""
MobileNet models for knowledge distillation
Teacher: MobileNetV3-Large
Assistant: MobileNetV3-Small  
Student: MobileNetV2
"""

import torch
import torch.nn as nn
import torchvision.models as models


def get_mobilenet_model(model_name, num_classes=6, pretrained=True):
    """
    Get MobileNet model
    
    Args:
        model_name: 'mobilenet_v3_large', 'mobilenet_v3_small', 'mobilenet_v2'
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
    """
    if model_name == 'mobilenet_v3_large':
        if pretrained:
            weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
            model = models.mobilenet_v3_large(weights=weights)
        else:
            model = models.mobilenet_v3_large(weights=None)
        
        # Modify classifier
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        
    elif model_name == 'mobilenet_v3_small':
        if pretrained:
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            model = models.mobilenet_v3_small(weights=weights)
        else:
            model = models.mobilenet_v3_small(weights=None)
        
        # Modify classifier
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        
    elif model_name == 'mobilenet_v2':
        if pretrained:
            weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
            model = models.mobilenet_v2(weights=weights)
        else:
            model = models.mobilenet_v2(weights=None)
        
        # Modify classifier
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MobileNetWrapper(nn.Module):
    """Wrapper for MobileNet with feature extraction"""
    
    def __init__(self, model_name, num_classes=6, pretrained=True):
        super().__init__()
        self.model = get_mobilenet_model(model_name, num_classes, pretrained)
        self.model_name = model_name
        
    def forward(self, x):
        return self.model(x)
    
    def get_features(self, x):
        """Extract intermediate features"""
        if 'v3' in self.model_name:
            features = self.model.features(x)
            features = self.model.avgpool(features)
            features = torch.flatten(features, 1)
            return features
        else:  # mobilenet_v2
            features = self.model.features(x)
            features = nn.functional.adaptive_avg_pool2d(features, (1, 1))
            features = torch.flatten(features, 1)
            return features


if __name__ == "__main__":
    # Test models
    print("Testing MobileNet models...")
    
    models_list = [
        'mobilenet_v3_large',
        'mobilenet_v3_small', 
        'mobilenet_v2'
    ]
    
    for name in models_list:
        model = get_mobilenet_model(name, num_classes=6, pretrained=True)
        params = count_parameters(model)
        
        # Test forward pass
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        
        print(f"\n{name}:")
        print(f"  Parameters: {params:,}")
        print(f"  Output shape: {out.shape}")
