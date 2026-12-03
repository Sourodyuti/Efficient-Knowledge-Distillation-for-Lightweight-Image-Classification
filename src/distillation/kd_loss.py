"""
Knowledge Distillation Loss Functions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    Knowledge Distillation Loss
    Combines soft targets from teacher and hard targets from ground truth
    """
    
    def __init__(self):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_outputs, labels, teacher_outputs=None, 
                temperature=4.0, alpha=0.7, return_components=False):
        """
        Args:
            student_outputs: Logits from student model [batch_size, num_classes]
            labels: Ground truth labels [batch_size]
            teacher_outputs: Logits from teacher model [batch_size, num_classes] (optional)
            temperature: Temperature for softening probability distributions
            alpha: Weight for distillation loss (1-alpha for CE loss)
            return_components: If True, return (total_loss, kd_loss, ce_loss)
        
        Returns:
            If return_components=False: total_loss
            If return_components=True: (total_loss, kd_loss, ce_loss)
        """
        # Hard target loss (cross-entropy with ground truth)
        ce_loss = self.ce_loss(student_outputs, labels)
        
        # If no teacher, just return CE loss
        if teacher_outputs is None:
            if return_components:
                return ce_loss, torch.tensor(0.0), ce_loss
            return ce_loss
        
        # Soft target loss (KL divergence with teacher)
        # Apply temperature to soften distributions
        student_soft = F.log_softmax(student_outputs / temperature, dim=1)
        teacher_soft = F.softmax(teacher_outputs / temperature, dim=1)
        
        # KL divergence loss
        kd_loss = self.kl_div(student_soft, teacher_soft) * (temperature ** 2)
        
        # Combined loss
        total_loss = alpha * kd_loss + (1 - alpha) * ce_loss
        
        if return_components:
            return total_loss, kd_loss, ce_loss
        return total_loss


def distillation_loss(student_outputs, teacher_outputs, labels, 
                      temperature=4.0, alpha=0.7):
    """
    Legacy function for backward compatibility
    
    Args:
        student_outputs: Student model predictions
        teacher_outputs: Teacher model predictions
        labels: Ground truth labels
        temperature: Softening temperature
        alpha: Weight for KD loss
    
    Returns:
        Combined distillation loss
    """
    criterion = DistillationLoss()
    return criterion(student_outputs, labels, teacher_outputs, temperature, alpha)


class FeatureDistillationLoss(nn.Module):
    """
    Feature-based distillation loss (for intermediate features)
    """
    
    def __init__(self, loss_type='mse'):
        super().__init__()
        self.loss_type = loss_type
        
        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'cosine':
            self.criterion = nn.CosineEmbeddingLoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, student_features, teacher_features):
        """
        Args:
            student_features: Features from student model
            teacher_features: Features from teacher model
        """
        if self.loss_type == 'mse':
            return self.criterion(student_features, teacher_features)
        elif self.loss_type == 'cosine':
            # Normalize features
            student_norm = F.normalize(student_features, p=2, dim=1)
            teacher_norm = F.normalize(teacher_features, p=2, dim=1)
            target = torch.ones(student_norm.size(0)).to(student_norm.device)
            return self.criterion(student_norm, teacher_norm, target)


class CombinedDistillationLoss(nn.Module):
    """
    Combined logit + feature distillation loss
    """
    
    def __init__(self, feature_weight=0.5):
        super().__init__()
        self.logit_loss = DistillationLoss()
        self.feature_loss = FeatureDistillationLoss(loss_type='mse')
        self.feature_weight = feature_weight
    
    def forward(self, student_outputs, student_features, labels, 
                teacher_outputs, teacher_features, temperature=4.0, alpha=0.7):
        """
        Args:
            student_outputs: Logits from student
            student_features: Intermediate features from student
            labels: Ground truth labels
            teacher_outputs: Logits from teacher
            teacher_features: Intermediate features from teacher
            temperature: Softening temperature
            alpha: Weight for logit KD loss
        """
        # Logit distillation
        logit_loss = self.logit_loss(student_outputs, labels, teacher_outputs, 
                                      temperature, alpha)
        
        # Feature distillation
        feature_loss = self.feature_loss(student_features, teacher_features)
        
        # Combined loss
        total_loss = logit_loss + self.feature_weight * feature_loss
        
        return total_loss


if __name__ == "__main__":
    # Test DistillationLoss
    print("Testing DistillationLoss...")
    
    batch_size = 4
    num_classes = 6
    
    student_outputs = torch.randn(batch_size, num_classes)
    teacher_outputs = torch.randn(batch_size, num_classes)
    labels = torch.randint(0, num_classes, (batch_size,))
    
    criterion = DistillationLoss()
    
    # Test with teacher
    loss = criterion(student_outputs, labels, teacher_outputs, temperature=4.0, alpha=0.7)
    print(f"Loss (with teacher): {loss.item():.4f}")
    
    # Test with components
    total_loss, kd_loss, ce_loss = criterion(
        student_outputs, labels, teacher_outputs, 
        temperature=4.0, alpha=0.7, return_components=True
    )
    print(f"Total loss: {total_loss.item():.4f}")
    print(f"KD loss: {kd_loss.item():.4f}")
    print(f"CE loss: {ce_loss.item():.4f}")
    
    # Test without teacher
    loss_no_teacher = criterion(student_outputs, labels, teacher_outputs=None)
    print(f"Loss (no teacher): {loss_no_teacher.item():.4f}")
    
    print("\n✓ DistillationLoss working correctly!")
