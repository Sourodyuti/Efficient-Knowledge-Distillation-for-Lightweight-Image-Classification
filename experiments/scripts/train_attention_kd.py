#!/usr/bin/env python3
"""
Attention-Based Knowledge Distillation
Transfers attention maps from teacher to student for better feature learning
Expected: +1-2% accuracy boost over vanilla KD
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
import json
import time

from src.data.military_loader import get_military_dataloaders
from src.models.cnn import create_model
from src.distillation.kd_loss import DistillationLoss
from src.distillation.metrics import MetricsCalculator
from src.utils.logger import ExperimentLogger






class SpatialAttentionLoss(nn.Module):
    """Spatial Attention Loss"""
    def __init__(self):
        super().__init__()
    
    def forward(self, student_feature, teacher_feature):
        """Calculate spatial attention loss with adaptive sizing"""
        # Calculate spatial attention (mean across channels)
        student_attention = torch.mean(torch.abs(student_feature), dim=1, keepdim=True)
        teacher_attention = torch.mean(torch.abs(teacher_feature), dim=1, keepdim=True)
        
        # Resize teacher to match student if needed
        if student_attention.shape[2:] != teacher_attention.shape[2:]:
            teacher_attention = F.interpolate(
                teacher_attention, 
                size=student_attention.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        # Normalize
        student_attention = F.normalize(student_attention.view(student_attention.size(0), -1), dim=1)
        teacher_attention = F.normalize(teacher_attention.view(teacher_attention.size(0), -1), dim=1)
        
        # Calculate loss
        loss = F.mse_loss(student_attention, teacher_attention)
        return loss


class ChannelAttentionLoss(nn.Module):
    """Channel Attention Loss - dimension-independent"""
    def __init__(self):
        super().__init__()
    
    def forward(self, student_feature, teacher_feature):
        """Calculate channel attention loss using statistics"""
        # Global average pooling (B, C, H, W) -> (B, C)
        student_attention = F.adaptive_avg_pool2d(student_feature, 1).squeeze(-1).squeeze(-1)
        teacher_attention = F.adaptive_avg_pool2d(teacher_feature, 1).squeeze(-1).squeeze(-1)
        
        # Normalize each
        student_attention = F.normalize(student_attention, p=2, dim=1)
        teacher_attention = F.normalize(teacher_attention, p=2, dim=1)
        
        # Compare distributions using mean and std
        # This is dimension-independent
        student_mean = student_attention.mean(dim=1)
        teacher_mean = teacher_attention.mean(dim=1)
        student_std = student_attention.std(dim=1)
        teacher_std = teacher_attention.std(dim=1)
        
        # Loss on mean and std
        mean_loss = F.mse_loss(student_mean, teacher_mean)
        std_loss = F.mse_loss(student_std, teacher_std)
        
        loss = mean_loss + std_loss
        
        return loss

class FeatureExtractor(nn.Module):
    """Extract intermediate features from model"""
    def __init__(self, model, layer_name):
        super().__init__()
        self.model = model
        self.layer_name = layer_name
        self.features = None
        
        # Register hook
        self._register_hook()
    
    def _register_hook(self):
        """Register forward hook to extract features"""
        def hook(module, input, output):
            self.features = output
        
        # Find the layer and register hook
        for name, module in self.model.named_modules():
            if name == self.layer_name:
                module.register_forward_hook(hook)
                break
    
    def forward(self, x):
        """Forward pass and return both output and features"""
        output = self.model(x)
        return output, self.features


class AttentionDistillationLoss(nn.Module):
    """Combined Attention-Based Distillation Loss"""
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2):
        super().__init__()
        self.alpha = alpha  # KD loss weight
        self.beta = beta    # Spatial attention weight
        self.gamma = gamma  # Channel attention weight
        
        self.kd_loss = DistillationLoss()
        self.spatial_loss = SpatialAttentionLoss()
        self.channel_loss = ChannelAttentionLoss()
    
    def forward(self, student_logits, labels, teacher_logits, 
                student_feat, teacher_feat, temperature=4.0):
        """
        Calculate combined distillation loss
        Args:
            student_logits: Student output logits
            labels: Ground truth labels
            teacher_logits: Teacher output logits
            student_feat: Student intermediate features
            teacher_feat: Teacher intermediate features
            temperature: Distillation temperature
        """
        # Standard KD loss
        _, kd_loss_val, ce_loss = self.kd_loss(
            student_logits, labels, teacher_logits,
            temperature=temperature, alpha=0.7, return_components=True
        )
        
        # Spatial attention loss
        spatial_loss = self.spatial_loss(student_feat, teacher_feat)
        
        # Channel attention loss
        channel_loss = self.channel_loss(student_feat, teacher_feat)
        
        # Combined loss
        total_loss = (self.alpha * (0.7 * kd_loss_val + 0.3 * ce_loss) + 
                     self.beta * spatial_loss + 
                     self.gamma * channel_loss)
        
        return total_loss, kd_loss_val, ce_loss, spatial_loss, channel_loss


def get_feature_layer(model_name):
    """Get the layer name for feature extraction"""
    feature_layers = {
        'resnet18': 'layer4',
        'resnet34': 'layer4',
        'resnet50': 'layer4',
        'efficientnet_b0': 'features',
        'mobilenetv2': 'features',
        'mobilenetv3_small': 'features'
    }
    return feature_layers.get(model_name, 'layer4')




def mini_cooldown(epoch, interval=100, cooldown_seconds=60):
    """Cool down GPU every N epochs (and after epoch 1 for testing)"""
    if epoch == 1 or (epoch > 0 and epoch % interval == 0):
        print(f"\n{'='*60}")
        print(f"🌡️  Mini Cool-down: Epoch {epoch} checkpoint")
        print(f"{'='*60}")
        for remaining in range(cooldown_seconds, 0, -1):
            print(f"\r   Cooling down... {remaining}s remaining", end='', flush=True)
            time.sleep(1)
        print("\n✓ Cool-down complete!\n")


def train_epoch(student_extractor, teacher_extractor, train_loader, optimizer, 
                criterion, device, scaler, temperature):
    """Train for one epoch with attention distillation"""
    student_extractor.model.train()
    teacher_extractor.model.eval()
    
    running_loss = 0.0
    running_kd_loss = 0.0
    running_ce_loss = 0.0
    running_spatial_loss = 0.0
    running_channel_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            # Student forward with features
            student_outputs, student_feat = student_extractor(inputs)
            
            # Teacher forward with features (no grad)
            with torch.no_grad():
                teacher_outputs, teacher_feat = teacher_extractor(inputs)
            
            # Calculate loss
            loss, kd_loss, ce_loss, spatial_loss, channel_loss = criterion(
                student_outputs, labels, teacher_outputs,
                student_feat, teacher_feat, temperature
            )
        
        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Statistics
        running_loss += loss.item() * inputs.size(0)
        running_kd_loss += kd_loss.item() * inputs.size(0)
        running_ce_loss += ce_loss.item() * inputs.size(0)
        running_spatial_loss += spatial_loss.item() * inputs.size(0)
        running_channel_loss += channel_loss.item() * inputs.size(0)
        
        _, predicted = torch.max(student_outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_kd_loss = running_kd_loss / total
    epoch_ce_loss = running_ce_loss / total
    epoch_spatial_loss = running_spatial_loss / total
    epoch_channel_loss = running_channel_loss / total
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_kd_loss, epoch_ce_loss, epoch_spatial_loss, epoch_channel_loss, epoch_acc


def validate(model, val_loader, criterion, device, metrics_calc):
    """Validate the model"""
    model.eval()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    val_loss = running_loss / len(val_loader.dataset)
    metrics = metrics_calc.calculate_metrics(all_labels, all_preds)
    
    return val_loss, metrics


def main():
    parser = argparse.ArgumentParser(description='Attention-Based Knowledge Distillation')
    parser.add_argument('--teacher', type=str, default='resnet18', help='Teacher architecture')
    parser.add_argument('--teacher-checkpoint', type=str,
                        default='results/checkpoints/student/best_acc_89.66.pth',
                        help='Path to teacher checkpoint')
    parser.add_argument('--student', type=str, default='efficientnet_b0', help='Student architecture')
    parser.add_argument('--output-dir', type=str,
                        default='experiments/attention_kd',
                        help='Output directory')
    parser.add_argument('--epochs', type=int, default=300, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--temperature', type=float, default=4.0, help='Distillation temperature')
    parser.add_argument('--alpha', type=float, default=0.5, help='KD loss weight')
    parser.add_argument('--beta', type=float, default=0.3, help='Spatial attention weight')
    parser.add_argument('--gamma', type=float, default=0.2, help='Channel attention weight')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    print(f"Random seed set to {args.seed}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir) / f"{args.teacher}_to_{args.student}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)
    
    # Logger
    config = vars(args)
    logger = ExperimentLogger(
        output_dir / 'logs',
        f'{args.student}_attention',
        config
    )
    
    # Load data
    print("\nLoading dataset...")
    train_loader, val_loader, test_loader, num_classes = get_military_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    print(f"Number of classes: {num_classes}")
    
    # Load teacher
    print("\n" + "="*60)
    print(f"Loading TEACHER: {args.teacher.upper()}")
    print("="*60)
    teacher_model = create_model(args.teacher, num_classes=num_classes, pretrained=False)
    teacher_checkpoint = torch.load(args.teacher_checkpoint, map_location=device, weights_only=False)
    if 'model_state_dict' in teacher_checkpoint:
        teacher_model.load_state_dict(teacher_checkpoint['model_state_dict'])
    else:
        teacher_model.load_state_dict(teacher_checkpoint)
    teacher_model = teacher_model.to(device)
    teacher_model.eval()
    
    teacher_params = sum(p.numel() for p in teacher_model.parameters())
    print(f"Teacher parameters: {teacher_params:,} ({teacher_params/1e6:.2f}M)")
    
    # Evaluate teacher
    print("\nEvaluating teacher on validation set...")
    metrics_calc = MetricsCalculator(num_classes)
    criterion_val = nn.CrossEntropyLoss()
    _, teacher_metrics = validate(teacher_model, val_loader, criterion_val, device, metrics_calc)
    teacher_val_acc = teacher_metrics['accuracy']
    print(f"Teacher Validation Accuracy: {teacher_val_acc:.2f}%")
    
    # Create student
    print("\n" + "="*60)
    print(f"Loading STUDENT: {args.student.upper()}")
    print("="*60)
    student_model = create_model(args.student, num_classes=num_classes, pretrained=True)
    student_model = student_model.to(device)
    
    student_params = sum(p.numel() for p in student_model.parameters())
    print(f"Student parameters: {student_params:,} ({student_params/1e6:.2f}M)")
    print(f"Parameter reduction: {100*(1 - student_params/teacher_params):.1f}%")
    
    # Create feature extractors
    teacher_layer = get_feature_layer(args.teacher)
    student_layer = get_feature_layer(args.student)
    
    teacher_extractor = FeatureExtractor(teacher_model, teacher_layer)
    student_extractor = FeatureExtractor(student_model, student_layer)
    
    # Attention distillation loss
    criterion = AttentionDistillationLoss(
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma
    )
    
    # Optimizer & Scheduler
    optimizer = optim.AdamW(
        student_model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )
    
    # Mixed precision
    scaler = GradScaler()
    
    # Training info
    print("\n" + "="*60)
    print("Starting ATTENTION-BASED Knowledge Distillation")
    print("="*60)
    print(f"Teacher: {args.teacher.upper()} ({teacher_params/1e6:.2f}M params, {teacher_val_acc:.2f}% val acc)")
    print(f"Student: {args.student.upper()} ({student_params/1e6:.2f}M params)")
    print(f"Temperature: {args.temperature}")
    print(f"Weights - Alpha (KD): {args.alpha}, Beta (Spatial): {args.beta}, Gamma (Channel): {args.gamma}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print("="*60 + "\n")
    
    # Training loop
    best_val_acc = 0.0
    best_epoch = 0
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        # Train
        train_loss, kd_loss, ce_loss, spatial_loss, channel_loss, train_acc = train_epoch(
            student_extractor, teacher_extractor, train_loader,
            optimizer, criterion, device, scaler, args.temperature
        )
        
        # Validate
        val_loss, val_metrics = validate(
            student_model, val_loader, criterion_val, device, metrics_calc
        )
        val_acc = val_metrics['accuracy']
        
        # Update scheduler
        scheduler.step()
        
        
        # Mini cooldown every 100 epochs
        mini_cooldown(epoch)
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log metrics
        metrics = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_kd_loss': kd_loss,
            'train_ce_loss': ce_loss,
            'train_spatial_loss': spatial_loss,
            'train_channel_loss': channel_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_precision': val_metrics['precision'],
            'val_recall': val_metrics['recall'],
            'val_f1': val_metrics['f1_score'],
            'lr': current_lr,
            'epoch_time': epoch_time,
            'gpu_memory_mb': torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
        }
        logger.log_epoch(metrics)
        
        # Print progress
        print(f"Epoch [{epoch}/{args.epochs}] "
              f"Loss: {train_loss:.4f} (KD: {kd_loss:.4f}, CE: {ce_loss:.4f}, Sp: {spatial_loss:.4f}, Ch: {channel_loss:.4f}), "
              f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Time: {epoch_time:.2f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            
            checkpoint_path = output_dir / 'checkpoints' / f'best_acc_{val_acc:.2f}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': student_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'config': config
            }, checkpoint_path)
            
            best_metrics = {
                'epoch': epoch,
                'val_acc': val_acc,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'train_loss': train_loss
            }
            logger.save_best_metrics(best_metrics)
            print(f"  ✓ New best! Val Acc: {val_acc:.2f}%")
    
    # Save final CSV
    logger.save_csv()
    
    # Training completed
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    print(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
    print(f"Teacher validation accuracy: {teacher_val_acc:.2f}%")
    print(f"Improvement: {best_val_acc - teacher_val_acc:+.2f}%")
    
    # Evaluate on test set
    print("\n" + "="*60)
    print("Evaluating on test set...")
    print("="*60 + "\n")
    
    # Load best model
    best_checkpoint = torch.load(output_dir / 'checkpoints' / f'best_acc_{best_val_acc:.2f}.pth', weights_only=False)
    student_model.load_state_dict(best_checkpoint['model_state_dict'])
    
    # Test student
    _, student_test_metrics = validate(student_model, test_loader, criterion_val, device, metrics_calc)
    
    # Test teacher
    _, teacher_test_metrics = validate(teacher_model, test_loader, criterion_val, device, metrics_calc)
    
    print(f"Student ({args.student.upper()}) Test Results:")
    print(f"  Accuracy:  {student_test_metrics['accuracy']:.2f}%")
    print(f"  Precision: {student_test_metrics['precision']:.2f}%")
    print(f"  Recall:    {student_test_metrics['recall']:.2f}%")
    print(f"  F1-Score:  {student_test_metrics['f1_score']:.2f}%")
    
    print(f"\nTeacher ({args.teacher.upper()}) Test Results:")
    print(f"  Accuracy:  {teacher_test_metrics['accuracy']:.2f}%")
    
    # Save final results
    final_results = {
        'method': 'attention_kd',
        'student': {
            'architecture': args.student,
            'params': student_params,
            'val_acc': float(best_val_acc),
            'test_acc': float(student_test_metrics['accuracy']),
            'test_precision': float(student_test_metrics['precision']),
            'test_recall': float(student_test_metrics['recall']),
            'test_f1': float(student_test_metrics['f1_score'])
        },
        'teacher': {
            'architecture': args.teacher,
            'params': teacher_params,
            'val_acc': float(teacher_val_acc),
            'test_acc': float(teacher_test_metrics['accuracy'])
        },
        'improvement': {
            'test_acc_gain': float(student_test_metrics['accuracy'] - teacher_test_metrics['accuracy']),
            'param_reduction': float(100 * (1 - student_params / teacher_params))
        },
        'hyperparameters': {
            'temperature': args.temperature,
            'alpha': args.alpha,
            'beta': args.beta,
            'gamma': args.gamma
        }
    }
    
    with open(output_dir / 'logs' / 'final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print("\n" + "="*60)
    print(f"Results saved to: {output_dir}/logs")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
