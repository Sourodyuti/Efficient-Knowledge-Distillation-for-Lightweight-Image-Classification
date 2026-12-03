#!/usr/bin/env python3
"""
Cross-Architecture Knowledge Distillation
ResNet-18 (Trained) → EfficientNet-B0 (Student)
"""

import os
import sys
import argparse
import time
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data.military_loader import get_military_dataloaders
from src.distillation.kd_loss import DistillationLoss
from src.distillation.metrics import MetricsCalculator
from src.utils.logger import ExperimentLogger
from src.utils.reproducibility import set_seed
from src.utils.gpu_monitor import GPUMonitor

# Import models
from src.models.cnn.resnet import get_resnet_model
from src.models.cnn.efficientnet import get_efficientnet_model


def train_epoch(model, teacher_model, train_loader, criterion, optimizer, 
                device, scaler, temperature, alpha, metrics_calc):
    """Train for one epoch with cross-architecture KD"""
    model.train()
    teacher_model.eval()
    
    epoch_loss = 0.0
    kd_loss_sum = 0.0
    ce_loss_sum = 0.0
    all_preds = []
    all_labels = []
    
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            # Student forward pass
            student_outputs = model(inputs)
            
            # Teacher forward pass (no grad)
            with torch.no_grad():
                teacher_outputs = teacher_model(inputs)
            
            # Calculate KD loss
            loss, kd_loss, ce_loss = criterion(
                student_outputs, labels, teacher_outputs, 
                temperature, alpha, return_components=True
            )
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        epoch_loss += loss.item()
        kd_loss_sum += kd_loss.item()
        ce_loss_sum += ce_loss.item()
        
        _, predicted = student_outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = epoch_loss / len(train_loader)
    avg_kd_loss = kd_loss_sum / len(train_loader)
    avg_ce_loss = ce_loss_sum / len(train_loader)
    metrics = metrics_calc.calculate_metrics(all_labels, all_preds)
    
    return avg_loss, avg_kd_loss, avg_ce_loss, metrics


def validate(model, val_loader, criterion, device, metrics_calc):
    """Validate model"""
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = val_loss / len(val_loader)
    metrics = metrics_calc.calculate_metrics(all_labels, all_preds)
    
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser(description='Cross-Architecture KD: ResNet-18 → EfficientNet-B0')
    
    # Paths
    parser.add_argument('--teacher-checkpoint', type=str, required=True,
                        help='Path to trained ResNet-18 checkpoint')
    parser.add_argument('--output-dir', type=str, 
                        default='cross_arch_distillation/resnet18_to_efficientnet_b0',
                        help='Output directory')
    
    # Training parameters
    parser.add_argument('--dataset', type=str, default='military_vehicles')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--alpha', type=float, default=0.7)
    
    # Other options
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--mixed-precision', action='store_true', default=True)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir = output_dir / "checkpoints"
    log_dir = output_dir / "logs"
    checkpoint_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)
    
    # Initialize logger
    logger = ExperimentLogger(
        log_dir=str(log_dir),
        model_name="efficientnet_b0_cross_arch_student",
        config=vars(args)
    )
    
    # Load data
    print("Loading dataset...")
    train_loader, val_loader, test_loader, num_classes = get_military_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Load Teacher (ResNet-18)
    print(f"\n{'='*60}")
    print("Loading TEACHER: ResNet-18 (trained)")
    print(f"{'='*60}")
    print(f"Checkpoint: {args.teacher_checkpoint}")
    
    teacher_model = get_resnet_model('resnet18', num_classes, pretrained=False)
    teacher_checkpoint = torch.load(args.teacher_checkpoint, map_location=device)
    teacher_model.load_state_dict(teacher_checkpoint)
    teacher_model = teacher_model.to(device)
    teacher_model.eval()
    
    # Freeze teacher
    for param in teacher_model.parameters():
        param.requires_grad = False
    
    teacher_params = sum(p.numel() for p in teacher_model.parameters())
    print(f"Teacher parameters: {teacher_params:,} ({teacher_params/1e6:.2f}M)")
    
    # Evaluate teacher
    print("\nEvaluating teacher on validation set...")
    metrics_calc = MetricsCalculator(num_classes=num_classes)
    criterion_val = nn.CrossEntropyLoss()
    _, teacher_metrics = validate(teacher_model, val_loader, criterion_val, device, metrics_calc)
    print(f"Teacher Validation Accuracy: {teacher_metrics['accuracy']:.2f}%")
    
    # Load Student (EfficientNet-B0)
    print(f"\n{'='*60}")
    print("Loading STUDENT: EfficientNet-B0 (to be trained)")
    print(f"{'='*60}")
    
    student_model = get_efficientnet_model('efficientnet_b0', num_classes, args.pretrained)
    student_model = student_model.to(device)
    
    student_params = sum(p.numel() for p in student_model.parameters())
    trainable_params = sum(p.numel() for p in student_model.parameters() if p.requires_grad)
    print(f"Student parameters: {student_params:,} ({student_params/1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    print(f"Parameter reduction: {(1 - student_params/teacher_params)*100:.1f}%")
    
    # Setup training
    criterion = DistillationLoss()
    optimizer = optim.AdamW(student_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler() if args.mixed_precision else None
    
    gpu_monitor = GPUMonitor()
    
    # Training loop
    best_val_acc = 0.0
    best_epoch = 0
    
    print(f"\n{'='*60}")
    print("Starting Cross-Architecture Knowledge Distillation")
    print(f"{'='*60}")
    print(f"Teacher: ResNet-18 ({teacher_params/1e6:.2f}M params, {teacher_metrics['accuracy']:.2f}% val acc)")
    print(f"Student: EfficientNet-B0 ({student_params/1e6:.2f}M params)")
    print(f"Temperature: {args.temperature}, Alpha: {args.alpha}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print(f"{'='*60}\n")
    
    for epoch in range(args.epochs):
        epoch_start_time = time.time()
        
        # Train
        train_loss, kd_loss, ce_loss, train_metrics = train_epoch(
            student_model, teacher_model, train_loader, criterion, optimizer,
            device, scaler, args.temperature, args.alpha, metrics_calc
        )
        
        # Validate
        val_loss, val_metrics = validate(student_model, val_loader, criterion_val, device, metrics_calc)
        
        # Update scheduler
        scheduler.step()
        
        epoch_time = time.time() - epoch_start_time
        
        # Log metrics
        log_data = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_kd_loss': kd_loss,
            'train_ce_loss': ce_loss,
            'train_acc': train_metrics['accuracy'],
            'val_loss': val_loss,
            'val_acc': val_metrics['accuracy'],
            'lr': optimizer.param_groups[0]['lr'],
            'epoch_time': epoch_time,
            'gpu_memory_mb': gpu_monitor.get_memory_usage()
        }
        
        logger.log_epoch(log_data)
        
        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] "
                  f"Train Loss: {train_loss:.4f} (KD: {kd_loss:.4f}, CE: {ce_loss:.4f}), "
                  f"Train Acc: {train_metrics['accuracy']:.2f}% | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_metrics['accuracy']:.2f}% | "
                  f"Time: {epoch_time:.2f}s")
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            best_epoch = epoch + 1
            
            checkpoint_path = checkpoint_dir / f"best_acc_{best_val_acc:.2f}.pth"
            
            # Remove old checkpoint
            for old_ckpt in checkpoint_dir.glob("best_acc_*.pth"):
                old_ckpt.unlink()
            
            torch.save(student_model.state_dict(), checkpoint_path)
            
            # Save best metrics
            best_metrics = {
                'epoch': best_epoch,
                'train_loss': train_loss,
                'train_acc': train_metrics['accuracy'],
                'val_loss': val_loss,
                'val_acc': val_metrics['accuracy'],
                'val_precision': val_metrics['precision'],
                'val_recall': val_metrics['recall'],
                'val_f1': val_metrics['f1_score'],
                'teacher_val_acc': teacher_metrics['accuracy']
            }
            
            logger.save_best_metrics(best_metrics)
            
            print(f"  ✓ New best model saved! Val Acc: {best_val_acc:.2f}%")
    
    print(f"\n{'='*60}")
    print("Training completed!")
    print(f"{'='*60}")
    print(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
    print(f"Teacher validation accuracy: {teacher_metrics['accuracy']:.2f}%")
    
    if best_val_acc > teacher_metrics['accuracy']:
        improvement = best_val_acc - teacher_metrics['accuracy']
        print(f"🎉 Student OUTPERFORMED teacher by {improvement:.2f}%!")
    else:
        gap = teacher_metrics['accuracy'] - best_val_acc
        print(f"Student is {gap:.2f}% below teacher (still learning)")
    
    # Final evaluation on test set
    print(f"\n{'='*60}")
    print("Evaluating on test set...")
    print(f"{'='*60}")
    
    student_model.load_state_dict(torch.load(checkpoint_dir / f"best_acc_{best_val_acc:.2f}.pth"))
    test_loss, test_metrics = validate(student_model, test_loader, criterion_val, device, metrics_calc)
    
    print(f"\nStudent (EfficientNet-B0) Test Results:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.2f}%")
    print(f"  Precision: {test_metrics['precision']:.2f}%")
    print(f"  Recall:    {test_metrics['recall']:.2f}%")
    print(f"  F1-Score:  {test_metrics['f1_score']:.2f}%")
    
    # Evaluate teacher on test set
    _, teacher_test_metrics = validate(teacher_model, test_loader, criterion_val, device, metrics_calc)
    print(f"\nTeacher (ResNet-18) Test Results:")
    print(f"  Accuracy:  {teacher_test_metrics['accuracy']:.2f}%")
    
    # Save final results
    final_results = {
        'teacher': {
            'model': 'resnet18',
            'params': teacher_params,
            'val_acc': teacher_metrics['accuracy'],
            'test_acc': teacher_test_metrics['accuracy']
        },
        'student': {
            'model': 'efficientnet_b0',
            'params': student_params,
            'best_epoch': best_epoch,
            'val_acc': best_val_acc,
            'test_acc': test_metrics['accuracy'],
            'test_precision': test_metrics['precision'],
            'test_recall': test_metrics['recall'],
            'test_f1': test_metrics['f1_score']
        },
        'distillation': {
            'temperature': args.temperature,
            'alpha': args.alpha,
            'improvement_over_teacher_test': test_metrics['accuracy'] - teacher_test_metrics['accuracy']
        }
    }
    
    with open(log_dir / "cross_arch_final_results.json", 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("Results saved to:", log_dir)
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
