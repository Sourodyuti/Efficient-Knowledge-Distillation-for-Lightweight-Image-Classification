#!/usr/bin/env python3
"""
Student-to-Student Knowledge Distillation
EfficientNet-B0 (88.63% accuracy) → MobileNetV2

This explores whether a well-trained student can effectively teach another student.
Expected: Better results than using ResNet-18 teacher due to higher teacher accuracy.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import argparse
import torch
import torch.nn as nn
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


def train_epoch(student, teacher, train_loader, optimizer, criterion, device, scaler, temperature, alpha):
    """Train for one epoch"""
    student.train()
    teacher.eval()
    
    running_loss = 0.0
    running_kd_loss = 0.0
    running_ce_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            # Student forward
            student_outputs = student(inputs)
            
            # Teacher forward (no grad)
            with torch.no_grad():
                teacher_outputs = teacher(inputs)
            
            # Calculate loss
            loss, kd_loss, ce_loss = criterion(
                student_outputs, labels, teacher_outputs, 
                temperature=temperature, alpha=alpha, return_components=True
            )
        
        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Statistics
        running_loss += loss.item() * inputs.size(0)
        running_kd_loss += kd_loss.item() * inputs.size(0)
        running_ce_loss += ce_loss.item() * inputs.size(0)
        
        _, predicted = torch.max(student_outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_kd_loss = running_kd_loss / total
    epoch_ce_loss = running_ce_loss / total
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_kd_loss, epoch_ce_loss, epoch_acc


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
    parser = argparse.ArgumentParser(description='Student-to-Student KD: EfficientNet-B0 → MobileNetV2')
    parser.add_argument('--teacher-checkpoint', type=str, 
                        default='cross_arch_distillation/resnet18_to_efficientnet_b0/checkpoints/best_acc_88.63.pth',
                        help='Path to EfficientNet-B0 teacher checkpoint')
    parser.add_argument('--student', type=str, default='mobilenetv2',
                        choices=['mobilenetv2', 'mobilenetv3_small'],
                        help='Student architecture')
    parser.add_argument('--output-dir', type=str, 
                        default='experiments/student_to_student',
                        help='Output directory')
    parser.add_argument('--epochs', type=int, default=300, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--temperature', type=float, default=4.0, help='Distillation temperature')
    parser.add_argument('--alpha', type=float, default=0.7, help='Distillation alpha')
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
    output_dir = Path(args.output_dir) / f"efficientnet_b0_to_{args.student}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)
    
    # Logger
    config = vars(args)
    logger = ExperimentLogger(
        output_dir / 'logs',
        f'{args.student}_from_efficientnet',
        config
    )
    
    # Load data
    print("\nLoading dataset...")
    train_loader, val_loader, test_loader, num_classes = get_military_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    print(f"Number of classes: {num_classes}")
    
    # Load teacher (EfficientNet-B0)
    print("\n" + "="*60)
    print("Loading TEACHER: EfficientNet-B0 (Best Student Model)")
    print("="*60)
    teacher_model = create_model('efficientnet_b0', num_classes=num_classes, pretrained=False)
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
    print(f"Teacher is the BEST trained model (EfficientNet-B0)!")
    
    # Create student
    print("\n" + "="*60)
    print(f"Loading STUDENT: {args.student.upper()}")
    print("="*60)
    student_model = create_model(args.student, num_classes=num_classes, pretrained=True)
    student_model = student_model.to(device)
    
    student_params = sum(p.numel() for p in student_model.parameters())
    print(f"Student parameters: {student_params:,} ({student_params/1e6:.2f}M)")
    print(f"Parameter reduction: {100*(1 - student_params/teacher_params):.1f}%")
    print(f"Compression ratio: {teacher_params/student_params:.1f}x")
    
    # Distillation loss
    criterion = DistillationLoss()
    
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
    print("Starting STUDENT-TO-STUDENT Knowledge Distillation")
    print("="*60)
    print(f"Teacher: EfficientNet-B0 ({teacher_params/1e6:.2f}M params, {teacher_val_acc:.2f}% val acc)")
    print(f"Student: {args.student.upper()} ({student_params/1e6:.2f}M params)")
    print(f"Compression: {teacher_params/student_params:.1f}x parameter reduction")
    print(f"Temperature: {args.temperature}, Alpha: {args.alpha}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print("="*60 + "\n")
    
    # Training loop
    best_val_acc = 0.0
    best_epoch = 0
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        # Train
        train_loss, kd_loss, ce_loss, train_acc = train_epoch(
            student_model, teacher_model, train_loader,
            optimizer, criterion, device, scaler,
            args.temperature, args.alpha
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
              f"Train Loss: {train_loss:.4f} (KD: {kd_loss:.4f}, CE: {ce_loss:.4f}), "
              f"Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% | "
              f"Time: {epoch_time:.2f}s")
        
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
    
    gap = best_val_acc - teacher_val_acc
    if gap >= -1.0:  # Within 1% of teacher
        print(f"🎯 Student matched teacher performance! Gap: {gap:+.2f}%")
    else:
        print(f"Gap from teacher: {gap:.2f}%")
    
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
    
    print(f"\nTeacher (EfficientNet-B0) Test Results:")
    print(f"  Accuracy:  {teacher_test_metrics['accuracy']:.2f}%")
    
    # Save final results
    final_results = {
        'method': 'student_to_student_kd',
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
            'architecture': 'efficientnet_b0',
            'params': teacher_params,
            'val_acc': float(teacher_val_acc),
            'test_acc': float(teacher_test_metrics['accuracy'])
        },
        'compression': {
            'param_reduction_percent': float(100 * (1 - student_params / teacher_params)),
            'compression_ratio': float(teacher_params / student_params),
            'accuracy_retention': float(student_test_metrics['accuracy'] / teacher_test_metrics['accuracy'] * 100)
        },
        'hyperparameters': {
            'temperature': args.temperature,
            'alpha': args.alpha,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr
        }
    }
    
    with open(output_dir / 'logs' / 'final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print("\n" + "="*60)
    print(f"Results saved to: {output_dir}/logs")
    print(f"  - Training log CSV: {args.student}_from_efficientnet_log.csv")
    print(f"  - Best metrics: {args.student}_from_efficientnet_best_metrics.json")
    print(f"  - Final results: final_results.json")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
