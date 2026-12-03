#!/usr/bin/env python3
"""
Multi-Teacher Knowledge Distillation
Ensemble of multiple teachers to teach one student
Expected: +2-3% accuracy boost over single teacher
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






class MultiTeacherDistillationLoss(nn.Module):
    """Multi-Teacher Knowledge Distillation Loss"""
    def __init__(self, teacher_weights=None):
        super().__init__()
        self.teacher_weights = teacher_weights
        self.kd_loss = DistillationLoss()
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, student_logits, labels, teacher_logits_list, temperature=4.0, alpha=0.7):
        """
        Calculate multi-teacher distillation loss
        Args:
            student_logits: Student output logits
            labels: Ground truth labels
            teacher_logits_list: List of teacher logits
            temperature: Distillation temperature
            alpha: Weight for KD vs CE loss
        """
        # Cross-entropy loss
        ce_loss_val = self.ce_loss(student_logits, labels)
        
        # Multi-teacher KD loss
        kd_loss_val = 0.0
        num_teachers = len(teacher_logits_list)
        
        # Default equal weights if not specified
        if self.teacher_weights is None:
            weights = [1.0 / num_teachers] * num_teachers
        else:
            weights = self.teacher_weights
        
        # Combine teacher knowledge
        for i, teacher_logits in enumerate(teacher_logits_list):
            # Soft targets
            soft_student = F.log_softmax(student_logits / temperature, dim=1)
            soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
            
            # KL divergence
            teacher_kd = F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (temperature ** 2)
            kd_loss_val += weights[i] * teacher_kd
        
        # Combined loss
        total_loss = alpha * kd_loss_val + (1 - alpha) * ce_loss_val
        
        return total_loss, kd_loss_val, ce_loss_val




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


def train_epoch(student, teachers, train_loader, optimizer, criterion, device, scaler, temperature, alpha):
    """Train for one epoch with multi-teacher distillation"""
    student.train()
    for teacher in teachers:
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
            
            # Teachers forward (no grad)
            teacher_outputs_list = []
            with torch.no_grad():
                for teacher in teachers:
                    teacher_outputs = teacher(inputs)
                    teacher_outputs_list.append(teacher_outputs)
            
            # Calculate loss
            loss, kd_loss, ce_loss = criterion(
                student_outputs, labels, teacher_outputs_list,
                temperature, alpha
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
    parser = argparse.ArgumentParser(description='Multi-Teacher Knowledge Distillation')
    parser.add_argument('--teachers', type=str, default='resnet18,resnet34,resnet50',
                        help='Comma-separated list of teacher architectures')
    parser.add_argument('--teacher-checkpoints', type=str,
                        default='results/checkpoints/student/best_acc_89.66.pth,'
                                'results/checkpoints/assistant/best_acc_88.04.pth,'
                                'results/checkpoints/teacher/best_acc_88.77.pth',
                        help='Comma-separated list of teacher checkpoint paths')
    parser.add_argument('--teacher-weights', type=str, default=None,
                        help='Comma-separated teacher weights (e.g., "0.5,0.3,0.2"). If None, uses equal weights')
    parser.add_argument('--student', type=str, default='efficientnet_b0', help='Student architecture')
    parser.add_argument('--output-dir', type=str, 
                        default='experiments/multi_teacher_kd',
                        help='Output directory')
    parser.add_argument('--epochs', type=int, default=300, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--temperature', type=float, default=4.0, help='Distillation temperature')
    parser.add_argument('--alpha', type=float, default=0.7, help='Distillation alpha')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Parse teacher info
    teacher_archs = args.teachers.split(',')
    teacher_checkpoint_paths = args.teacher_checkpoints.split(',')
    
    if len(teacher_archs) != len(teacher_checkpoint_paths):
        raise ValueError("Number of teachers must match number of checkpoints")
    
    # Parse teacher weights
    if args.teacher_weights:
        teacher_weights = [float(w) for w in args.teacher_weights.split(',')]
        if len(teacher_weights) != len(teacher_archs):
            raise ValueError("Number of weights must match number of teachers")
        # Normalize weights
        weight_sum = sum(teacher_weights)
        teacher_weights = [w / weight_sum for w in teacher_weights]
    else:
        teacher_weights = None
    
    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    print(f"Random seed set to {args.seed}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    teacher_names = '_'.join(teacher_archs)
    output_dir = Path(args.output_dir) / f"{teacher_names}_to_{args.student}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)
    
    # Logger
    config = vars(args)
    logger = ExperimentLogger(
        output_dir / 'logs',
        f'{args.student}_multi_teacher',
        config
    )
    
    # Load data
    print("\nLoading dataset...")
    train_loader, val_loader, test_loader, num_classes = get_military_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    print(f"Number of classes: {num_classes}")
    
    # Load teachers
    print("\n" + "="*60)
    print(f"Loading {len(teacher_archs)} TEACHERS")
    print("="*60)
    
    teachers = []
    teacher_params_list = []
    teacher_val_accs = []
    
    metrics_calc = MetricsCalculator(num_classes)
    criterion_val = nn.CrossEntropyLoss()
    
    for i, (arch, checkpoint_path) in enumerate(zip(teacher_archs, teacher_checkpoint_paths)):
        print(f"\nTeacher {i+1}: {arch.upper()}")
        
        # Load model
        teacher_model = create_model(arch, num_classes=num_classes, pretrained=False)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        if 'model_state_dict' in checkpoint:
            teacher_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            teacher_model.load_state_dict(checkpoint)
        
        teacher_model = teacher_model.to(device)
        teacher_model.eval()
        
        # Count parameters
        params = sum(p.numel() for p in teacher_model.parameters())
        teacher_params_list.append(params)
        print(f"  Parameters: {params:,} ({params/1e6:.2f}M)")
        
        # Evaluate
        _, metrics = validate(teacher_model, val_loader, criterion_val, device, metrics_calc)
        val_acc = metrics['accuracy']
        teacher_val_accs.append(val_acc)
        print(f"  Validation Accuracy: {val_acc:.2f}%")
        
        teachers.append(teacher_model)
    
    avg_teacher_val_acc = sum(teacher_val_accs) / len(teacher_val_accs)
    print(f"\nAverage Teacher Validation Accuracy: {avg_teacher_val_acc:.2f}%")
    
    if teacher_weights:
        print(f"Teacher Weights: {[f'{w:.2f}' for w in teacher_weights]}")
    else:
        print(f"Teacher Weights: Equal (1/{len(teachers)} each)")
    
    # Create student
    print("\n" + "="*60)
    print(f"Loading STUDENT: {args.student.upper()}")
    print("="*60)
    student_model = create_model(args.student, num_classes=num_classes, pretrained=True)
    student_model = student_model.to(device)
    
    student_params = sum(p.numel() for p in student_model.parameters())
    avg_teacher_params = sum(teacher_params_list) / len(teacher_params_list)
    print(f"Student parameters: {student_params:,} ({student_params/1e6:.2f}M)")
    print(f"Average teacher parameters: {avg_teacher_params:,} ({avg_teacher_params/1e6:.2f}M)")
    print(f"Parameter reduction vs avg teacher: {100*(1 - student_params/avg_teacher_params):.1f}%")
    
    # Multi-teacher distillation loss
    criterion = MultiTeacherDistillationLoss(teacher_weights=teacher_weights)
    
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
    print("Starting MULTI-TEACHER Knowledge Distillation")
    print("="*60)
    print(f"Teachers: {', '.join([f'{arch} ({p/1e6:.2f}M)' for arch, p in zip(teacher_archs, teacher_params_list)])}")
    print(f"Student: {args.student.upper()} ({student_params/1e6:.2f}M params)")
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
            student_model, teachers, train_loader,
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
    print(f"Average teacher validation accuracy: {avg_teacher_val_acc:.2f}%")
    print(f"Improvement over avg teacher: {best_val_acc - avg_teacher_val_acc:+.2f}%")
    
    # Evaluate on test set
    print("\n" + "="*60)
    print("Evaluating on test set...")
    print("="*60 + "\n")
    
    # Load best model
    best_checkpoint = torch.load(output_dir / 'checkpoints' / f'best_acc_{best_val_acc:.2f}.pth', weights_only=False)
    student_model.load_state_dict(best_checkpoint['model_state_dict'])
    
    # Test student
    _, student_test_metrics = validate(student_model, test_loader, criterion_val, device, metrics_calc)
    
    # Test teachers
    teacher_test_accs = []
    for i, teacher in enumerate(teachers):
        _, teacher_metrics = validate(teacher, test_loader, criterion_val, device, metrics_calc)
        teacher_test_accs.append(teacher_metrics['accuracy'])
        print(f"Teacher {i+1} ({teacher_archs[i]}): {teacher_metrics['accuracy']:.2f}%")
    
    avg_teacher_test_acc = sum(teacher_test_accs) / len(teacher_test_accs)
    
    print(f"\nStudent ({args.student.upper()}) Test Results:")
    print(f"  Accuracy:  {student_test_metrics['accuracy']:.2f}%")
    print(f"  Precision: {student_test_metrics['precision']:.2f}%")
    print(f"  Recall:    {student_test_metrics['recall']:.2f}%")
    print(f"  F1-Score:  {student_test_metrics['f1_score']:.2f}%")
    
    print(f"\nAverage Teacher Test Accuracy: {avg_teacher_test_acc:.2f}%")
    print(f"Improvement: {student_test_metrics['accuracy'] - avg_teacher_test_acc:+.2f}%")
    
    # Save final results
    final_results = {
        'method': 'multi_teacher_kd',
        'student': {
            'architecture': args.student,
            'params': student_params,
            'val_acc': float(best_val_acc),
            'test_acc': float(student_test_metrics['accuracy']),
            'test_precision': float(student_test_metrics['precision']),
            'test_recall': float(student_test_metrics['recall']),
            'test_f1': float(student_test_metrics['f1_score'])
        },
        'teachers': [
            {
                'architecture': arch,
                'params': int(params),
                'test_acc': float(test_acc)
            }
            for arch, params, test_acc in zip(teacher_archs, teacher_params_list, teacher_test_accs)
        ],
        'avg_teacher_test_acc': float(avg_teacher_test_acc),
        'improvement': {
            'test_acc_gain': float(student_test_metrics['accuracy'] - avg_teacher_test_acc),
            'param_reduction': float(100 * (1 - student_params / avg_teacher_params))
        },
        'hyperparameters': {
            'temperature': args.temperature,
            'alpha': args.alpha,
            'teacher_weights': teacher_weights
        }
    }
    
    with open(output_dir / 'logs' / 'final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print("\n" + "="*60)
    print(f"✓ Results saved to: {output_dir}/logs")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
