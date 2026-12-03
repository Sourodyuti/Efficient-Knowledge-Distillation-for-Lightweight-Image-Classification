#!/usr/bin/env python3
"""
ViT Knowledge Distillation Training
Teacher (ViT-Base) → Assistant (ViT-Small) → Student (ViT-Tiny)
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import json
import time

from src.data.military_loader import get_military_dataloaders
from src.models.vit.vit_models import get_vit_model
from src.distillation.kd_loss import DistillationLoss
from src.distillation.metrics import MetricsCalculator
from src.utils.logger import ExperimentLogger


def train_epoch(model, train_loader, optimizer, criterion, device, scaler, 
                teacher_model=None, temperature=4.0, alpha=0.7):
    """Train for one epoch"""
    model.train()
    if teacher_model is not None:
        teacher_model.eval()
    
    running_loss = 0.0
    running_kd_loss = 0.0
    running_ce_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            outputs = model(inputs)
            
            if teacher_model is None:
                # Teacher training (no distillation)
                loss = criterion(outputs, labels)
                kd_loss = torch.tensor(0.0)
                ce_loss = loss
            else:
                # Distillation training
                with torch.no_grad():
                    teacher_outputs = teacher_model(inputs)
                
                loss, kd_loss, ce_loss = criterion(
                    outputs, labels, teacher_outputs,
                    temperature=temperature, alpha=alpha, return_components=True
                )
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item() * inputs.size(0)
        running_kd_loss += kd_loss.item() * inputs.size(0)
        running_ce_loss += ce_loss.item() * inputs.size(0)
        
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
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
        for inputs, labels in tqdm(val_loader, desc="Validating"):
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
    parser = argparse.ArgumentParser(description='ViT Knowledge Distillation')
    parser.add_argument('--stage', type=str, required=True, 
                        choices=['teacher', 'assistant', 'student'],
                        help='Training stage')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.3, help='Weight decay')
    parser.add_argument('--temperature', type=float, default=4.0, help='Distillation temperature')
    parser.add_argument('--alpha', type=float, default=0.7, help='Distillation alpha')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Model configurations
    model_configs = {
        'teacher': 'vit_base',
        'assistant': 'vit_small',
        'student': 'vit_tiny'
    }
    
    # Create output directory
    output_dir = Path('vit_distillation/imagenet_pretrained/military_vehicles') / args.stage
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)
    
    # Logger
    config = vars(args)
    config['model'] = model_configs[args.stage]
    logger = ExperimentLogger(
        output_dir / 'logs',
        f'vit_{args.stage}',
        config
    )
    
    # Load data
    print("\nLoading dataset...")
    train_loader, val_loader, test_loader, num_classes = get_military_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    print(f"Number of classes: {num_classes}")
    
    # Create student model
    print(f"\n{'='*60}")
    print(f"Building {args.stage.upper()} model: {model_configs[args.stage]}")
    print(f"{'='*60}")
    
    model = get_vit_model(
        model_name=model_configs[args.stage],
        num_classes=num_classes,
        pretrained=(args.stage == 'teacher'),
        gradient_checkpointing=True
    )
    model = model.to(device)
    
    student_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {student_params:,} ({student_params/1e6:.2f}M)")
    
    # Load teacher if needed
    teacher_model = None
    if args.stage in ['assistant', 'student']:
        teacher_stage = 'teacher' if args.stage == 'assistant' else 'assistant'
        teacher_dir = Path('vit_distillation/imagenet_pretrained/military_vehicles') / teacher_stage
        
        # Find best checkpoint
        checkpoints = list((teacher_dir / 'checkpoints').glob('best_acc_*.pth'))
        if not checkpoints:
            raise FileNotFoundError(f"No teacher checkpoint found in {teacher_dir}/checkpoints")
        
        teacher_checkpoint = max(checkpoints, key=lambda p: float(p.stem.split('_')[-1].replace('.pth', '')))
        teacher_acc = float(teacher_checkpoint.stem.split('_')[-1].replace('.pth', ''))
        
        print(f"\n{'='*60}")
        print(f"Loading TEACHER: {teacher_stage.upper()} ({teacher_acc:.2f}%)")
        print(f"{'='*60}")
        
        teacher_model = get_vit_model(
            model_name=model_configs[teacher_stage],
            num_classes=num_classes,
            pretrained=False,
            gradient_checkpointing=True
        )
        
        teacher_model.load_state_dict(torch.load(teacher_checkpoint, map_location=device, weights_only=True))
        teacher_model = teacher_model.to(device)
        teacher_model.eval()
        
        for param in teacher_model.parameters():
            param.requires_grad = False
        
        teacher_params = sum(p.numel() for p in teacher_model.parameters())
        print(f"Teacher parameters: {teacher_params:,} ({teacher_params/1e6:.2f}M)")
        print(f"Compression ratio: {teacher_params/student_params:.2f}x")
    
    # Loss criterion
    criterion_val = nn.CrossEntropyLoss()
    if teacher_model is None:
        criterion = criterion_val
    else:
        criterion = DistillationLoss()
    
    # Optimizer & Scheduler
    optimizer = optim.AdamW(
        model.parameters(),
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
    
    # Metrics calculator
    metrics_calc = MetricsCalculator(num_classes)
    
    # Training info
    print(f"\n{'='*60}")
    print(f"Starting ViT {args.stage.upper()} Training")
    print(f"{'='*60}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    if teacher_model is not None:
        print(f"Temperature: {args.temperature}, Alpha: {args.alpha}")
    print(f"{'='*60}\n")
    
    # Training loop
    best_val_acc = 0.0
    best_epoch = 0
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        # Train
        train_loss, kd_loss, ce_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler,
            teacher_model, args.temperature, args.alpha
        )
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion_val, device, metrics_calc)
        val_acc = val_metrics['accuracy']
        
        # Update scheduler
        scheduler.step()
        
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
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% | "
              f"Time: {epoch_time:.2f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            
            checkpoint_path = output_dir / 'checkpoints' / f'best_acc_{val_acc:.2f}.pth'
            torch.save(model.state_dict(), checkpoint_path)
            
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
    print(f"\n{'='*60}")
    print("Training completed!")
    print(f"{'='*60}")
    print(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
    
    # Evaluate on test set
    print(f"\nEvaluating on test set...")
    model.load_state_dict(torch.load(output_dir / 'checkpoints' / f'best_acc_{best_val_acc:.2f}.pth', weights_only=True))
    _, test_metrics = validate(model, test_loader, criterion_val, device, metrics_calc)
    
    print(f"\nTest Results:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.2f}%")
    print(f"  Precision: {test_metrics['precision']:.2f}%")
    print(f"  Recall:    {test_metrics['recall']:.2f}%")
    print(f"  F1-Score:  {test_metrics['f1_score']:.2f}%")
    
    # Save final results
    final_results = {
        'stage': args.stage,
        'model': model_configs[args.stage],
        'test_acc': float(test_metrics['accuracy']),
        'test_precision': float(test_metrics['precision']),
        'test_recall': float(test_metrics['recall']),
        'test_f1': float(test_metrics['f1_score']),
        'val_acc': float(best_val_acc),
        'best_epoch': best_epoch,
        'total_params': student_params
    }
    
    if teacher_model is not None:
        final_results['teacher_params'] = teacher_params
        final_results['compression_ratio'] = float(teacher_params / student_params)
    
    with open(output_dir / 'logs' / 'final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print(f"\n✅ Results saved to: {output_dir}/logs")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
