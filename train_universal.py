#!/usr/bin/env python3
"""
Universal Knowledge Distillation Training Script
Supports: ResNet, MobileNet, EfficientNet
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

# Import model loaders
from src.models.cnn.resnet import get_resnet_model
from src.models.cnn.mobilenet import get_mobilenet_model
from src.models.cnn.efficientnet import get_efficientnet_model


def get_model(architecture, model_name, num_classes=6, pretrained=True):
    """Load model based on architecture family"""
    if architecture == 'resnet':
        return get_resnet_model(model_name, num_classes, pretrained)
    elif architecture == 'mobilenet':
        return get_mobilenet_model(model_name, num_classes, pretrained)
    elif architecture == 'efficientnet':
        return get_efficientnet_model(model_name, num_classes, pretrained)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")


def train_epoch(model, teacher_model, train_loader, criterion, optimizer, 
                device, scaler, stage, temperature, alpha, metrics_calc):
    """Train for one epoch"""
    model.train()
    if teacher_model is not None:
        teacher_model.eval()
    
    epoch_loss = 0.0
    all_preds = []
    all_labels = []
    
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            outputs = model(inputs)
            
            if teacher_model is not None and stage != 'teacher':
                with torch.no_grad():
                    teacher_outputs = teacher_model(inputs)
                loss = criterion(outputs, labels, teacher_outputs, temperature, alpha)
            else:
                loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        epoch_loss += loss.item()
        
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = epoch_loss / len(train_loader)
    metrics = metrics_calc.calculate_metrics(all_labels, all_preds)
    
    return avg_loss, metrics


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
    parser = argparse.ArgumentParser(description='Universal KD Training')
    
    # Architecture selection
    parser.add_argument('--architecture', type=str, required=True,
                        choices=['resnet', 'mobilenet', 'efficientnet'],
                        help='Model architecture family')
    parser.add_argument('--model', type=str, required=True,
                        help='Specific model name')
    parser.add_argument('--stage', type=str, required=True,
                        choices=['teacher', 'assistant', 'student'])
    
    # Teacher/Assistant models
    parser.add_argument('--model-teacher', type=str, default=None)
    parser.add_argument('--model-assistant', type=str, default=None)
    parser.add_argument('--teacher-checkpoint', type=str, default=None)
    parser.add_argument('--assistant-checkpoint', type=str, default=None)
    
    # Training parameters
    parser.add_argument('--dataset', type=str, default='military_vehicles')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=0.1)
    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--alpha', type=float, default=0.7)
    
    # Other options
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--mixed-precision', action='store_true', default=True)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(f"{args.architecture}_distillation/imagenet_pretrained/{args.dataset}/{args.stage}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir = output_dir / "checkpoints"
    log_dir = output_dir / "logs"
    checkpoint_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)
    
    # Initialize logger
    logger = ExperimentLogger(
        log_dir=str(log_dir),
        model_name=f"{args.model}_{args.stage}",
        config=vars(args)
    )
    
    # Load data
    print("Loading dataset...")
    train_loader, val_loader, test_loader, num_classes = get_military_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Load model
    print(f"Loading {args.architecture} model: {args.model}")
    model = get_model(args.architecture, args.model, num_classes, args.pretrained)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Load teacher/assistant if needed
    teacher_model = None
    if args.stage in ['assistant', 'student']:
        if args.stage == 'assistant':
            teacher_name = args.model_teacher
            teacher_checkpoint = args.teacher_checkpoint
        else:  # student
            teacher_name = args.model_assistant
            teacher_checkpoint = args.assistant_checkpoint
        
        print(f"Loading teacher model: {teacher_name}")
        teacher_model = get_model(args.architecture, teacher_name, num_classes, args.pretrained)
        
        if teacher_checkpoint:
            print(f"Loading teacher checkpoint: {teacher_checkpoint}")
            teacher_model.load_state_dict(torch.load(teacher_checkpoint, map_location=device))
        
        teacher_model = teacher_model.to(device)
        teacher_model.eval()
        
        for param in teacher_model.parameters():
            param.requires_grad = False
    
    # Setup training
    criterion = DistillationLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler() if args.mixed_precision else None
    
    metrics_calc = MetricsCalculator(num_classes=num_classes)
    gpu_monitor = GPUMonitor()
    
    # Training loop
    best_val_acc = 0.0
    best_epoch = 0
    
    print("\nStarting training...")
    for epoch in range(args.epochs):
        epoch_start_time = time.time()
        
        # Train
        train_loss, train_metrics = train_epoch(
            model, teacher_model, train_loader, criterion, optimizer,
            device, scaler, args.stage, args.temperature, args.alpha, metrics_calc
        )
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, device, metrics_calc)
        
        # Update scheduler
        scheduler.step()
        
        epoch_time = time.time() - epoch_start_time
        
        # Log metrics
        log_data = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_metrics['accuracy'],
            'val_loss': val_loss,
            'val_acc': val_metrics['accuracy'],
            'lr': optimizer.param_groups[0]['lr'],
            'epoch_time': epoch_time,
            'gpu_memory_mb': gpu_monitor.get_memory_usage()
        }
        
        logger.log_epoch(log_data)
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_metrics['accuracy']:.2f}% | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_metrics['accuracy']:.2f}% | "
                  f"Time: {epoch_time:.2f}s")
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            best_epoch = epoch + 1
            
            checkpoint_path = checkpoint_dir / f"best_acc_{best_val_acc:.2f}.pth"
            torch.save(model.state_dict(), checkpoint_path)
            
            # Save best metrics
            best_metrics = {
                'epoch': best_epoch,
                'train_loss': train_loss,
                'train_acc': train_metrics['accuracy'],
                'val_loss': val_loss,
                'val_acc': val_metrics['accuracy'],
                'val_precision': val_metrics['precision'],
                'val_recall': val_metrics['recall'],
                'val_f1': val_metrics['f1_score']
            }
            
            logger.save_best_metrics(best_metrics)
    
    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    model.load_state_dict(torch.load(checkpoint_dir / f"best_acc_{best_val_acc:.2f}.pth"))
    test_loss, test_metrics = validate(model, test_loader, criterion, device, metrics_calc)
    
    print(f"Test Accuracy: {test_metrics['accuracy']:.2f}%")
    print(f"Test Precision: {test_metrics['precision']:.2f}%")
    print(f"Test Recall: {test_metrics['recall']:.2f}%")
    print(f"Test F1-Score: {test_metrics['f1_score']:.2f}%")
    
    # Save final results
    final_results = {
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'test_acc': test_metrics['accuracy'],
        'test_precision': test_metrics['precision'],
        'test_recall': test_metrics['recall'],
        'test_f1': test_metrics['f1_score'],
        'total_params': total_params,
        'trainable_params': trainable_params
    }
    
    with open(log_dir / f"{args.model}_{args.stage}_final_results.json", 'w') as f:
        json.dump(final_results, f, indent=2)


if __name__ == "__main__":
    main()
