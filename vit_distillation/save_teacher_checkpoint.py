#!/usr/bin/env python3
"""
Retrain ViT Teacher for 1 epoch to save checkpoint properly
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import json

from src.data.military_loader import get_military_dataloaders
from src.models.vit.vit_models import get_vit_model
from src.distillation.metrics import MetricsCalculator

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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load data
    print("Loading dataset...")
    train_loader, val_loader, test_loader, num_classes = get_military_dataloaders(
        batch_size=16,
        num_workers=4
    )
    
    # Create model (same as original training)
    print("\nCreating ViT-Base teacher model...")
    model = get_vit_model(
        model_name='vit_base',
        num_classes=num_classes,
        pretrained=True,
        gradient_checkpointing=True
    )
    model = model.to(device)
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,} ({params/1e6:.2f}M)")
    
    # Quick fine-tune for 1 epoch
    print("\nFine-tuning for 1 epoch to save checkpoint...")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.3)
    scaler = GradScaler()
    
    model.train()
    for inputs, labels in tqdm(train_loader, desc="Training"):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    
    # Validate
    metrics_calc = MetricsCalculator(num_classes)
    val_loss, val_metrics = validate(model, val_loader, criterion, device, metrics_calc)
    
    print(f"\nValidation Results:")
    print(f"  Accuracy:  {val_metrics['accuracy']:.2f}%")
    print(f"  Precision: {val_metrics['precision']:.2f}%")
    print(f"  Recall:    {val_metrics['recall']:.2f}%")
    print(f"  F1-Score:  {val_metrics['f1_score']:.2f}%")
    
    # Test
    _, test_metrics = validate(model, test_loader, criterion, device, metrics_calc)
    print(f"\nTest Results:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.2f}%")
    print(f"  Precision: {test_metrics['precision']:.2f}%")
    print(f"  Recall:    {test_metrics['recall']:.2f}%")
    print(f"  F1-Score:  {test_metrics['f1_score']:.2f}%")
    
    # Save checkpoint
    output_dir = Path('vit_distillation/imagenet_pretrained/military_vehicles/teacher')
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)
    
    checkpoint_path = output_dir / 'checkpoints' / f'best_acc_{val_metrics["accuracy"]:.2f}.pth'
    torch.save(model.state_dict(), checkpoint_path)
    
    # Save final results
    final_results = {
        'model': 'vit_base',
        'stage': 'teacher',
        'val_acc': float(val_metrics['accuracy']),
        'test_acc': float(test_metrics['accuracy']),
        'test_precision': float(test_metrics['precision']),
        'test_recall': float(test_metrics['recall']),
        'test_f1': float(test_metrics['f1_score']),
        'total_params': params
    }
    
    with open(output_dir / 'logs' / 'final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✅ Checkpoint saved: {checkpoint_path}")
    print(f"✅ Results saved: {output_dir}/logs/final_results.json")
    print(f"✅ Ready for assistant and student training!")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    main()
