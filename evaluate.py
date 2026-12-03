#!/usr/bin/env python3
"""
Evaluation script for trained models
"""

import argparse
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
import json

from src.data.military_loader import get_military_dataloaders
from src.models.cnn import create_model
from src.distillation.metrics import MetricsCalculator


def evaluate(model, dataloader, device, num_classes):
    """Evaluate model on dataset"""
    model.eval()
    metrics_calc = MetricsCalculator(num_classes)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Evaluating'):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    metrics = metrics_calc.calculate_metrics(all_labels, all_preds)
    
    return metrics


def load_class_info():
    """Load class information from dataset"""
    classes_path = Path('datasets/military_vehicles/processed/classes.json')
    if classes_path.exists():
        with open(classes_path, 'r') as f:
            classes_data = json.load(f)
        
        # Handle both formats
        if isinstance(classes_data, dict):
            class_names = classes_data.get('names', [])
            num_classes = classes_data.get('num_classes', len(class_names))
        elif isinstance(classes_data, list):
            class_names = classes_data
            num_classes = len(class_names)
        else:
            class_names = ['class_0', 'class_1', 'class_2', 'class_3', 'class_4', 'class_5']
            num_classes = 6
    else:
        class_names = ['class_0', 'class_1', 'class_2', 'class_3', 'class_4', 'class_5']
        num_classes = 6
    
    return class_names, num_classes


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--arch', type=str, default='efficientnet_b0', 
                        choices=['resnet18', 'resnet34', 'resnet50', 'efficientnet_b0', 
                                'mobilenetv2', 'mobilenetv3_small'],
                        help='Model architecture')
    parser.add_argument('--dataset', type=str, default='military_vehicles', help='Dataset name')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--num-classes', type=int, default=None, help='Number of classes (auto-detect if not specified)')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load class information
    class_names, num_classes_detected = load_class_info()
    
    # Use detected or specified num_classes
    num_classes = args.num_classes if args.num_classes is not None else num_classes_detected
    
    print(f"\nDataset: {args.dataset}")
    print(f"Classes: {class_names}")
    print(f"Number of classes: {num_classes}")
    
    # Load data
    print(f"\nLoading dataloaders...")
    dataloaders = get_military_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Handle different return formats
    if isinstance(dataloaders, tuple):
        test_loader = dataloaders[2]  # train, val, test
    else:
        test_loader = dataloaders
    
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    print(f"\nCreating {args.arch} model with {num_classes} classes...")
    model = create_model(args.arch, num_classes=num_classes, pretrained=False)
    
    # Load checkpoint
    print(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch_info = checkpoint.get('epoch', 'unknown')
        print(f"✓ Loaded from epoch {epoch_info}")
    else:
        model.load_state_dict(checkpoint)
        print(f"✓ Loaded checkpoint")
    
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    
    # Evaluate
    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print('='*60)
    
    metrics = evaluate(model, test_loader, device, num_classes)
    
    print(f"\nTest Accuracy:  {metrics['accuracy']:.2f}%")
    print(f"Test Precision: {metrics['precision']:.2f}%")
    print(f"Test Recall:    {metrics['recall']:.2f}%")
    print(f"Test F1-Score:  {metrics['f1_score']:.2f}%")
    
    # Save results
    checkpoint_path = Path(args.checkpoint)
    results_path = checkpoint_path.parent.parent / 'logs' / f'evaluation_results_{args.arch}.json'
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    results = {
        'checkpoint': str(args.checkpoint),
        'architecture': args.arch,
        'dataset': args.dataset,
        'num_classes': num_classes,
        'class_names': class_names,
        'parameters': total_params,
        'test_accuracy': float(metrics['accuracy']),
        'test_precision': float(metrics['precision']),
        'test_recall': float(metrics['recall']),
        'test_f1_score': float(metrics['f1_score'])
    }
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: {results_path}")
    print('='*60 + '\n')


if __name__ == '__main__':
    main()
