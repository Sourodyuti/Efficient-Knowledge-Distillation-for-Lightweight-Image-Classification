"""
Military Vehicles Dataset Loader - Works with splits.json (path-based)
"""

import os
from pathlib import Path
import json
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class MilitaryVehiclesDataset(Dataset):
    """Military Vehicles Classification Dataset"""
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Path to processed dataset directory
            split: 'train', 'val', or 'test'
            transform: torchvision transforms
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        
        # Load classes
        with open(self.root_dir / 'classes.json', 'r') as f:
            classes_data = json.load(f)
        self.classes = classes_data['names']
        self.num_classes = classes_data['num_classes']
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        
        # Load annotations to get labels
        annotations_df = pd.read_csv(self.root_dir / 'annotations.csv')
        # Create filename to label mapping
        self.filename_to_label = {}
        for _, row in annotations_df.iterrows():
            filename = row['filename']
            class_name = row['class'].lower().replace(' ', '_')
            if class_name in self.class_to_idx:
                label = self.class_to_idx[class_name]
                self.filename_to_label[filename] = label
        
        # Load splits
        with open(self.root_dir / 'splits.json', 'r') as f:
            splits = json.load(f)
        
        if split not in splits:
            raise ValueError(f"Split '{split}' not found in splits.json")
        
        split_data = splits[split]
        
        # Create samples list
        self.samples = []
        
        # Check if split_data is list of dicts or list of paths
        if split_data and isinstance(split_data[0], dict):
            # Format: [{"filename": "...", "label": ...}, ...]
            for item in split_data:
                img_path = Path(item['filename']) if 'filename' in item else Path(item['path'])
                label = item['label']
                if img_path.exists():
                    self.samples.append((str(img_path), label))
        else:
            # Format: ["path/to/image.jpg", ...]
            for img_path_str in split_data:
                img_path = Path(img_path_str)
                
                # Get filename only
                filename = img_path.name
                
                # Get label from annotations
                if filename in self.filename_to_label:
                    label = self.filename_to_label[filename]
                else:
                    # Fallback: try to infer from filename
                    label = self._infer_label_from_filename(filename)
                
                if img_path.exists():
                    self.samples.append((str(img_path), label))
        
        if len(self.samples) == 0:
            raise ValueError(f"No images found for {split} split")
        
        print(f"Loaded {split} split: {len(self.samples)} images")
    
    def _infer_label_from_filename(self, filename):
        """Infer label from filename as fallback"""
        filename_lower = filename.lower()
        
        keyword_map = {
            'truck': 0,  # military_truck
            'tank': 1,   # military_tank
            'military_aircraft': 2,
            'aircraft': 2,
            'helicopter': 3,  # military_helicopter
            'heli': 3,
            'car': 4,  # civilian_car
            'civilian_aircraft': 5,
            'plane': 5
        }
        
        for keyword, label in keyword_map.items():
            if keyword in filename_lower:
                return label
        
        return 0  # default
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Error loading {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color=(128, 128, 128))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(split='train', img_size=224):
    """Get transforms for train/val/test"""
    
    if split == 'train':
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_military_dataloaders(root_dir=None, batch_size=32, num_workers=4, img_size=224):
    """
    Get train, val, test dataloaders for military vehicles dataset
    
    Returns:
        train_loader, val_loader, test_loader, num_classes
    """
    
    if root_dir is None:
        root_dir = Path(__file__).parent.parent.parent / 'datasets' / 'military_vehicles' / 'processed'
    
    root_dir = Path(root_dir)
    
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset not found at {root_dir}")
    
    print(f"Loading dataset from: {root_dir}")
    
    # Get transforms
    train_transform = get_transforms('train', img_size)
    val_transform = get_transforms('val', img_size)
    test_transform = get_transforms('test', img_size)
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = MilitaryVehiclesDataset(root_dir, split='train', transform=train_transform)
    val_dataset = MilitaryVehiclesDataset(root_dir, split='val', transform=val_transform)
    test_dataset = MilitaryVehiclesDataset(root_dir, split='test', transform=test_transform)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    num_classes = train_dataset.num_classes
    
    print(f"\nDataLoaders created!")
    print(f"  Classes: {train_dataset.classes}")
    print(f"  Num classes: {num_classes}")
    
    return train_loader, val_loader, test_loader, num_classes


if __name__ == "__main__":
    print("="*60)
    print("Testing Military Vehicles DataLoader")
    print("="*60)
    
    try:
        train_loader, val_loader, test_loader, num_classes = get_military_dataloaders(
            batch_size=8,
            num_workers=2
        )
        
        print(f"\n{'='*60}")
        print("Dataset Statistics")
        print(f"{'='*60}")
        print(f"Num classes: {num_classes}")
        print(f"Train: {len(train_loader)} batches, {len(train_loader.dataset)} images")
        print(f"Val: {len(val_loader)} batches, {len(val_loader.dataset)} images")
        print(f"Test: {len(test_loader)} batches, {len(test_loader.dataset)} images")
        
        # Test batch
        print(f"\n{'='*60}")
        print("Testing batch loading...")
        print(f"{'='*60}")
        images, labels = next(iter(train_loader))
        print(f"Images shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Labels: {labels.tolist()}")
        print(f"Label range: {labels.min().item()} - {labels.max().item()}")
        
        # Check label distribution
        all_labels = [label for _, label in train_loader.dataset.samples[:100]]
        from collections import Counter
        print(f"Label distribution (first 100): {Counter(all_labels)}")
        
        print(f"\n{'='*60}")
        print("✓ DataLoader working correctly!")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"❌ Error: {e}")
        print(f"{'='*60}\n")
        import traceback
        traceback.print_exc()
