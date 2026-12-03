#!/usr/bin/env python3
"""
Military Vehicles Dataset Setup Script
=======================================

ONE-COMMAND SETUP for Military and Civilian Vehicles Classification Dataset
Source: https://data.mendeley.com/datasets/njdjkbxdpn/1

USAGE FOR TEAMMATES:
-------------------
1. Download 'Military and Civilian Vehicles Classification.zip' from the link above
2. Place the ZIP file in: datasets/military_vehicles/
3. Run: python setup_dataset.py
4. Done! Dataset ready for training.

Dataset Info:
- 6772 images (6642 positive, 130 negative)
- 11528 objects across 6 classes
- Classes: Military Truck, Tank, Aircraft, Helicopter, Civilian Car, Aircraft
- 80/10/10 train/val/test split

Output Structure:
datasets/military_vehicles/
├── processed/
│   ├── images/                 # All 6772 images
│   ├── train/                  # Training set (80%)
│   ├── val/                    # Validation set (10%)
│   ├── test/                   # Test set (10%)
│   ├── splits.json             # Split file paths
│   ├── classes.json            # Class mapping
│   ├── dataset_info.json       # Dataset statistics
│   └── annotations.csv         # Processed annotations
└── raw/                        # Original extracted files (can delete after)

Author: Sourodyuti Biswas Sanyal
Date: January 2026
"""

import os
import sys
import zipfile
import shutil
import json
from pathlib import Path
from typing import List, Dict, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Try to import PIL, give helpful error if missing
try:
    from PIL import Image
except ImportError:
    print("❌ PIL/Pillow not installed!")
    print("Run: pip install pillow pandas scikit-learn tqdm")
    sys.exit(1)


class MilitaryVehiclesSetup:
    """Complete dataset setup automation."""
    
    # Class definitions
    CLASS_NAMES = [
        'military_truck',
        'military_tank', 
        'military_aircraft',
        'military_helicopter',
        'civilian_car',
        'civilian_aircraft'
    ]
    
    CLASS_MAPPING = {i: name for i, name in enumerate(CLASS_NAMES)}
    
    def __init__(self, root_dir: str = '.'):
        """
        Initialize setup.
        
        Args:
            root_dir: Root directory (defaults to current directory)
        """
        self.root_dir = Path(root_dir).resolve()
        self.raw_dir = self.root_dir / 'raw'
        self.processed_dir = self.root_dir / 'processed'
        
        # Expected ZIP file name
        # Check both locations
        zip_locations = [
            self.root_dir / 'Military and Civilian Vehicles Classification.zip',
            self.root_dir / 'downloads' / 'Military and Civilian Vehicles Classification.zip'
        ]
        self.zip_file = next((z for z in zip_locations if z.exists()), zip_locations[0])
        # self.zip_file = self.root_dir / 'Military and Civilian Vehicles Classification.zip'
        
        print("="*70)
        print("🚀 MILITARY VEHICLES DATASET SETUP")
        print("="*70)
        print(f"📁 Working directory: {self.root_dir}")
        print()
    
    def check_prerequisites(self) -> bool:
        """Check if ZIP file exists."""
        if not self.zip_file.exists():
            print("❌ ZIP file not found!")
            print()
            print("📥 DOWNLOAD INSTRUCTIONS:")
            print("1. Visit: https://data.mendeley.com/datasets/njdjkbxdpn/1")
            print("2. Download: 'Military and Civilian Vehicles Classification.zip'")
            print(f"3. Place it here: {self.root_dir}/")
            print(f"4. Run: python {Path(__file__).name}")
            print()
            return False
        
        print(f"✅ Found ZIP: {self.zip_file.name}")
        print(f"   Size: {self.zip_file.stat().st_size / (1024**2):.1f} MB")
        print()
        return True
    
    def extract_dataset(self):
        """Extract ZIP file."""
        print("📦 STEP 1: Extracting dataset...")
        
        # Clean raw directory if exists
        if self.raw_dir.exists():
            print(f"   Cleaning existing raw/ directory...")
            shutil.rmtree(self.raw_dir)
        
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract ZIP
        print(f"   Extracting {self.zip_file.name}...")
        with zipfile.ZipFile(self.zip_file, 'r') as zip_ref:
            # Show progress
            members = zip_ref.namelist()
            for member in tqdm(members, desc="   Extracting", ncols=70):
                zip_ref.extract(member, self.raw_dir)
        
        print("   ✅ Extraction complete!")
        print()
    
    def find_dataset_structure(self) -> Dict:
        """Find images and annotations."""
        print("🔍 STEP 2: Analyzing dataset structure...")
        
        # Find the main dataset folder (it's nested)
        dataset_folders = list(self.raw_dir.rglob('Images'))
        if not dataset_folders:
            print("   ❌ Images folder not found!")
            return None
        
        images_dir = dataset_folders[0]
        labels_dir = images_dir.parent / 'Labels'
        
        print(f"   📁 Images: {images_dir}")
        print(f"   📁 Labels: {labels_dir}")
        
        # Find CSV annotations
        csv_format_dir = labels_dir / 'CSV Format'
        csv_files = list(csv_format_dir.glob('*.csv')) if csv_format_dir.exists() else []
        
        # Count images
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.jpeg'))
        
        print(f"   ✅ Found {len(image_files)} images")
        print(f"   ✅ Found {len(csv_files)} CSV files")
        print()
        
        return {
            'images_dir': images_dir,
            'labels_dir': labels_dir,
            'csv_files': csv_files,
            'image_files': image_files
        }
    
    def process_annotations(self, csv_files: List[Path]) -> pd.DataFrame:
        """Process CSV annotations."""
        print("📋 STEP 3: Processing annotations...")
        
        all_annotations = []
        
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                all_annotations.append(df)
                print(f"   ✅ Loaded {csv_file.name}: {df.shape[0]} rows")
            except Exception as e:
                print(f"   ⚠️  Skipped {csv_file.name}: {e}")
        
        if not all_annotations:
            print("   ❌ No valid CSV files found!")
            return None
        
        # Combine all annotations
        combined_df = pd.concat(all_annotations, ignore_index=True)
        
        # Show sample
        print(f"\n   Combined annotations: {combined_df.shape}")
        print(f"   Columns: {list(combined_df.columns)}")
        
        # Detect column format
        if 'filename' in combined_df.columns or 'image' in combined_df.columns:
            print("   ✅ Standard CSV format detected")
        elif len(combined_df.columns) >= 5:
            print("   ✅ YOLO-style format detected")
        else:
            print("   ⚠️  Unknown format, will use as-is")
        
        print()
        return combined_df
    
    def organize_images(self, image_files: List[Path], annotations_df: pd.DataFrame):
        """Copy and organize images."""
        print("🖼️  STEP 4: Organizing images...")
        
        # Create processed directories
        dirs = [
            self.processed_dir / 'images',
            self.processed_dir / 'train',
            self.processed_dir / 'val',
            self.processed_dir / 'test'
        ]
        
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        
        processed_images_dir = self.processed_dir / 'images'
        
        # Copy all images
        print(f"   Copying {len(image_files)} images...")
        valid_images = []
        
        for img_path in tqdm(image_files, desc="   Copying", ncols=70):
            try:
                # Verify image can be opened
                with Image.open(img_path) as img:
                    img.verify()
                
                # Copy to processed
                dest = processed_images_dir / img_path.name
                shutil.copy2(img_path, dest)
                valid_images.append(dest)
                
            except Exception as e:
                print(f"   ⚠️  Skipped {img_path.name}: {e}")
        
        print(f"   ✅ Copied {len(valid_images)} valid images")
        print()
        
        return valid_images
    
    def create_splits(self, image_paths: List[Path], annotations_df: pd.DataFrame) -> Dict:
        """Create train/val/test splits."""
        print("✂️  STEP 5: Creating train/val/test splits...")
        
        # 80/10/10 split
        train_paths, temp_paths = train_test_split(
            image_paths, test_size=0.2, random_state=42
        )
        val_paths, test_paths = train_test_split(
            temp_paths, test_size=0.5, random_state=42
        )
        
        splits = {
            'train': [str(p) for p in train_paths],
            'val': [str(p) for p in val_paths],
            'test': [str(p) for p in test_paths]
        }
        
        print(f"   📊 Train: {len(train_paths)} images (80%)")
        print(f"   📊 Val:   {len(val_paths)} images (10%)")
        print(f"   📊 Test:  {len(test_paths)} images (10%)")
        print()
        
        return splits
    
    def save_metadata(self, splits: Dict, annotations_df: pd.DataFrame):
        """Save all metadata files."""
        print("💾 STEP 6: Saving metadata...")
        
        # Save splits
        splits_file = self.processed_dir / 'splits.json'
        with open(splits_file, 'w') as f:
            json.dump(splits, f, indent=2)
        print(f"   ✅ {splits_file.name}")
        
        # Save class mapping
        classes_file = self.processed_dir / 'classes.json'
        with open(classes_file, 'w') as f:
            json.dump({
                'names': self.CLASS_NAMES,
                'num_classes': len(self.CLASS_NAMES),
                'id_to_name': self.CLASS_MAPPING
            }, f, indent=2)
        print(f"   ✅ {classes_file.name}")
        
        # Save annotations
        if annotations_df is not None:
            ann_file = self.processed_dir / 'annotations.csv'
            annotations_df.to_csv(ann_file, index=False)
            print(f"   ✅ {ann_file.name}")
        
        # Save dataset info
        info_file = self.processed_dir / 'dataset_info.json'
        with open(info_file, 'w') as f:
            json.dump({
                'name': 'Military and Civilian Vehicles',
                'version': '1.0',
                'source': 'https://data.mendeley.com/datasets/njdjkbxdpn/1',
                'total_images': len(splits['train']) + len(splits['val']) + len(splits['test']),
                'num_classes': 6,
                'classes': self.CLASS_NAMES,
                'splits': {
                    'train': len(splits['train']),
                    'val': len(splits['val']),
                    'test': len(splits['test'])
                }
            }, f, indent=2)
        print(f"   ✅ {info_file.name}")
        print()
    
    def cleanup(self):
        """Optional cleanup of raw files."""
        print("🧹 STEP 7: Cleanup...")
        
        raw_size = sum(f.stat().st_size for f in self.raw_dir.rglob('*') if f.is_file())
        raw_size_mb = raw_size / (1024**2)
        
        print(f"   Raw directory size: {raw_size_mb:.1f} MB")
        print(f"   You can delete raw/ to save space (optional)")
        print()
    
    def verify_setup(self):
        """Verify everything is set up correctly."""
        print("✅ VERIFICATION:")
        
        checks = [
            (self.processed_dir / 'images', 'images directory'),
            (self.processed_dir / 'splits.json', 'splits file'),
            (self.processed_dir / 'classes.json', 'classes file'),
            (self.processed_dir / 'dataset_info.json', 'dataset info'),
        ]
        
        all_good = True
        for path, name in checks:
            if path.exists():
                print(f"   ✅ {name}")
            else:
                print(f"   ❌ {name} missing!")
                all_good = False
        
        print()
        return all_good
    
    def run(self):
        """Execute complete setup pipeline."""
        try:
            # Step 0: Check prerequisites
            if not self.check_prerequisites():
                return False
            
            # Step 1: Extract
            self.extract_dataset()
            
            # Step 2: Find structure
            structure = self.find_dataset_structure()
            if not structure:
                return False
            
            # Step 3: Process annotations
            annotations_df = self.process_annotations(structure['csv_files'])
            
            # Step 4: Organize images
            valid_images = self.organize_images(structure['image_files'], annotations_df)
            
            # Step 5: Create splits
            splits = self.create_splits(valid_images, annotations_df)
            
            # Step 6: Save metadata
            self.save_metadata(splits, annotations_df)
            
            # Step 7: Cleanup info
            self.cleanup()
            
            # Step 8: Verify
            success = self.verify_setup()
            
            if success:
                print("="*70)
                print("🎉 SETUP COMPLETE!")
                print("="*70)
                print(f"📁 Dataset ready at: {self.processed_dir}")
                print()
                print("📚 NEXT STEPS:")
                print("1. Check processed/dataset_info.json for dataset statistics")
                print("2. Use processed/splits.json for training")
                print("3. Load with PyTorch DataLoader:")
                print()
                print("   from torch.utils.data import DataLoader")
                print("   from src.data.military_loader import MilitaryVehiclesProcessor")
                print()
                print("   processor = MilitaryVehiclesProcessor()")
                print("   loaders = processor.get_dataloaders(batch_size=32)")
                print("="*70)
                return True
            else:
                print("❌ Setup incomplete - check errors above")
                return False
                
        except Exception as e:
            print(f"\n❌ ERROR: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point."""
    setup = MilitaryVehiclesSetup()
    success = setup.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
