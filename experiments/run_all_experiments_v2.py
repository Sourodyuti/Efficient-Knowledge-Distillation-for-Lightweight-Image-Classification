#!/usr/bin/env python3
"""
Master script to run ALL experiments including Student-to-Student KD
"""

import subprocess
import argparse
import time
import os
from pathlib import Path


def cooldown(minutes=5):
    """Cool down GPU between experiments"""
    print("\n" + "="*80)
    print(f"🌡️  GPU Cool-down: Waiting {minutes} minutes for thermal management...")
    print("="*80)
    
    total_seconds = minutes * 60
    for remaining in range(total_seconds, 0, -1):
        mins, secs = divmod(remaining, 60)
        print(f"\r   Time remaining: {mins:02d}:{secs:02d}", end='', flush=True)
        time.sleep(1)
    
    print("\n✓ Cool-down complete!\n")


def clear_gpu_memory():
    """Clear GPU memory safely"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"Note: Could not clear GPU memory: {e}")


def run_experiment(script_name, description, gpu_id=0, batch_size=16, epochs=300):
    """Run a single experiment"""
    print("\n" + "="*80)
    print(f"Starting: {description}")
    print("="*80 + "\n")
    
    start_time = time.time()
    
    cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} python experiments/scripts/{script_name} --batch-size {batch_size} --epochs {epochs}"
    
    try:
        result = subprocess.run(cmd, shell=True, check=True)
        elapsed = time.time() - start_time
        print(f"\n✅ Completed: {description} (Time: {elapsed/60:.1f} minutes)")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Failed: {description}")
        print(f"Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Run all KD experiments')
    parser.add_argument('--experiments', type=str, default='all',
                        choices=['all', 'mobile', 'advanced', 's2s', 'complete',
                                'mobilenetv2', 'mobilenetv3', 'attention', 'multiteacher', 'student2student'],
                        help='Which experiments to run')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use')
    parser.add_argument('--cooldown', type=int, default=5, help='Cool-down time in minutes between experiments')
    parser.add_argument('--epochs', type=int, default=300, help='Number of epochs for each experiment')
    
    args = parser.parse_args()
    
    experiments = {
        'student2student': ('train_student_to_student.py', 'Student-to-Student: EfficientNet-B0 → MobileNetV2', 16),
        'mobilenetv2': ('train_mobilenetv2.py', 'MobileNetV2 Cross-Arch KD', 16),
        'mobilenetv3': ('train_mobilenetv3_small.py', 'MobileNetV3-Small Cross-Arch KD', 16),
        'attention': ('train_attention_kd.py', 'Attention-Based KD', 16),
        'multiteacher': ('train_multi_teacher_kd.py', 'Multi-Teacher KD', 8),
    }
    
    # Select which to run
    if args.experiments == 'all':
        # Original 4 experiments
        to_run = {k: v for k, v in experiments.items() if k != 'student2student'}
    elif args.experiments == 'complete':
        # All 5 experiments
        to_run = experiments
    elif args.experiments == 'mobile':
        to_run = {k: v for k, v in experiments.items() if 'mobilenet' in k}
    elif args.experiments == 'advanced':
        to_run = {k: v for k, v in experiments.items() if k in ['attention', 'multiteacher']}
    elif args.experiments == 's2s':
        to_run = {'student2student': experiments['student2student']}
    else:
        to_run = {args.experiments: experiments[args.experiments]}
    
    print("\n" + "="*80)
    print(f"RUNNING {len(to_run)} EXPERIMENTS")
    print(f"Cool-down between experiments: {args.cooldown} minutes")
    print(f"Epochs per experiment: {args.epochs}")
    print("="*80)
    for name, (_, desc, batch_size) in to_run.items():
        print(f"  - {desc} (batch size: {batch_size})")
    print("="*80 + "\n")
    
    # Clear GPU before starting (safely)
    print("Clearing GPU memory (if needed)...")
    clear_gpu_memory()
    
    start_time = time.time()
    results = {}
    
    for i, (name, (script, desc, batch_size)) in enumerate(to_run.items()):
        success = run_experiment(script, desc, args.gpu, batch_size, args.epochs)
        results[name] = success
        
        # Cool down between experiments (but not after the last one)
        if success and i < len(to_run) - 1:
            cooldown(args.cooldown)
    
    total_time = time.time() - start_time
    
    # Summary
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    for name, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{status}: {experiments[name][1]}")
    
    successful = sum(results.values())
    print(f"\nCompleted: {successful}/{len(results)} experiments")
    print(f"Total time: {total_time/3600:.2f} hours")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
