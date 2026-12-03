#!/bin/bash

# Cross-Architecture Knowledge Distillation
# ResNet-18 (Trained Teacher) → EfficientNet-B0 (Student)

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

echo "=========================================="
echo "Cross-Architecture Knowledge Distillation"
echo "ResNet-18 → EfficientNet-B0"
echo "=========================================="

# Find ResNet-18 checkpoint
TEACHER_CHECKPOINT=$(find results/checkpoints/student -name "best_acc_*.pth" 2>/dev/null | head -1)
if [ -z "$TEACHER_CHECKPOINT" ] && [ -f "results/checkpoints/student/best_acc_89.66.pth" ]; then
    TEACHER_CHECKPOINT="results/checkpoints/student/best_acc_89.66.pth"
fi

if [ -z "$TEACHER_CHECKPOINT" ]; then
    echo "❌ Error: ResNet-18 checkpoint not found!"
    exit 1
fi

echo ""
echo "Teacher checkpoint found: $TEACHER_CHECKPOINT"
echo ""

TEACHER_ACC=$(basename "$TEACHER_CHECKPOINT" | grep -oP '\d+\.\d+')
echo "Teacher (ResNet-18) accuracy: ${TEACHER_ACC}%"
echo ""

OUTPUT_DIR="cross_arch_distillation/resnet18_to_efficientnet_b0"
mkdir -p "$OUTPUT_DIR"

echo "Training Student (EfficientNet-B0)..."
echo ""

# Run with reduced batch size for 6GB GPU
python train_cross_arch_kd.py \
    --teacher-checkpoint "$TEACHER_CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    --dataset military_vehicles \
    --epochs 300 \
    --batch-size 32 \
    --lr 1e-3 \
    --weight-decay 0.05 \
    --temperature 4.0 \
    --alpha 0.7 \
    --pretrained \
    --mixed-precision \
    --num-workers 4 \
    --seed 42

echo ""
echo "=========================================="
echo "Cross-Architecture KD Completed!"
echo "=========================================="
echo ""
echo "Results: $OUTPUT_DIR"
echo ""
