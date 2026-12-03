#!/bin/bash

echo "================================================================================"
echo "ViT KNOWLEDGE DISTILLATION - COMPLETE PIPELINE"
echo "================================================================================"
echo "Pipeline: Teacher (ViT-Base) → Assistant (ViT-Small) → Student (ViT-Tiny)"
echo "Dataset: Military Vehicles (6 classes)"
echo "================================================================================"
echo ""

# Configuration
EPOCHS=200
BATCH_SIZE=16
GPU=0

# Start time
START_TIME=$(date +%s)

# Function for GPU cooldown
cooldown() {
    local minutes=$1
    echo ""
    echo "================================================================"
    echo "🌡️  GPU Cool-down: Waiting $minutes minutes..."
    echo "================================================================"
    
    local total_seconds=$((minutes * 60))
    for ((remaining=total_seconds; remaining>0; remaining--)); do
        mins=$((remaining / 60))
        secs=$((remaining % 60))
        printf "\r   Time remaining: %02d:%02d" $mins $secs
        sleep 1
    done
    
    echo ""
    echo "✓ Cool-down complete!"
    echo ""
}

# GPU Status
echo "Checking GPU status..."
nvidia-smi 2>/dev/null || true
echo ""

# ============================================================================
# STAGE 1: Teacher (ViT-Base) - Already trained, just verify checkpoint
# ============================================================================
echo "================================================================================"
echo "STAGE 1: Verifying Teacher (ViT-Base) Checkpoint"
echo "================================================================================"

TEACHER_CHECKPOINT=$(find vit_distillation/imagenet_pretrained/military_vehicles/teacher/checkpoints -name "best_acc_*.pth" 2>/dev/null | head -1)

if [ -z "$TEACHER_CHECKPOINT" ]; then
    echo "❌ No teacher checkpoint found!"
    echo "Creating teacher checkpoint..."
    CUDA_VISIBLE_DEVICES=$GPU python vit_distillation/save_teacher_checkpoint.py
    
    if [ $? -ne 0 ]; then
        echo "❌ Failed to create teacher checkpoint!"
        exit 1
    fi
    
    TEACHER_CHECKPOINT=$(find vit_distillation/imagenet_pretrained/military_vehicles/teacher/checkpoints -name "best_acc_*.pth" | head -1)
fi

TEACHER_ACC=$(basename "$TEACHER_CHECKPOINT" | grep -oP '\d+\.\d+')
echo "✅ Teacher checkpoint found: $TEACHER_ACC% accuracy"
echo ""

# Cool down before assistant
cooldown 0

# ============================================================================
# STAGE 2: Assistant (ViT-Small) - Train with Teacher KD
# ============================================================================
echo "================================================================================"
echo "STAGE 2: Training Assistant (ViT-Small)"
echo "================================================================================"
echo "Teacher: ViT-Base ($TEACHER_ACC%)"
echo "Student: ViT-Small (~22M parameters)"
echo "Compression: ~3.9x"
echo "Epochs: $EPOCHS"
echo "================================================================================"
echo ""

CUDA_VISIBLE_DEVICES=$GPU python3 vit_distillation/train_vit_kd.py \
    --stage assistant \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --lr 1e-4 \
    --weight-decay 0.3 \
    --temperature 4.0 \
    --alpha 0.7

if [ $? -ne 0 ]; then
    echo "❌ Assistant training failed!"
    exit 1
fi

ASSISTANT_CHECKPOINT=$(find vit_distillation/imagenet_pretrained/military_vehicles/assistant/checkpoints -name "best_acc_*.pth" 2>/dev/null | head -1)
ASSISTANT_ACC=$(basename "$ASSISTANT_CHECKPOINT" | grep -oP '\d+\.\d+')
echo ""
echo "✅ Assistant training complete: $ASSISTANT_ACC% accuracy"
echo ""

# Cool down before student
cooldown 1

# ============================================================================
# STAGE 3: Student (ViT-Tiny) - Train with Assistant KD
# ============================================================================
echo "================================================================================"
echo "STAGE 3: Training Student (ViT-Tiny)"
echo "================================================================================"
echo "Teacher: ViT-Small ($ASSISTANT_ACC%)"
echo "Student: ViT-Tiny (~5.7M parameters)"
echo "Compression: ~15x vs original teacher"
echo "Epochs: $EPOCHS"
echo "================================================================================"
echo ""

CUDA_VISIBLE_DEVICES=$GPU python vit_distillation/train_vit_kd.py \
    --stage student \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --lr 1e-4 \
    --weight-decay 0.3 \
    --temperature 4.0 \
    --alpha 0.7

if [ $? -ne 0 ]; then
    echo "❌ Student training failed!"
    exit 1
fi

STUDENT_CHECKPOINT=$(find vit_distillation/imagenet_pretrained/military_vehicles/student/checkpoints -name "best_acc_*.pth" 2>/dev/null | head -1)
STUDENT_ACC=$(basename "$STUDENT_CHECKPOINT" | grep -oP '\d+\.\d+')
echo ""
echo "✅ Student training complete: $STUDENT_ACC% accuracy"
echo ""

# ============================================================================
# FINAL SUMMARY
# ============================================================================
END_TIME=$(date +%s)
TOTAL_TIME=$((END_TIME - START_TIME))
HOURS=$((TOTAL_TIME / 3600))
MINUTES=$(((TOTAL_TIME % 3600) / 60))

echo ""
echo "================================================================================"
echo "🎉 ViT KNOWLEDGE DISTILLATION PIPELINE COMPLETE!"
echo "================================================================================"
echo ""
echo "📊 Results Summary:"
echo "  Teacher (ViT-Base):     $TEACHER_ACC% (85.8M params)"
echo "  Assistant (ViT-Small):  $ASSISTANT_ACC% (22M params)"
echo "  Student (ViT-Tiny):     $STUDENT_ACC% (5.7M params)"
echo ""
echo "🔥 Compression Achievements:"
echo "  Teacher → Assistant:  3.9x compression"
echo "  Teacher → Student:    15.0x compression"
echo "  Assistant → Student:  3.9x compression"
echo ""
echo "⏱️  Total Training Time: ${HOURS}h ${MINUTES}m"
echo ""
echo "📁 Outputs:"
echo "  Checkpoints: vit_distillation/imagenet_pretrained/military_vehicles/*/checkpoints/"
echo "  Logs:        vit_distillation/imagenet_pretrained/military_vehicles/*/logs/"
echo ""
echo "================================================================================"
echo ""

echo ""
echo "================================================================================"
echo "All done! 🚀"
echo "================================================================================"
