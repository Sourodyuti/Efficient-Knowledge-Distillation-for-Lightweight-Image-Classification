# Progressive Knowledge Distillation for Military Vehicle Classification on Edge Devices

Code for the paper published at the IEEE Space, Aerospace and Defence Conference (SPACE 2026), Bengaluru, India.

**DOI:** [10.1109/SPACE70111.2026.11741608](https://doi.org/10.1109/SPACE70111.2026.11741608)

```bibtex
@inproceedings{dutta2026progressive,
  author    = {Dutta, K. and Gorain, A. N. and Mondal, S. and Biswas Sanyal, S. and Biswas, A. K. and Das, N.},
  title     = {Progressive Knowledge Distillation Framework for Military Vehicle Classification on Edge Devices},
  booktitle = {Proc. IEEE Space, Aerospace and Defence Conference (SPACE)},
  address   = {Bengaluru, India},
  year      = {2026},
  doi       = {10.1109/SPACE70111.2026.11741608}
}
```

## What is here

| Paper experiment | Code |
|---|---|
| Progressive CNN distillation, ResNet-50 → ResNet-34 → ResNet-18 | `train_universal.py` |
| Progressive ViT distillation, ViT-Base → ViT-Small → ViT-Tiny | `vit_distillation/train_vit_kd.py`, `vit_distillation/train_all_vit.sh` |
| Cross-architecture distillation, ResNet-18 → EfficientNet-B0 | `train_cross_arch_kd.py`, `run_cross_arch_resnet_to_efficientnet.sh` |
| ResNet-18 → MobileNetV2 / MobileNetV3-Small | `experiments/scripts/train_mobilenetv2.py`, `train_mobilenetv3_small.py` |
| Attention transfer, multi-teacher and student-to-student KD | `experiments/scripts/train_attention_kd.py`, `train_multi_teacher_kd.py`, `train_student_to_student.py` |
| Run the experiments above in sequence | `experiments/run_all_experiments_v2.py` |
| Test-set evaluation of a checkpoint | `evaluate.py` |
| Shared models, KD loss, metrics, data loader | `src/` |

## Setup

```bash
pip install -r requirements.txt
```

Dataset: Military and Civilian Vehicles Classification, [Mendeley Data](https://data.mendeley.com/datasets/njdjkbxdpn/1) (6 classes). Download `Military and Civilian Vehicles Classification.zip` into `datasets/military_vehicles/`, then:

```bash
python datasets/military_vehicles/setup_dataset.py
```

This writes the train/val/test split to `datasets/military_vehicles/processed/`.

## Training

Defaults follow the paper: temperature 4.0, alpha 0.7; CNNs use AdamW, lr 1e-3, batch 32, 300 epochs; ViTs use AdamW, lr 1e-4, batch 16, 200 epochs.

```bash
# CNN: teacher, then assistant, then student
python train_universal.py --architecture resnet --model resnet50 --stage teacher
python train_universal.py --architecture resnet --model resnet34 --stage assistant \
    --model-teacher resnet50 --teacher-checkpoint <teacher .pth>
python train_universal.py --architecture resnet --model resnet18 --stage student \
    --model-teacher resnet50 --model-assistant resnet34 \
    --teacher-checkpoint <teacher .pth> --assistant-checkpoint <assistant .pth>

# ViT: Base → Small → Tiny
bash vit_distillation/train_all_vit.sh

# Cross-architecture and advanced KD (pass --teacher-checkpoint with your trained ResNet-18 student)
bash run_cross_arch_resnet_to_efficientnet.sh
python experiments/run_all_experiments_v2.py --experiments all
```

Each run writes its checkpoints and logs under its own output folder. Pass the paths of your own trained checkpoints wherever a script asks for `--teacher-checkpoint`.

The edge-deployment timings in the paper (Raspberry Pi 4, Jetson Nano, Android TFLite) were measured on the devices; that tooling is not part of this repository.
