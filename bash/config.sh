# Settings shared by the bash scripts (run them from the root of the repository)

# GPU used for the experiments (nvidia-smi order)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# folders: entry of net/initialization/config/default/default.yaml
WHERE=${WHERE:-home}

# settings of the experiments
DATASET="--where=$WHERE --dataset=HMCHH-TCT"
TRAINING="--do_dataset_augmentation --epochs=50 --lr_patience=20 --batch_size_train=8 --learning_rate=1e-4 --optimizer=AdamW"
YOLO="--yolo_version=v26l"
YOLOE="--yoloe_version=yoloe-26l"

FOLDS="1-fold 2-fold 3-fold 4-fold 5-fold"
CRIC_FOLDS="1-fold-abnormal 2-fold-abnormal"

# YOLOE-26 configurations: SAVPE-only, Head-VP, Neck-Head-VP, Full-VP
CONFIGURATIONS="visual visual_head visual_neck_head visual_full"

set -e
