#!/bin/bash
# Training of YOLO26 and of the four YOLOE-26 configurations on the 5 folds of HMCHH-TCT-CellDet
source bash/config.sh

for FOLD in $FOLDS; do
  # YOLO26 (closed-set)
  python3 -u YOLO-cytology.py train $DATASET --split=$FOLD $TRAINING $YOLO

  # YOLOE-26: SAVPE-only, Head-VP, Neck-Head-VP, Full-VP
  for CONFIGURATION in $CONFIGURATIONS; do
    python3 -u YOLOE-cytology.py train_$CONFIGURATION $DATASET --split=$FOLD $TRAINING $YOLOE
  done
done
