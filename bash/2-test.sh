#!/bin/bash
# Test on HMCHH-TCT-CellDet of the trained models (visual prompts: all the training images of the fold) and mean over the folds
source bash/config.sh

# YOLO26
for FOLD in $FOLDS; do
  python3 -u YOLO-cytology.py test_ultralytics $DATASET --split=$FOLD $TRAINING $YOLO
done
python3 -u script-test-complete/Test-Mean-Complete.py script_test_complete $DATASET $TRAINING $YOLO

# YOLOE-26
for CONFIGURATION in $CONFIGURATIONS; do
  for FOLD in $FOLDS; do
    python3 -u YOLOE-cytology.py test_${CONFIGURATION}_ultralytics $DATASET --split=$FOLD $TRAINING $YOLOE
  done
  python3 -u script-test-complete/Test-Mean-Complete.py script_test_complete_$CONFIGURATION $DATASET $TRAINING $YOLOE
done
