#!/bin/bash
# Error analysis on HMCHH-TCT-CellDet (it reads the predictions saved by 2-test.sh and 3-zero-shot.sh)
source bash/config.sh

python3 -u script-error-analysis/Error-Analysis-Ultralytics.py script_test_complete_zeroshot_visual $DATASET $YOLOE
for CONFIGURATION in $CONFIGURATIONS; do
  python3 -u script-error-analysis/Error-Analysis-Ultralytics.py script_test_complete_$CONFIGURATION $DATASET $TRAINING $YOLOE
done
python3 -u script-error-analysis/Error-Analysis-Ultralytics.py script_test_complete $DATASET $TRAINING $YOLO

# recall on overlapping and isolated cells
python3 -u script-error-analysis/Overlapping-Cells.py --where=$WHERE --do_dataset_augmentation

# figures
python3 -u script-figures/Draw-Qualitative-Results.py --where=$WHERE --do_dataset_augmentation
