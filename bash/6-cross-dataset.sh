#!/bin/bash
# Cross-dataset test on CRIC of the models trained on HMCHH-TCT-CellDet (visual prompts: training images of the CRIC fold),
# and zero-shot test on CRIC
source bash/config.sh

for CRIC_FOLD in $CRIC_FOLDS; do
  CRIC="--test_dataset=CRIC --test_split=$CRIC_FOLD"
  for FOLD in $FOLDS; do
    # YOLO26
    python3 -u YOLO-cytology.py test_ultralytics $DATASET --split=$FOLD $TRAINING $YOLO $CRIC
    # YOLOE-26
    for CONFIGURATION in $CONFIGURATIONS; do
      python3 -u YOLOE-cytology.py test_${CONFIGURATION}_ultralytics $DATASET --split=$FOLD $TRAINING $YOLOE $CRIC
    done
  done

  # zero-shot
  python3 -u YOLOE-cytology.py zeroshot_text_ultralytics --where=$WHERE --dataset=CRIC --split=$CRIC_FOLD $YOLOE --text_prompt="abnormal cervical cell"
  python3 -u YOLOE-cytology.py zeroshot_visual_ultralytics --where=$WHERE --dataset=CRIC --split=$CRIC_FOLD $YOLOE
done

# mean over the folds
python3 -u script-test-complete/Test-Mean-Cross-Dataset.py script_test_complete $DATASET $TRAINING $YOLO --test_dataset=CRIC
for CONFIGURATION in $CONFIGURATIONS; do
  python3 -u script-test-complete/Test-Mean-Cross-Dataset.py script_test_complete_$CONFIGURATION $DATASET $TRAINING $YOLOE --test_dataset=CRIC
done
python3 -u script-test-complete/Test-Mean-Complete.py script_test_complete_zeroshot_text --where=$WHERE --dataset=CRIC $YOLOE --text_prompt="abnormal cervical cell"
python3 -u script-test-complete/Test-Mean-Complete.py script_test_complete_zeroshot_visual --where=$WHERE --dataset=CRIC $YOLOE
