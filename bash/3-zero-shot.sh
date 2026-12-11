#!/bin/bash
# Zero-shot test of YOLOE-26 on HMCHH-TCT-CellDet with text prompts and with visual prompts
source bash/config.sh

# text prompts (no training data: single test, the test set is shared by the folds)
for PROMPT in \
  "abnormal cell" \
  "abnormal cervical cell" \
  "abnormal nucleus" \
  "atypical squamous cell" \
  "cell with high nuclear to cytoplasmic ratio" \
  "cell with irregular nuclear contour" \
  "cervical cancer cell" \
  "dysplastic cell" \
  "malignant cell" \
  "squamous cell with enlarged hyperchromatic nucleus"; do
  python3 -u YOLOE-cytology.py zeroshot_text_ultralytics $DATASET --split=1-fold $YOLOE --text_prompt="$PROMPT"
done

# visual prompts: all the training images of the fold
for FOLD in $FOLDS; do
  python3 -u YOLOE-cytology.py zeroshot_visual_ultralytics $DATASET --split=$FOLD $YOLOE
done
python3 -u script-test-complete/Test-Mean-Complete.py script_test_complete_zeroshot_visual $DATASET $YOLOE
