#!/bin/bash
# Test with N reference images as visual prompts: for each N, mean over 5 random selections (seeds 0-4) and 5 folds
source bash/config.sh

for N in 1 2 5 10 20 50 100 200 500 1000 2000; do

  # trained configurations
  for CONFIGURATION in $CONFIGURATIONS; do
    for FOLD in $FOLDS; do
      python3 -u YOLOE-cytology.py test_${CONFIGURATION}_ultralytics $DATASET --split=$FOLD $TRAINING $YOLOE --test_num_visual_examples=$N --test_num_seed=5
    done
    python3 -u script-test-complete/Test-Mean-Complete.py script_test_complete_$CONFIGURATION $DATASET $TRAINING $YOLOE --test_num_visual_examples=$N --test_num_seed=5
  done

  # zero-shot
  for FOLD in $FOLDS; do
    python3 -u YOLOE-cytology.py zeroshot_visual_ultralytics $DATASET --split=$FOLD $YOLOE --num_visual_examples=$N --test_num_seed=5
  done
  python3 -u script-test-complete/Test-Mean-Complete.py script_test_complete_zeroshot_visual $DATASET $YOLOE --num_visual_examples=$N --test_num_seed=5
done

# plot
python3 -u script-figures/Plot-Number-Reference-Images.py --where=$WHERE --do_dataset_augmentation
