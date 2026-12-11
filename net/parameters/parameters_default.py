# ------------------ #
# PARAMETERS DEFAULT #
# ------------------ #
# default values = settings of the experiments (bash folder)

parameters_default = {

    # -------------- #
    # INITIALIZATION #
    # -------------- #
    'where': 'home',

    # ------- #
    # DATASET #
    # ------- #
    'dataset': 'HMCHH-TCT',
    'split': '1-fold',
    'do_dataset_augmentation': False,

    # ------ #
    # DEVICE #
    # ------ #
    'GPU': None,
    'device': 0,
    'num_threads': 32,

    # --------------- #
    # REPRODUCIBILITY #
    # --------------- #
    'seed': 0,

    # ----- #
    # MODEL #
    # ----- #
    'yolo_version': None,
    'yoloe_version': None,
    'text_prompt': 'abnormal cervical cell',
    'num_visual_examples': None,  # None = all the train images

    # ---------------- #
    # HYPER-PARAMETERS #
    # ---------------- #
    'epochs': 50,
    'lr_patience': 20,
    'batch_size_train': 8,
    'optimizer': 'AdamW',
    'learning_rate': 1e-4,

    # ---- #
    # TEST #
    # ---- #
    'num_images': 1,
    'batch_size_test': None,  # None = Ultralytics default
    'test_dataset': None,  # None = test on the dataset of the experiment
    'test_split': None,
    'test_num_visual_examples': None,  # None = num_visual_examples
    'test_num_seed': 1,  # 1 = single selection of the visual examples (seed)
}
