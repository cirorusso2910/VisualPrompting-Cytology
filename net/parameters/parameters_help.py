from net.parameters.parameters_default import parameters_default


def _help(name: str, text: str) -> str:
    """ Help of a parameter with its default value """
    return "{} (default: {})".format(text, parameters_default[name])


parameters_help = {name: _help(name, text) for name, text in {

    # -------------- #
    # INITIALIZATION #
    # -------------- #
    'where': "folders of datasets and experiments: entry of net/initialization/config/default/default.yaml",

    # ------- #
    # DATASET #
    # ------- #
    'dataset': "dataset name",
    'split': "dataset split (HMCHH-TCT: 1-fold, ..., 5-fold; CRIC: 1-fold-abnormal, 2-fold-abnormal)",
    'do_dataset_augmentation': "pass augment=True to the Ultralytics training and add '-augmented' to the dataset name of the experiment-ID "
                               "(the online augmentations of Ultralytics are always used in training)",

    # ------ #
    # DEVICE #
    # ------ #
    'GPU': "GPU name in the experiment-ID, e.g. to read on another machine the experiments trained on A100, None = detected",
    'device': "device number",
    'num_threads': "number of threads",

    # --------------- #
    # REPRODUCIBILITY #
    # --------------- #
    'seed': "seed for reproducibility (also first seed of the random selections of the visual examples)",

    # ----- #
    # MODEL #
    # ----- #
    'yolo_version': "YOLO model version",
    'yoloe_version': "YOLOE model version",
    'text_prompt': "text prompt of the zero-shot text test",
    'num_visual_examples': "number of train images used as visual examples (training with visual prompts, zero-shot visual test), None = all",

    # ---------------- #
    # HYPER-PARAMETERS #
    # ---------------- #
    'epochs': "maximum number of epochs",
    'lr_patience': "number of epochs without improvement after which the training stops (Ultralytics patience)",
    'batch_size_train': "batch size for train",
    'optimizer': "optimizer",
    'learning_rate': "learning rate",

    # ---- #
    # TEST #
    # ---- #
    'num_images': "number of test images saved with annotations and predictions",
    'batch_size_test': "batch size for the test, None = Ultralytics default",
    'test_dataset': "cross-dataset test: dataset used for the test of the model trained on --dataset, None = same dataset",
    'test_split': "cross-dataset test: split of the test dataset, required with --test_dataset",
    'test_num_visual_examples': "test of a model trained with visual prompts: number of train images of the test dataset used as visual examples "
                                "(separate test folder), None = num_visual_examples",
    'test_num_seed': "test with visual prompts: number of random selections of the visual examples (seeds seed, seed+1, ..., seed+K-1), "
                     "metrics = mean over the seeds (separate test folder if > 1)",
}.items()}

# execution mode (help of each mode: see parameters_modes.py)
parameters_help['mode'] = "EXECUTION MODE"
