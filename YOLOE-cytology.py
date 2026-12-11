import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import shutil
import tempfile
import time

import numpy as np
import torch
from ultralytics import YOLOE
from ultralytics.nn.text_model import MobileCLIPTS
from ultralytics.utils.downloads import attempt_download_asset

from net.architecture.utility.get_yoloe_model import get_yoloe_model
from net.architecture.utility.visual_freeze import visual_freeze
from net.architecture.utility.yoloe_vp_trainer_drop_last import YOLOEVPTrainerDropLast
from net.data.utility.get_image_shape import get_image_shape
from net.data.utility.visual_examples import select_visual_examples, write_refer_yaml
from net.device.get_GPU_name import get_GPU_name
from net.inference.test.test_ultralytics.test_ultralytics import test_ultralytics
from net.inference.test.test_ultralytics.test_ultralytics_visual_seeds import test_ultralytics_visual_seeds
from net.inference.test.test_ultralytics.yoloe_text_prompt_validator import YOLOETextPromptValidator
from net.initialization.initialization import initialization
from net.metrics.metrics_test_ultralytics import metrics_test_ultralytics_csv
from net.metrics.show.show_metrics_test_ultralytics import show_metrics_test_ultralytics
from net.output.output_ultralytics import output_ultralytics
from net.parameters.cross_dataset import data_parameters, is_cross_dataset, test_num_seed, test_num_visual_examples
from net.parameters.parameters import parameters_parsing
from net.reproducibility.reproducibility import reproducibility
from net.utility.execution_mode import execution_mode

# execution modes of the script
VISUAL_TRAIN_MODES = ['train_visual', 'train_visual_head', 'train_visual_neck_head', 'train_visual_full']
VISUAL_TEST_MODES = ['test_visual_ultralytics', 'test_visual_head_ultralytics', 'test_visual_neck_head_ultralytics', 'test_visual_full_ultralytics']
ZEROSHOT_MODES = ['zeroshot_text_ultralytics', 'zeroshot_visual_ultralytics']

# text encoder of YOLOE-26 (MobileCLIP2): downloaded by Ultralytics in the current folder if missing (also used in training)
TEXT_ENCODER = 'mobileclip2_b.ts'


def main():
    """ | ======================== |
        |     YOLOE-ultralytics    |
        |       for cytology       |
        | ======================== |

        YOLOE-26 (text and visual prompts) with Ultralytics Framework for abnormal cell detection

    """

    print("| ======================== |\n"
          "|     YOLOE-ultralytics    |\n"
          "|       for cytology       |\n"
          "| ======================== |\n")

    # ================== #
    # PARAMETERS-PARSING #
    # ================== #
    # command line parameter parsing
    parameters = parameters_parsing(modes=VISUAL_TRAIN_MODES + VISUAL_TEST_MODES + ZEROSHOT_MODES)

    # execution mode start
    execution_mode(mode=parameters.mode,
                   option='start')

    # ============== #
    # INITIALIZATION #
    # ============== #
    # path initialization
    path = initialization(parameters=parameters)
    print("\nExperiment: {}".format(path['experiment_name']))

    # ====== #
    # DEVICE #
    # ====== #
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(parameters.num_threads)
    print("GPU device name: {}".format(get_GPU_name()))

    # =============== #
    # REPRODUCIBILITY #
    # =============== #
    reproducibility(seed=parameters.seed)

    # ======= #
    # DATASET #
    # ======= #
    # dataset used by the mode: dataset of the experiment, target dataset in a cross-dataset test (--test_dataset)
    dataset_parameters = data_parameters(parameters=parameters)
    if is_cross_dataset(parameters=parameters):
        print("Cross-dataset test: model trained on {} ({}), tested on {} ({})".format(parameters.dataset, parameters.split,
                                                                                       dataset_parameters.dataset, dataset_parameters.split))

    # ================== #
    # MODE: TRAIN VISUAL #
    # ================== #
    # training with visual prompts (YOLOEVPTrainer): the modes differ only in the frozen layers
    if parameters.mode in VISUAL_TRAIN_MODES:

        model = load_pretrained_yoloe(parameters=parameters, path=path)

        # frozen layers
        freeze = visual_freeze(model=model, mode=parameters.mode)
        print("Visual training: {} ({} frozen layers)".format(parameters.mode, 0 if freeze is None else len(freeze)))

        # train images: random subset (reproducible with seed), all train images if num_visual_examples is None
        train_images = select_visual_examples(train_images_dir=path['dataset_yaml_path']['train'],
                                              num_visual_examples=parameters.num_visual_examples,
                                              seed=parameters.seed)
        print("Visual train examples: {} train images".format(len(train_images)))

        # train dataset yaml (train split = selected images), written outside the experiment folder (Ultralytics creates it)
        train_refer_folder = tempfile.mkdtemp()
        train_data = write_refer_yaml(dataset_yaml_path=path['dataset_yaml'],
                                      image_paths=train_images,
                                      folder=train_refer_folder)

        # image shape (H x W)
        image_resize = np.max(get_image_shape(dataset_name=parameters.dataset))

        # ===== #
        # TRAIN #
        # ===== #
        # YOLOEVPTrainer (WorldTrainerFromScratch) requires a dict with yolo_data lists (not a yaml path)
        model.train(data=dict(train=dict(yolo_data=[train_data]),
                              val=dict(yolo_data=[path['dataset_yaml']])),
                    trainer=YOLOEVPTrainerDropLast,
                    freeze=freeze,
                    epochs=parameters.epochs,
                    patience=parameters.lr_patience,
                    batch=parameters.batch_size_train,
                    lr0=parameters.learning_rate,
                    lrf=parameters.learning_rate,
                    imgsz=int(image_resize),
                    optimizer=parameters.optimizer,
                    augment=parameters.do_dataset_augmentation,
                    device=parameters.device,
                    project=path['experiments'],
                    name=path["experiment_name"])

        # keep the list of train images used in the experiment folder
        shutil.copy(os.path.join(train_refer_folder, "refer-train.txt"),
                    os.path.join(os.path.dirname(path['ultralytics']['folders']['weights']), "train-visual-examples.txt"))
        shutil.rmtree(train_refer_folder, ignore_errors=True)

    # ======================= #
    # MODE: TEST / ZERO-SHOT  #
    # ======================= #
    else:

        # ========== #
        # LOAD MODEL #
        # ========== #
        # TEST VISUAL: best model trained with visual prompts
        if parameters.mode in VISUAL_TEST_MODES:
            model = YOLOE(path['ultralytics']['model']['best'])
            print("Best-Model Loading: COMPLETE")

        # ZERO-SHOT: pretrained model
        else:
            model = load_pretrained_yoloe(parameters=parameters, path=path)

        # ==== #
        # TEST #
        # ==== #
        # text prompt
        if parameters.mode == 'zeroshot_text_ultralytics':

            # text encoder (MobileCLIP2)
            model.model.clip_model = MobileCLIPTS(device=next(model.model.parameters()).device,
                                                  weight=attempt_download_asset(TEXT_ENCODER))  # same device as YOLOE model

            # text prompt: class name embedding (single class)
            text_prompt = [parameters.text_prompt]
            model.set_classes(text_prompt, model.model.get_text_pe(text_prompt, cache_clip_model=True))

            time_test_start = time.time()
            # validator keeps the text prompt set above (the standard one overwrites it with the dataset class names)
            metrics_ultralytics = test_ultralytics(dataset_name=dataset_parameters.dataset,
                                                   model=model,
                                                   path=path,
                                                   device=device,
                                                   batch=parameters.batch_size_test,
                                                   validator=YOLOETextPromptValidator)
            time_test = time.time() - time_test_start

        # visual prompts
        else:

            # visual examples: random train images (reproducible with seed), all train images if None
            # --test_num_seed > 1: test repeated for each seed (random selection of the visual examples), metrics = mean over the seeds
            metrics_ultralytics, time_test = test_ultralytics_visual_seeds(dataset_name=dataset_parameters.dataset,
                                                                           model=model,
                                                                           path=path,
                                                                           device=device,
                                                                           batch=parameters.batch_size_test,
                                                                           num_visual_examples=test_num_visual_examples(parameters=parameters),
                                                                           seed=parameters.seed,
                                                                           num_seed=test_num_seed(parameters=parameters))

        # ======= #
        # METRICS #
        # ======= #
        # metrics-test-ultralytics.csv
        metrics_test_ultralytics_csv(metrics_path=path['ultralytics']['metrics']['test'],
                                     metrics=metrics_ultralytics,
                                     time_test=time_test)

        # show metrics test ultralytics
        show_metrics_test_ultralytics(metrics=metrics_ultralytics,
                                      time_test=time_test)

        # ====== #
        # OUTPUT #
        # ====== #
        output_ultralytics(num_images=parameters.num_images,
                           test_images_dir=path['dataset_yaml_path']['test'],
                           predictions_path=path['ultralytics']['predictions']['test'],
                           output_path=path['ultralytics']['output']['test'],
                           suffix="-output-{}".format(parameters.mode.replace('_', '-')))  # e.g. -output-test-visual-full-ultralytics

    # execution mode complete
    execution_mode(mode=parameters.mode,
                   option='complete')


def load_pretrained_yoloe(parameters,
                          path: dict) -> YOLOE:
    """
    YOLOE detection model with the official pretrained weights

    The weights are segmentation checkpoints: the model is built from the detection architecture (task=detect)
    and only the compatible layers are loaded.

    :param parameters: parameters-parsing
    :param path: path dictionary
    :return: YOLOE model
    """

    yoloe_model_path, yoloe_weights_path = get_yoloe_model(yoloe_version=parameters.yoloe_version,
                                                           architecture_path=path['architecture'],
                                                           weights_path=path['weights'])
    model = YOLOE(model=yoloe_model_path)
    model.load(yoloe_weights_path)

    return model


if __name__ == "__main__":
    main()
