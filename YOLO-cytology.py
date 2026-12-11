import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import time

import numpy as np
import torch
from ultralytics import YOLO

from net.architecture.utility.get_yolo_model import get_yolo_model
from net.data.utility.get_image_shape import get_image_shape
from net.device.get_GPU_name import get_GPU_name
from net.inference.test.test_ultralytics.test_ultralytics import test_ultralytics
from net.initialization.initialization import initialization
from net.metrics.metrics_test_ultralytics import metrics_test_ultralytics_csv
from net.metrics.show.show_metrics_test_ultralytics import show_metrics_test_ultralytics
from net.output.output_ultralytics import output_ultralytics
from net.parameters.cross_dataset import data_parameters, is_cross_dataset
from net.parameters.parameters import parameters_parsing
from net.reproducibility.reproducibility import reproducibility
from net.utility.execution_mode import execution_mode

# execution modes of the script
YOLO_MODES = ['train', 'test_ultralytics']


def main():
    """ | ======================== |
        |     YOLO-ultralytics     |
        |      for cytology        |
        | ======================== |

        YOLO26 (closed-set) with Ultralytics Framework for abnormal cell detection

    """

    print("| ======================== |\n"
          "|      YOLO-ultralytics    |\n"
          "|       for cytology       |\n"
          "| ======================== |\n")

    # ================== #
    # PARAMETERS-PARSING #
    # ================== #
    # command line parameter parsing
    parameters = parameters_parsing(modes=YOLO_MODES)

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

    # =========== #
    # MODE: TRAIN #
    # =========== #
    if parameters.mode == 'train':

        # YOLO model (pretrained)
        model = YOLO(model=get_yolo_model(yolo_version=parameters.yolo_version,
                                          weights_path=path['weights']))

        # image shape (H x W)
        image_resize = np.max(get_image_shape(dataset_name=parameters.dataset))

        # ===== #
        # TRAIN #
        # ===== #
        model.train(data=path['dataset_yaml'],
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

    # ====================== #
    # MODE: TEST ULTRALYTICS #
    # ====================== #
    elif parameters.mode == 'test_ultralytics':

        # =============== #
        # LOAD BEST MODEL #
        # =============== #
        model = YOLO(path['ultralytics']['model']['best'])
        print("Best-Model Loading: COMPLETE")

        # ================= #
        # TEST ULTRALYTICS  #
        # ================= #
        time_test_start = time.time()
        metrics_ultralytics = test_ultralytics(dataset_name=dataset_parameters.dataset,
                                               model=model,
                                               path=path,
                                               device=device,
                                               batch=parameters.batch_size_test)
        time_test = time.time() - time_test_start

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
                           suffix="-output-ultralytics")

    # execution mode complete
    execution_mode(mode=parameters.mode,
                   option='complete')


if __name__ == "__main__":
    main()
