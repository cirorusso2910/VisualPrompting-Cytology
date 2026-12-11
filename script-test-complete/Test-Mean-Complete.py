import copy
import os
import sys

from pandas import read_csv

# project root in the import path (the script can be run from any folder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.initialization.initialization import initialization
from net.initialization.initialization_complete import initialization_complete
from net.metrics.metrics_test_mean import metrics_test_mean
from net.metrics.utility.my_round_value import my_round_value
from net.parameters.k_fold_splits import SHARED_TEST_SET, get_k_fold_splits
from net.parameters.parameters import parameters_parsing
from net.parameters.parameters_modes import MODE_FAMILY, MODES, is_test_complete
from net.utility.execution_mode import execution_mode


def main():
    """
        | ------------------------------- |
        | TEST - MEAN EXPERIMENT COMPLETE |
        | ------------------------------- |

        Mean of the test-ultralytics metrics of the K-fold experiments,
        saved in the complete experiment folder ('experiments-complete')

    """

    print("| ------------------------------- |\n"
          "| TEST - MEAN EXPERIMENT COMPLETE |\n"
          "| ------------------------------- |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    # command line parameter parsing
    parameters = parameters_parsing(modes=[mode for mode in MODES if is_test_complete(mode)])

    if parameters.test_dataset is not None:
        raise ValueError("--test_dataset is not supported: use script-test-complete/Test-Mean-Cross-Dataset.py. File: {}".format(__file__))

    # execution mode start
    execution_mode(mode=parameters.mode,
                   option='start')

    # -------------- #
    # INITIALIZATION #
    # -------------- #
    print("\n---------------"
          "\nINITIALIZATION:"
          "\n---------------")

    # path initialization (experiments-complete folder, no split in the ID)
    path_complete = initialization_complete(parameters=parameters)
    print("Experiment complete: {}".format(path_complete['experiment_name']))

    # ---------------------- #
    # METRICS TEST (K-FOLDS) #
    # ---------------------- #
    print("\n-----------------------"
          "\nMETRICS TEST (K-FOLDS):"
          "\n-----------------------")

    metrics_folds = []

    # K-fold splits of the dataset (e.g. HMCHH-TCT: 1-fold ... 5-fold)
    splits = get_k_fold_splits(dataset=parameters.dataset)

    # zero-shot text on a dataset with the test set shared by the folds: single experiment (split=test-set),
    # the experiment complete is the result of that experiment (so that it is compared with the other experiments complete)
    if MODE_FAMILY[parameters.mode] == 'yoloe_zeroshot_text' and parameters.dataset in SHARED_TEST_SET:
        splits = splits[:1]
        print("Zero-shot text on {}: test set shared by the folds, single experiment (split=test-set)".format(parameters.dataset))

    # for each fold
    for split in splits:

        # parameters of the fold experiment (same experiment, different split)
        parameters_fold = copy.deepcopy(parameters)
        parameters_fold.split = split

        # path initialization
        path = initialization(parameters=parameters_fold)

        # metrics test ultralytics path
        metrics_path = path['ultralytics']['metrics']['test']
        print("{}: {}".format(split, path['experiment_ID']))

        if not os.path.isfile(metrics_path):
            raise FileNotFoundError(
                f"Metrics test ultralytics not found for {split}: {metrics_path}. "
                f"File: {__file__}"
            )

        # read metrics test (time columns are not averaged)
        metrics_fold = read_csv(filepath_or_buffer=metrics_path)
        metrics_fold = metrics_fold.drop(columns=[column for column in metrics_fold.columns if column.startswith("TIME")])
        metrics_folds.append(metrics_fold.iloc[0])

    # ---- #
    # MEAN #
    # ---- #
    metrics_mean = sum(metrics_folds) / len(metrics_folds)

    print("\n---------------------------"
          "\nMETRICS TEST MEAN (K-FOLD):"
          "\n---------------------------")
    for metric, value in metrics_mean.items():
        print("{}: {}".format(metric, my_round_value(value=float(value), digits=3)))

    # ------------------- #
    # SAVE METRICS (MEAN) #
    # ------------------- #
    # metrics-test-ultralytics-mean.csv
    metrics_test_mean(metrics_path=path_complete['ultralytics']['metrics']['test_mean'],
                      metrics_mean=metrics_mean)

    # execution mode complete
    execution_mode(mode=parameters.mode,
                   option='complete')


if __name__ == '__main__':
    main()
