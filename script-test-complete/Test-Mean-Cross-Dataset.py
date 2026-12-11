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
from net.parameters.cross_dataset import is_cross_dataset
from net.parameters.k_fold_splits import get_k_fold_splits
from net.parameters.parameters import parameters_parsing
from net.parameters.parameters_modes import MODES, is_test_complete
from net.utility.execution_mode import execution_mode

# test split of the mean on the whole target dataset (all the K-fold splits of the target dataset)
TEST_SPLIT_ALL = 'all'


def main():
    """
        | ------------------------------------ |
        | TEST - MEAN EXPERIMENT CROSS-DATASET |
        | ------------------------------------ |

        Mean of the cross-dataset test-ultralytics metrics:
        models trained on the K-folds of the source dataset (--dataset, e.g. HMCHH-TCT 5-fold),
        tested on the K-folds of the target dataset (--test_dataset, e.g. CRIC 1-fold-abnormal, 2-fold-abnormal)

        saved in the complete experiment folder ('experiments-complete') of the source dataset:
            - test-ultralytics|test_dataset=<target>|split=<target split>: mean over the source folds, for each target split
            - test-ultralytics|test_dataset=<target>|split=all: mean over all the source folds x target splits (whole target dataset)

    """

    print("| ------------------------------------ |\n"
          "| TEST - MEAN EXPERIMENT CROSS-DATASET |\n"
          "| ------------------------------------ |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    # command line parameter parsing
    parameters = parameters_parsing(modes=[mode for mode in MODES if is_test_complete(mode)])

    # cross-dataset test required (the target split is set by the script: all the K-fold splits of the target dataset)
    if not is_cross_dataset(parameters):
        raise ValueError("--test_dataset is required (cross-dataset mean). File: {}".format(__file__))
    if parameters.test_split is not None:
        raise ValueError("--test_split must not be set: the K-fold splits of {} are used. File: {}".format(parameters.test_dataset, __file__))

    # execution mode start
    execution_mode(mode=parameters.mode,
                   option='start')

    # K-fold splits of the source and target dataset
    source_splits = get_k_fold_splits(dataset=parameters.dataset)
    target_splits = get_k_fold_splits(dataset=parameters.test_dataset)

    print("\nSource: {} ({})"
          "\nTarget: {} ({})".format(parameters.dataset, ", ".join(source_splits), parameters.test_dataset, ", ".join(target_splits)))

    # ------------------------------ #
    # METRICS TEST (SOURCE x TARGET) #
    # ------------------------------ #
    metrics_all = []

    # for each target split
    for target_split in target_splits:

        print("\n-------------------------------"
              "\nMETRICS TEST: {} {}"
              "\n-------------------------------".format(parameters.test_dataset, target_split))

        metrics_folds = []

        # for each source fold
        for source_split in source_splits:

            # parameters of the fold experiment (same experiment, different split) tested on the target split
            parameters_fold = copy.deepcopy(parameters)
            parameters_fold.split = source_split
            parameters_fold.test_split = target_split

            # path initialization
            path = initialization(parameters=parameters_fold)

            # metrics test ultralytics path
            metrics_path = path['ultralytics']['metrics']['test']
            print("{}: {}".format(source_split, metrics_path))

            if not os.path.isfile(metrics_path):
                raise FileNotFoundError(
                    f"Metrics test ultralytics not found for {source_split} tested on {parameters.test_dataset} {target_split}: {metrics_path}. "
                    f"File: {__file__}"
                )

            # read metrics test (time columns are not averaged)
            metrics_fold = read_csv(filepath_or_buffer=metrics_path)
            metrics_fold = metrics_fold.drop(columns=[column for column in metrics_fold.columns if column.startswith("TIME")])
            metrics_folds.append(metrics_fold.iloc[0])

        # mean over the source folds (target split)
        metrics_mean = sum(metrics_folds) / len(metrics_folds)
        save_metrics_mean(parameters=parameters,
                          test_split=target_split,
                          metrics_mean=metrics_mean,
                          title="METRICS TEST MEAN ({} folds of {}, {} {})".format(len(metrics_folds), parameters.dataset, parameters.test_dataset, target_split))

        metrics_all.extend(metrics_folds)

    # mean over all the source folds x target splits (whole target dataset)
    metrics_mean_all = sum(metrics_all) / len(metrics_all)
    save_metrics_mean(parameters=parameters,
                      test_split=TEST_SPLIT_ALL,
                      metrics_mean=metrics_mean_all,
                      title="METRICS TEST MEAN ({} folds of {} x {} splits of {}: whole {})".format(len(source_splits), parameters.dataset, len(target_splits), parameters.test_dataset, parameters.test_dataset))

    # execution mode complete
    execution_mode(mode=parameters.mode,
                   option='complete')


def save_metrics_mean(parameters, test_split: str, metrics_mean, title: str) -> None:
    """
    Print and save the mean of the metrics in the complete experiment folder (test-ultralytics|test_dataset=<target>|split=<test_split>)

    :param parameters: parameters-parsing
    :param test_split: target split of the test folder
    :param metrics_mean: mean of the metrics
    :param title: title printed
    """

    # parameters of the complete experiment (test folder of the target split)
    parameters_complete = copy.deepcopy(parameters)
    parameters_complete.test_split = test_split

    # path initialization (experiments-complete folder, no split in the ID)
    path_complete = initialization_complete(parameters=parameters_complete)

    print("\n{}\n{}".format(title, "-" * len(title)))
    for metric, value in metrics_mean.items():
        print("{}: {}".format(metric, my_round_value(value=float(value), digits=3)))

    # metrics-test-ultralytics-mean.csv
    metrics_test_mean(metrics_path=path_complete['ultralytics']['metrics']['test_mean'],
                      metrics_mean=metrics_mean)
    print("Saved: {}".format(path_complete['ultralytics']['metrics']['test_mean']))


if __name__ == '__main__':
    main()
