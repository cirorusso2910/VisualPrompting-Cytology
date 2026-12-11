import copy
import os
import sys

import pandas as pd

# project root in the import path (the script can be run from any folder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.data.utility.read_dataset_yaml import get_dataset_yaml_path, read_dataset_yaml
from net.initialization.initialization import initialization
from net.initialization.initialization_complete import initialization_complete
from net.metrics.error_analysis.error_analysis_ultralytics import error_analysis, load_ground_truth, load_predictions
from net.metrics.utility.my_round_value import my_round_value
from net.parameters.k_fold_splits import SHARED_TEST_SET, get_k_fold_splits
from net.parameters.parameters import parameters_parsing
from net.parameters.parameters_modes import MODE_FAMILY, MODES, is_test_complete
from net.utility.execution_mode import execution_mode

# folder of the error analysis (in the test-ultralytics folder of each experiment and of the experiment complete)
ERROR_ANALYSIS_FOLDER = 'error-analysis'
# test split of the mean on the whole target dataset (cross-dataset)
TEST_SPLIT_ALL = 'all'


def main():
    """
        | ---------------------------------- |
        | ERROR ANALYSIS - ULTRALYTICS       |
        | ---------------------------------- |

        Error analysis of the Ultralytics test of the K-fold experiments (YOLO and YOLOE, single class):
        decomposition of FP (duplicate, localization, background) and FN (localization, low score, missed),
        recall by GT size and border, at the confidence threshold of the max F1 (IoU 0.5)

        Same parameters of the script-test-complete scripts (mode script_test_complete_<experiment>):
            - script_test_complete: YOLO
            - script_test_complete_<experiment>: YOLOE
            - --test_dataset=<target>: cross-dataset test (all the K-fold splits of the target dataset, + all)
            - --test_num_visual_examples / --test_num_seed: test folder with a different number of visual examples

        Output:
            - <experiment>/<test folder>/error-analysis/error-analysis|<ID>.csv: summary of the fold
            - <experiment>/<test folder>/error-analysis/error-analysis-images|<ID>.csv: errors of each test image
            - <experiment complete>/<test folder>/error-analysis/error-analysis-mean|<ID>.csv: mean and std over the folds
            - <experiment complete>/<test folder>/error-analysis/error-analysis-images-mean|<ID>.csv: errors of each test
              image summed over the folds (only if the folds share the test set), images with the most errors first

    """

    print("| ---------------------------------- |\n"
          "| ERROR ANALYSIS - ULTRALYTICS       |\n"
          "| ---------------------------------- |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    parameters = parameters_parsing(modes=[mode for mode in MODES if is_test_complete(mode)])

    # execution mode start
    execution_mode(mode=parameters.mode,
                   option='start')

    # K-fold splits of the dataset
    source_splits = get_k_fold_splits(dataset=parameters.dataset)

    # zero-shot text on a dataset with the test set shared by the folds: single experiment (split=test-set)
    if MODE_FAMILY[parameters.mode] == 'yoloe_zeroshot_text' and parameters.dataset in SHARED_TEST_SET:
        source_splits = source_splits[:1]

    # cross-dataset: all the K-fold splits of the target dataset
    cross_dataset = parameters.test_dataset is not None
    if cross_dataset:
        if parameters.test_split is not None:
            raise ValueError("--test_split must not be set: the K-fold splits of {} are used. File: {}".format(parameters.test_dataset, __file__))
        target_splits = get_k_fold_splits(dataset=parameters.test_dataset)
    else:
        target_splits = [None]

    summaries_all = []
    for target_split in target_splits:

        summaries = []
        images_folds = []
        for source_split in source_splits:

            # parameters of the fold experiment
            parameters_fold = copy.deepcopy(parameters)
            parameters_fold.split = source_split
            parameters_fold.test_split = target_split

            path = initialization(parameters=parameters_fold)

            title = source_split if target_split is None else "{} -> {} {}".format(source_split, parameters.test_dataset, target_split)
            print("\n{}\n{}: {}".format("-" * 40, title, path['experiment_name']))

            predictions_path = path['ultralytics']['predictions']['test']
            if not os.path.isfile(predictions_path):
                raise FileNotFoundError("Predictions not found for {}: {}. File: {}".format(title, predictions_path, __file__))

            # ground truth and predictions
            ground_truth = load_ground_truth(test_images_dir=test_images_dir(path=path, parameters=parameters_fold))
            predictions = load_predictions(predictions_path=predictions_path,
                                           image_ids=list(ground_truth))

            # error analysis
            summary, images = error_analysis(ground_truth=ground_truth,
                                             predictions=predictions)
            print_summary(summary=summary)
            check_metrics(summary=summary,
                          metrics_path=path['ultralytics']['metrics']['test'])

            # save (test folder of the fold experiment)
            folder = os.path.join(path['ultralytics']['folders']['test'], ERROR_ANALYSIS_FOLDER)
            os.makedirs(folder, exist_ok=True)
            save_csv(dataframe=pd.DataFrame([summary]),
                     path=os.path.join(folder, "error-analysis|{}.csv".format(path['experiment_ID'])))
            images.to_csv(os.path.join(folder, "error-analysis-images|{}.csv".format(path['experiment_ID'])), index=False)

            summaries.append(summary)
            images_folds.append(images)

        # mean over the source folds
        save_complete(parameters=parameters,
                      test_split=target_split,
                      summaries=summaries,
                      images_folds=images_folds,
                      shared_test_set=parameters.dataset in SHARED_TEST_SET or cross_dataset)
        summaries_all.extend(summaries)

    # cross-dataset: mean over all the source folds x target splits (whole target dataset)
    if cross_dataset:
        save_complete(parameters=parameters,
                      test_split=TEST_SPLIT_ALL,
                      summaries=summaries_all,
                      images_folds=None,
                      shared_test_set=False)

    # execution mode complete
    execution_mode(mode=parameters.mode,
                   option='complete')


def test_images_dir(path: dict,
                    parameters) -> str:
    """
    Test images directory of the test: the dataset of the experiment, the target dataset in a cross-dataset test
    (the script modes initialize the path with the dataset of the experiment)

    :param path: path of the fold experiment
    :param parameters: parameters of the fold experiment
    :return: test images directory
    """
    if parameters.test_dataset is None:
        return path['dataset_yaml_path']['test']

    dataset_yaml_path = get_dataset_yaml_path(doc_path=path['doc'],
                                              dataset=parameters.test_dataset,
                                              split=parameters.test_split)
    return read_dataset_yaml(dataset_yaml_path=dataset_yaml_path,
                             datasets_path=path['datasets'])['test']


def save_complete(parameters,
                  test_split,
                  summaries: list,
                  images_folds,
                  shared_test_set: bool) -> None:
    """
    Save mean and std over the folds (and the errors of each test image summed over the folds) in the experiment complete

    :param parameters: parameters-parsing
    :param test_split: target split (cross-dataset) or None
    :param summaries: summary of each fold
    :param images_folds: per-image errors of each fold (None: not saved)
    :param shared_test_set: the folds share the test set (per-image errors summed over the folds)
    """
    parameters_complete = copy.deepcopy(parameters)
    parameters_complete.test_split = test_split
    path_complete = initialization_complete(parameters=parameters_complete)

    summary_folds = pd.DataFrame(summaries)
    mean = summary_folds.mean(axis=0)
    std = summary_folds.std(axis=0, ddof=1) if len(summary_folds) > 1 else summary_folds.iloc[0] * 0
    complete = pd.DataFrame([mean, std], index=['mean', 'std'])
    complete.insert(0, 'FOLDS', len(summary_folds))

    print("\n{}\nMEAN ({} folds{}): {}".format("=" * 40, len(summary_folds),
                                                "" if test_split is None else ", {} {}".format(parameters.test_dataset, test_split),
                                                path_complete['experiment_name']))
    print_summary(summary=mean.to_dict())

    folder = os.path.join(path_complete['ultralytics']['folders']['test'], ERROR_ANALYSIS_FOLDER)
    os.makedirs(folder, exist_ok=True)
    save_csv(dataframe=complete.reset_index().rename(columns={'index': 'STAT'}),
             path=os.path.join(folder, "error-analysis-mean|{}.csv".format(path_complete['experiment_ID'])))

    # errors of each test image summed over the folds (same test set)
    if images_folds is not None and shared_test_set and len(images_folds) > 1:
        images = pd.concat(images_folds).groupby('IMAGE', as_index=False).sum(numeric_only=True)
        images['GT'] = images['GT'] // len(images_folds)
        images.insert(1, 'FOLDS', len(images_folds))
        images = images.sort_values(by=['ERRORS', 'IMAGE'], ascending=[False, True]).reset_index(drop=True)
        images.to_csv(os.path.join(folder, "error-analysis-images-mean|{}.csv".format(path_complete['experiment_ID'])), index=False)
        print("Images with the most errors (sum over {} folds): {}".format(
            len(images_folds), ", ".join("{} ({})".format(r.IMAGE, r.ERRORS) for r in images.head(5).itertuples())))


def check_metrics(summary: dict,
                  metrics_path: str) -> None:
    """
    Compare precision/recall/F1 with the metrics of the Ultralytics test (different matching and threshold: close, not equal)

    :param summary: summary of the error analysis
    :param metrics_path: metrics-test-ultralytics path
    """
    if not os.path.isfile(metrics_path):
        print("Metrics test ultralytics not found (no check): {}".format(metrics_path))
        return
    metrics = pd.read_csv(metrics_path).iloc[0]
    print("Check vs Ultralytics: PRECISION {:.3f} / {:.3f}, RECALL {:.3f} / {:.3f}, F1 {:.3f} / {:.3f}".format(
        summary['PRECISION'], metrics['PRECISION'], summary['RECALL'], metrics['RECALL'], summary['F1'], metrics['F1']))


def print_summary(summary: dict) -> None:
    """
    Print the summary of the error analysis

    :param summary: summary
    """
    print("conf {:.3f} | GT {:.0f} | TP {:.1f} | FP {:.1f} (dup {:.0%}, loc {:.0%}, bg {:.0%}) | FN {:.1f} (loc {:.0%}, low score {:.0%}, missed {:.0%})".format(
        summary['CONF'], summary['GT'], summary['TP'],
        summary['FP'], summary['FP_DUPLICATE_%'], summary['FP_LOCALIZATION_%'], summary['FP_BACKGROUND_%'],
        summary['FN'], summary['FN_LOCALIZATION_%'], summary['FN_LOW_SCORE_%'], summary['FN_MISSED_%']))
    print("P {:.3f} R {:.3f} F1 {:.3f} | TP mean IoU {:.3f} | recall small/medium/large {:.3f}/{:.3f}/{:.3f} | recall border/inner {:.3f}/{:.3f}".format(
        summary['PRECISION'], summary['RECALL'], summary['F1'], summary['TP_MEAN_IOU'],
        summary['RECALL_SMALL'], summary['RECALL_MEDIUM'], summary['RECALL_LARGE'],
        summary['RECALL_BORDER'], summary['RECALL_INNER']))


def save_csv(dataframe: pd.DataFrame,
             path: str) -> None:
    """
    Save a DataFrame to CSV with the values rounded to 3 digits

    :param dataframe: DataFrame
    :param path: CSV path
    """
    dataframe = dataframe.apply(lambda column: column.map(lambda value: my_round_value(value=float(value), digits=3))
                                if pd.api.types.is_float_dtype(column) else column)
    dataframe.to_csv(path, index=False)


if __name__ == "__main__":
    main()
