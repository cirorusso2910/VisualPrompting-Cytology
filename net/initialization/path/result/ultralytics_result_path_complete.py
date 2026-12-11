import os
from typing import Any

from net.initialization.utility.format_experiment_folders import format_experiment_folders


def ultralytics_result_path_complete_dict(experiment_ID: str,
                                          result_filenames: dict[str, Any],
                                          ultralytics_folder_path: dict[str, str]) -> dict[str, Any]:
    """
    Build Ultralytics result file path dictionary of the complete experiment.

    :param experiment_ID: experiment complete ID
    :param result_filenames: result filename dictionary loaded from YAML (results_complete.yaml)
    :param ultralytics_folder_path: Ultralytics folder path dictionary (complete)
    :return: Ultralytics result file path dictionary
    """

    # format result filenames
    result_filenames = format_experiment_folders(experiment_folders=result_filenames,
                                                 values={
                                                     'experiment_ID': experiment_ID,
                                                 })

    result_path = {
        'metrics': {
            # mean of the metrics of the folds
            'test_mean': os.path.join(ultralytics_folder_path['metrics_test_ultralytics'], result_filenames['metrics']['test_ultralytics_mean']),
        },
    }

    return result_path
