import os
from typing import Any

from net.initialization.utility.format_experiment_folders import format_experiment_folders


def ultralytics_result_path_dict(experiment_ID: str,
                                 result_filenames: dict[str, Any],
                                 ultralytics_folder_path: dict[str, str]) -> dict[str, Any]:
    """
    Build Ultralytics result file path dictionary.

    :param experiment_ID: experiment ID
    :param result_filenames: result filename dictionary loaded from YAML
    :param ultralytics_folder_path: Ultralytics folder path dictionary
    :return: Ultralytics result file path dictionary
    """

    # ----------------------- #
    # FORMAT RESULT FILENAMES #
    # ----------------------- #
    result_filenames = format_experiment_folders(experiment_folders=result_filenames,
                                                 values={
                                                     'experiment_ID': experiment_ID,
                                                 })

    # ----------- #
    # RESULT PATH #
    # ----------- #
    result_path = {
        'model': {
            'best': os.path.join(ultralytics_folder_path['weights'], result_filenames['model']['best']),
            'last': os.path.join(ultralytics_folder_path['weights'], result_filenames['model']['last']),
        },

        'metrics': {
            'test': os.path.join(ultralytics_folder_path['metrics_test_ultralytics'], result_filenames['metrics']['test_ultralytics']),
        },

        'predictions': {
            'test': os.path.join(ultralytics_folder_path['test'], result_filenames['predictions']['test_ultralytics']),
        },

        'output': {
            'test': ultralytics_folder_path['output_test_ultralytics'],
        },
    }

    return result_path
