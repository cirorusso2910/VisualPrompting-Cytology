import argparse
import os

from net.initialization.ID.experimentID import experimentID
from net.initialization.path.result.ultralytics_result_path_complete import ultralytics_result_path_complete_dict
from net.initialization.path.ultralytics.ultralytics_folder_path_complete import ultralytics_folder_path_complete_dict
from net.initialization.utility.create_experiment_folders import create_experiment_folders
from net.initialization.utility.get_default_folders import get_default_folders
from net.initialization.utility.project_path import project_path
from net.initialization.yaml.get_yaml import get_yaml
from net.parameters.cross_dataset import test_folder_suffix
from net.parameters.parameters_modes import get_network_name


def initialization_complete(parameters: argparse.Namespace) -> dict:
    """
    Initialization function of the complete experiment (all the folds together, in the 'experiments_complete' folder)

    :param parameters: parameters-parsing
    :return: path dictionary
    """

    # ----------------- #
    # READ YAML CONFIGS #
    # ----------------- #
    # default
    default_folders = get_default_folders(where=parameters.where)
    # experiment complete
    experiment_folders = get_yaml(yaml_path=project_path('net/initialization/config/experiment/experiment_complete.yaml'))
    # result complete
    result_filenames = get_yaml(yaml_path=project_path('net/initialization/config/results/results_complete.yaml'))

    # --------------- #
    # EXPERIMENT PATH #
    # --------------- #
    experiment_ID = experimentID(parameters=parameters, complete=True)
    experiment_name = get_network_name(parameters.mode) + "|" + experiment_ID
    experiment_path = os.path.join(default_folders['experiments_complete'], experiment_name)

    # ---------------- #
    # ULTRALYTICS PATH #
    # ---------------- #
    # separate test folder with the test options (see cross_dataset.py)
    ultralytics_folders = dict(experiment_folders['ultralytics'])
    ultralytics_folders['test'] = ultralytics_folders['test'] + test_folder_suffix(parameters=parameters)
    ultralytics_folder_path = ultralytics_folder_path_complete_dict(experiment_path=experiment_path,
                                                                    ultralytics_folders=ultralytics_folders)

    ultralytics_results_path = ultralytics_result_path_complete_dict(experiment_ID=experiment_ID,
                                                                     result_filenames=result_filenames,
                                                                     ultralytics_folder_path=ultralytics_folder_path)

    # -------------------- #
    # CREATE RESULT FOLDER #
    # -------------------- #
    create_experiment_folders(experiment_path=experiment_path,
                              experiment_folder_path={'metrics_test_ultralytics': ultralytics_folder_path['metrics_test_ultralytics']})

    path = {
        'experiments_complete': default_folders['experiments_complete'],

        'experiment_ID': experiment_ID,
        'experiment_name': experiment_name,
        'experiment_path': experiment_path,

        'ultralytics': {
            'folders': ultralytics_folder_path,
            **ultralytics_results_path,
        },
    }

    return path
