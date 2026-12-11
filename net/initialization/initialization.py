import argparse
import os

from net.data.utility.read_dataset_yaml import get_dataset_yaml_path, read_dataset_yaml, write_dataset_yaml
from net.initialization.ID.experimentID import experimentID
from net.initialization.path.result.ultralytics_result_path import ultralytics_result_path_dict
from net.initialization.path.ultralytics.ultralytics_folder_path import ultralytics_folder_path_dict
from net.initialization.utility.create_experiment_folders import create_experiment_folders
from net.initialization.utility.get_default_folders import get_default_folders
from net.initialization.utility.project_path import project_path
from net.initialization.yaml.get_yaml import get_yaml
from net.parameters.cross_dataset import data_parameters, test_folder_suffix
from net.parameters.parameters_modes import MODES, get_network_name


def initialization(parameters: argparse.Namespace,
                   read_only: bool = False) -> dict:
    """
    Initialization function

    :param parameters: parameters-parsing
    :param read_only: only the paths of the experiment (scripts that read an experiment: no folder or file is created)
    :return: path dictionary
    """

    action = MODES[parameters.mode].action
    read_only = read_only or action == 'script'

    # ----------------- #
    # READ YAML CONFIGS #
    # ----------------- #
    # default
    default_folders = get_default_folders(where=parameters.where)
    # experiment
    experiment_folders = get_yaml(yaml_path=project_path('net/initialization/config/experiment/experiment.yaml'))
    # result
    result_filenames = get_yaml(yaml_path=project_path('net/initialization/config/results/results.yaml'))

    # ------------ #
    # DATASET YAML #
    # ------------ #
    # dataset used by the mode: dataset of the experiment, target dataset in a cross-dataset test (see cross_dataset.py)
    dataset_parameters = data_parameters(parameters=parameters)
    dataset_yaml_path = get_dataset_yaml_path(doc_path=default_folders['doc'],
                                              dataset=dataset_parameters.dataset,
                                              split=dataset_parameters.split)
    # images folders
    path_dataset_yaml_dict = read_dataset_yaml(dataset_yaml_path=dataset_yaml_path,
                                               datasets_path=default_folders['datasets'])
    # dataset yaml read by Ultralytics (absolute path of the dataset)
    if not read_only:
        dataset_yaml_path = write_dataset_yaml(dataset_yaml_path=dataset_yaml_path,
                                               datasets_path=default_folders['datasets'],
                                               output_path=os.path.join(default_folders['experiments'], "dataset-yaml",
                                                                        "{}-{}.yaml".format(dataset_parameters.dataset, dataset_parameters.split)))

    # --------------- #
    # EXPERIMENT PATH #
    # --------------- #
    experiment_ID = experimentID(parameters=parameters)
    experiment_name = get_network_name(parameters.mode) + "|" + experiment_ID
    experiment_path = os.path.join(default_folders['experiments'], experiment_name)

    # ---------------- #
    # ULTRALYTICS PATH #
    # ---------------- #
    # ultralytics folders path (separate test folder with the test options: see cross_dataset.py)
    ultralytics_folders = dict(experiment_folders['ultralytics'])
    ultralytics_folders['test'] = ultralytics_folders['test'] + test_folder_suffix(parameters=parameters)
    ultralytics_folder_path = ultralytics_folder_path_dict(experiment_path=experiment_path,
                                                           ultralytics_folders=ultralytics_folders)

    # ultralytics results path
    ultralytics_results_path = ultralytics_result_path_dict(experiment_ID=experiment_ID,
                                                            result_filenames=result_filenames,
                                                            ultralytics_folder_path=ultralytics_folder_path)

    # ------------------ #
    # CREATE TEST FOLDER #
    # ------------------ #
    # the experiment folder is created by the Ultralytics training
    if action in ['test', 'zeroshot'] and not read_only:
        create_experiment_folders(experiment_path=ultralytics_folder_path['test'],
                                  experiment_folder_path={name: ultralytics_folder_path[name]
                                                          for name in ['metrics_test_ultralytics', 'output_test_ultralytics']})

    path = {
        'datasets': default_folders['datasets'],
        'doc': default_folders['doc'],
        'experiments': default_folders['experiments'],

        'dataset_yaml': dataset_yaml_path,
        'dataset_yaml_path': path_dataset_yaml_dict,

        'architecture': os.path.join(default_folders['doc'], "architecture", "yoloe-26"),
        'weights': os.path.join(default_folders['doc'], "weights"),

        'experiment_ID': experiment_ID,
        'experiment_name': experiment_name,

        'ultralytics': {
            'folders': ultralytics_folder_path,
            **ultralytics_results_path,
        },
    }

    return path
