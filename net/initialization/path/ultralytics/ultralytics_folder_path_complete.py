import os


def ultralytics_folder_path_complete_dict(experiment_path: str,
                                          ultralytics_folders: dict[str, str]) -> dict[str, str]:
    """
    Build Ultralytics test folder path dictionary of the complete experiment

    :param experiment_path: experiment complete path
    :param ultralytics_folders: Ultralytics folders dictionary (experiment_complete.yaml)
    :return: Ultralytics test folder path dictionary
    """

    # test-ultralytics
    test_path = os.path.join(experiment_path, ultralytics_folders['test'])

    # metrics test ultralytics
    metrics_test_ultralytics_path = os.path.join(test_path, ultralytics_folders['metrics_test_ultralytics'])

    ultralytics_folder_path = {
        'test': test_path,

        'metrics_test_ultralytics': metrics_test_ultralytics_path,
    }

    return ultralytics_folder_path
