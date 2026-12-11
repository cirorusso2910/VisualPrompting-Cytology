import os


def ultralytics_folder_path_dict(experiment_path: str,
                                 ultralytics_folders: dict[str, str]) -> dict[str, str]:
    """
    Build Ultralytics test folder path dictionary

    :param experiment_path: experiment path
    :param ultralytics_folders: Ultralytics folders dictionary
    :return: Ultralytics test folder path dictionary
    """

    # ------------------------ #
    # TEST-ULTRALYTICS FOLDERS #
    # ------------------------ #

    # test-ultralytics
    test_path = os.path.join(experiment_path, ultralytics_folders['test'])

    # weights
    weights_path = os.path.join(experiment_path, ultralytics_folders['weights'])

    # metrics test ultralytics
    metrics_test_ultralytics_path = os.path.join(test_path, ultralytics_folders['metrics_test_ultralytics'])

    # output test (images with predictions)
    output_test_ultralytics_path = os.path.join(test_path, ultralytics_folders['output_test_ultralytics'])

    ultralytics_folder_path = {
        'test': test_path,

        'weights': weights_path,

        'metrics_test_ultralytics': metrics_test_ultralytics_path,

        'output_test_ultralytics': output_test_ultralytics_path,
    }

    return ultralytics_folder_path
