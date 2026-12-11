from pathlib import Path
from typing import Any


def create_experiment_folders(experiment_path: str,
                              experiment_folder_path: dict[str, Any]) -> None:
    """
    Create the main experiment folder and all subfolders

    :param experiment_path: main experiment folder path
    :param experiment_folder_path: experiment folder path dictionary
    """

    # create experiment main path
    main_path = Path(experiment_path)
    main_path.mkdir(parents=True, exist_ok=True)

    # create nested path
    create_nested_folders(experiment_folder_path=experiment_folder_path)


def create_nested_folders(experiment_folder_path: dict[str, Any]) -> None:
    """
    Recursively create folders contained in a nested experiment path dictionary.

    :param experiment_folder_path: experiment folder path dictionary
    """

    for value in experiment_folder_path.values():
        if isinstance(value, dict):
            create_nested_folders(experiment_folder_path=value)
        else:
            Path(value).mkdir(parents=True, exist_ok=True)
