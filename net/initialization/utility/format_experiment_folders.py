from typing import Any


def format_experiment_folders(experiment_folders: Any,
                              values: dict[str, Any]) -> Any:
    """
    Format experiment folder templates loaded from YAML.

    :param experiment_folders: experiment folder configuration
    :param values: placeholder values used in format strings
    :return: formatted experiment folder configuration
    """

    if isinstance(experiment_folders, dict):
        return {
            key: format_experiment_folders(experiment_folders=value,
                                           values=values)
            for key, value in experiment_folders.items()
        }

    if isinstance(experiment_folders, list):
        return [
            format_experiment_folders(experiment_folders=value,
                                      values=values)
            for value in experiment_folders
        ]

    if isinstance(experiment_folders, str):
        return experiment_folders.format(**values)

    return experiment_folders
