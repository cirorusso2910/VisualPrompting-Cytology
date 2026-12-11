from net.initialization.utility.project_path import project_path
from net.initialization.yaml.get_yaml import get_yaml


def get_default_folders(where: str) -> dict:
    """
    Folders (datasets, doc, experiments, experiments_complete) of an entry of default.yaml, as absolute paths

    :param where: entry of default.yaml (--where)
    :return: folders dictionary
    """

    default_folders = get_yaml(yaml_path=project_path('net/initialization/config/default/default.yaml'))

    if where not in default_folders:
        raise ValueError("Invalid --where '{}'. Expected one of [{}] (default.yaml). File: {}".format(where, ', '.join(default_folders), __file__))

    return {name: project_path(folder) for name, folder in default_folders[where].items()}
