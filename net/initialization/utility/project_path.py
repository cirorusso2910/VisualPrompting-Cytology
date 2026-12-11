import os

# root of the repository
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def project_path(path: str) -> str:
    """
    Absolute path: relative paths are relative to the root of the repository (not to the current folder)

    :param path: relative or absolute path
    :return: absolute path
    """
    return os.path.join(PROJECT_ROOT, os.path.expanduser(path))
