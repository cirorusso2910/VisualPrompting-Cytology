import os
import tempfile

import yaml


def get_dataset_yaml_path(doc_path: str,
                          dataset: str,
                          split: str) -> str:
    """
    Path of the dataset yaml file

    :param doc_path: doc folder
    :param dataset: dataset name
    :param split: dataset split
    :return: dataset yaml path
    """

    dataset_yaml_path = os.path.join(doc_path, "dataset-yaml", dataset, "{}.yaml".format(split))
    if not os.path.isfile(dataset_yaml_path):
        raise FileNotFoundError("Dataset yaml not found for dataset '{}', split '{}': {}. File: {}".format(dataset, split, dataset_yaml_path, __file__))

    return dataset_yaml_path


def read_dataset_yaml(dataset_yaml_path: str,
                      datasets_path: str) -> dict:
    """
    Read the images folders of a dataset yaml file

    :param dataset_yaml_path: dataset yaml path
    :param datasets_path: datasets folder
    :return: dictionary with the absolute path of the train, validation and test images folders
    """

    with open(dataset_yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    root = os.path.join(datasets_path, cfg["path"])

    return {split: os.path.join(root, cfg[split]) for split in ['train', 'val', 'test']}


def write_dataset_yaml(dataset_yaml_path: str,
                       datasets_path: str,
                       output_path: str) -> str:
    """
    Write the dataset yaml file with the absolute path of the dataset

    Ultralytics looks for a relative dataset path in the datasets folder of its own settings (a file in the home of
    the user): with an absolute path these settings are neither used nor modified

    :param dataset_yaml_path: dataset yaml path
    :param datasets_path: datasets folder
    :param output_path: dataset yaml path to write
    :return: dataset yaml path written
    """

    with open(dataset_yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg["path"] = os.path.join(datasets_path, cfg["path"])

    # written in a temporary file and renamed: experiments started together can use the same dataset yaml
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=os.path.dirname(output_path), suffix=".tmp", delete=False) as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    os.chmod(f.name, 0o644)
    os.replace(f.name, output_path)

    return output_path
