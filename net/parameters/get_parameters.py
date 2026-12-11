import argparse

from net.parameters.parameters_choices import parameters_choices
from net.parameters.parameters_default import parameters_default
from net.parameters.parameters_help import parameters_help


def get_parameters(mode: str,
                   **values) -> argparse.Namespace:
    """
    Parameters of an experiment without the command line (scripts that read several experiments)

    :param mode: execution mode
    :param values: parameters different from the default
    :return: parameters
    """

    unknown = [name for name in values if name not in parameters_default]
    if len(unknown) > 0:
        raise ValueError("Unknown parameters: {}. File: {}".format(", ".join(unknown), __file__))

    return argparse.Namespace(mode=mode, **{**parameters_default, **values})


def experiments_parser() -> argparse.ArgumentParser:
    """
    Command line parameters of the scripts that read several experiments (the other parameters are the default ones)

    :return: parser
    """

    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument('--where', type=str, default=parameters_default['where'], help=parameters_help['where'])
    parser.add_argument('--do_dataset_augmentation', action='store_true', help=parameters_help['do_dataset_augmentation'])
    parser.add_argument('--GPU', type=str, default=parameters_default['GPU'], help=parameters_help['GPU'])
    parser.add_argument('--yolo_version', type=str, default='v26l', choices=parameters_choices['yolo_version'], help="YOLO model version (default: v26l)")
    parser.add_argument('--yoloe_version', type=str, default='yoloe-26l', choices=parameters_choices['yoloe_version'], help="YOLOE model version (default: yoloe-26l)")

    return parser


def get_experiment_parameters(mode: str,
                              parameters: argparse.Namespace,
                              **values) -> argparse.Namespace:
    """
    Parameters of an experiment, from the command line parameters of the script

    :param mode: execution mode
    :param parameters: command line parameters (experiments_parser)
    :param values: other parameters of the experiment (e.g. split)
    :return: parameters
    """

    version = {'yolo_version': parameters.yolo_version} if mode.startswith('test_ultralytics') else {'yoloe_version': parameters.yoloe_version}
    # the dataset name of the zero-shot experiments never has the '-augmented' suffix (no training)
    augmentation = parameters.do_dataset_augmentation and not mode.startswith('zeroshot')

    return get_parameters(mode=mode,
                          where=parameters.where,
                          GPU=parameters.GPU,
                          do_dataset_augmentation=augmentation,
                          **version,
                          **values)
