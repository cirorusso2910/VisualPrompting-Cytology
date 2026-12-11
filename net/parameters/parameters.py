import argparse

from net.parameters.parameters_choices import parameters_choices
from net.parameters.parameters_default import parameters_default
from net.parameters.parameters_help import parameters_help
from net.parameters.parameters_modes import MODES, get_network_name

# ---------- #
# PARAMETERS #
# ---------- #
# command line parameters: name -> (aliases, extra arguments of add_argument)
# default and help are read from parameters_default and parameters_help
PARAMETERS = {

    # -------------- #
    # INITIALIZATION #
    # -------------- #
    'where': ((), dict(type=str)),

    # ------- #
    # DATASET #
    # ------- #
    'dataset': ((), dict(type=str, choices=parameters_choices['dataset'])),
    'split': ((), dict(type=str)),
    'do_dataset_augmentation': ((), dict(action='store_true')),

    # ------ #
    # DEVICE #
    # ------ #
    'GPU': ((), dict(type=str)),
    'device': ((), dict(type=int)),
    'num_threads': ((), dict(type=int)),

    # --------------- #
    # REPRODUCIBILITY #
    # --------------- #
    'seed': ((), dict(type=int)),

    # ----- #
    # MODEL #
    # ----- #
    'yolo_version': ((), dict(type=str, choices=parameters_choices['yolo_version'])),
    'yoloe_version': ((), dict(type=str, choices=parameters_choices['yoloe_version'])),
    'text_prompt': ((), dict(type=str)),
    'num_visual_examples': ((), dict(type=int)),

    # ---------------- #
    # HYPER-PARAMETERS #
    # ---------------- #
    'epochs': (('--ep',), dict(type=int)),
    'lr_patience': ((), dict(type=int)),
    'batch_size_train': (('--bs',), dict(type=int)),
    'optimizer': ((), dict(type=str, choices=parameters_choices['optimizer'])),
    'learning_rate': (('--lr',), dict(type=float)),

    # ---- #
    # TEST #
    # ---- #
    'num_images': ((), dict(type=int)),
    'batch_size_test': ((), dict(type=int)),
    'test_dataset': ((), dict(type=str, choices=parameters_choices['test_dataset'])),
    'test_split': ((), dict(type=str)),
    'test_num_visual_examples': ((), dict(type=int)),
    'test_num_seed': ((), dict(type=int)),
}

# ----- #
# GROUP #
# ----- #
# groups of parameters (each parameter in exactly one group): a mode accepts only the parameters of its groups
# (groups of each mode: see parameters_modes.py)
PARAMETER_GROUPS = {
    'common': ['where', 'dataset', 'split', 'do_dataset_augmentation', 'device', 'num_threads', 'seed'],
    'gpu': ['GPU'],
    'training': ['epochs', 'lr_patience', 'batch_size_train', 'optimizer', 'learning_rate'],  # part of the experiment-ID (not lr_patience)
    'yolo': ['yolo_version'],
    'yoloe': ['yoloe_version'],
    'text_prompt': ['text_prompt'],
    'visual_examples': ['num_visual_examples'],
    'test': ['num_images', 'batch_size_test'],  # not part of the experiment-ID
    'test_options': ['test_dataset', 'test_split', 'test_num_visual_examples', 'test_num_seed'],  # separate test folder, not part of the experiment-ID (see cross_dataset.py)
}

# model version required by each network
REQUIRED_VERSION = {'YOLO': 'yolo_version', 'YOLOE': 'yoloe_version'}

# consistency: every parameter in exactly one group, every group used by the modes exists
_grouped = [name for names in PARAMETER_GROUPS.values() for name in names]
assert sorted(_grouped) == sorted(PARAMETERS), "PARAMETER_GROUPS and PARAMETERS do not match. File: {}".format(__file__)
assert all(group in PARAMETER_GROUPS for mode in MODES.values() for group in mode.groups), "Unknown parameter group in MODES. File: {}".format(__file__)


def parameters_parsing(modes: list[str]) -> argparse.Namespace:
    """
    Definition of parameters-parsing for each execution mode

    Each mode accepts only the parameters of its groups (parameters_modes.py): the other parameters are refused
    from the command line and take their default value.

    :param modes: execution modes of the script
    :return: parser of parameters parsing
    """

    # parser
    parser = argparse.ArgumentParser(description='Argument Parser')

    # -------------- #
    # EXECUTION MODE #
    # -------------- #
    parser_mode = parser.add_subparsers(title=parameters_help['mode'], dest='mode', metavar='mode', required=True)

    # for each execution mode
    for mode_name in modes:

        mode = MODES[mode_name]
        subparser = parser_mode.add_parser(mode_name, help=mode.help, description=mode.help)
        accepted = [name for group in mode.groups for name in PARAMETER_GROUPS[group]]
        version = REQUIRED_VERSION[get_network_name(mode_name)]

        # parameters accepted by the mode
        for name in accepted:
            aliases, arguments = PARAMETERS[name]
            subparser.add_argument('--' + name, *aliases,
                                   default=parameters_default[name],
                                   help=parameters_help[name].replace('%', '%%'),
                                   required=name == version,
                                   **arguments)

        # parameters not accepted by the mode (read anyway, e.g. by the experiment-ID): default value
        subparser.set_defaults(**{name: parameters_default[name] for name in PARAMETERS if name not in accepted})

    return parser.parse_args()
