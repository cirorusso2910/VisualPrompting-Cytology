from dataclasses import dataclass

# ---------------- #
# PARAMETERS MODES #
# ---------------- #
# Single registry of the execution modes.
#
# Fields:
#   family      share the experiment-ID layout (see experimentID.py): train and test of a family read/write the same experiment
#   action      train | test | zeroshot | script
#   groups      groups of command line parameters accepted by the mode (see PARAMETER_GROUPS in parameters.py)


@dataclass(frozen=True)
class Mode:
    family: str
    action: str
    help: str
    groups: tuple[str, ...]


def _modes(family: str, groups: tuple[str, ...], modes: dict) -> dict:
    """ Build the modes of a family: {name: (action, help)}, test parameters only for the modes that do not train """
    return {name: Mode(family=family,
                       action=action,
                       help=help_text,
                       groups=groups + _ACTION_GROUPS[action])
            for name, (action, help_text) in modes.items()}


# groups of parameters by kind of mode
_TRAIN = ('common', 'training')  # training parameters are also part of the experiment-ID of the test modes
_ACTION_GROUPS = {
    'train': (),
    'test': ('test', 'test_options', 'gpu'),
    'zeroshot': ('test', 'test_options', 'gpu'),
    'script': ('test_options', 'gpu'),  # mean over the folds and error analysis: test folder and GPU name of the experiments to read
}

MODES = {
    # YOLO26 (closed-set)
    **_modes('yolo', _TRAIN + ('yolo',), {
        'train': ('train', 'train YOLO26'),
        'test_ultralytics': ('test', 'test YOLO26'),
        'script_test_complete': ('script', 'mean over the folds / error analysis of YOLO26'),
    }),

    # YOLOE-26 trained with visual prompts: SAVPE-only, Head-VP, Neck-Head-VP, Full-VP
    **_modes('yoloe_visual', _TRAIN + ('yoloe', 'visual_examples'), {
        'train_visual': ('train', 'SAVPE-only: train the visual prompt encoder SAVPE (rest of the network frozen)'),
        'train_visual_head': ('train', 'Head-VP: train the head, SAVPE included (backbone and neck frozen)'),
        'train_visual_neck_head': ('train', 'Neck-Head-VP: train neck and head (backbone frozen)'),
        'train_visual_full': ('train', 'Full-VP: train the whole network (nothing frozen)'),

        'test_visual_ultralytics': ('test', 'test SAVPE-only'),
        'test_visual_head_ultralytics': ('test', 'test Head-VP'),
        'test_visual_neck_head_ultralytics': ('test', 'test Neck-Head-VP'),
        'test_visual_full_ultralytics': ('test', 'test Full-VP'),

        'script_test_complete_visual': ('script', 'mean over the folds / error analysis of SAVPE-only'),
        'script_test_complete_visual_head': ('script', 'mean over the folds / error analysis of Head-VP'),
        'script_test_complete_visual_neck_head': ('script', 'mean over the folds / error analysis of Neck-Head-VP'),
        'script_test_complete_visual_full': ('script', 'mean over the folds / error analysis of Full-VP'),
    }),

    # YOLOE-26 pretrained, text prompt
    **_modes('yoloe_zeroshot_text', ('common', 'yoloe', 'text_prompt'), {
        'zeroshot_text_ultralytics': ('zeroshot', 'text zero-shot test'),
        'script_test_complete_zeroshot_text': ('script', 'mean over the folds / error analysis of the text zero-shot test'),
    }),

    # YOLOE-26 pretrained, visual prompts
    **_modes('yoloe_zeroshot_visual', ('common', 'yoloe', 'visual_examples'), {
        'zeroshot_visual_ultralytics': ('zeroshot', 'visual zero-shot test'),
        'script_test_complete_zeroshot_visual': ('script', 'mean over the folds / error analysis of the visual zero-shot test'),
    }),
}

# family of each mode
MODE_FAMILY = {name: mode.family for name, mode in MODES.items()}


def get_network_name(mode: str) -> str:
    """
    Network of the mode (first part of the experiment name)

    :param mode: execution mode
    :return: YOLO | YOLOE
    """
    return 'YOLO' if MODE_FAMILY[mode] == 'yolo' else 'YOLOE'


def is_test_complete(mode: str) -> bool:
    """
    Script-test-complete mode (script_test_complete for YOLO, script_test_complete_<experiment> for YOLOE)

    :param mode: execution mode
    :return: True if the mode reads the test of all the folds
    """
    return mode.startswith('script_test_complete')
