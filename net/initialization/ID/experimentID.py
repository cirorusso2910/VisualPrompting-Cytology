import argparse

from net.initialization.ID.utility.parameters_ID import parameters_ID
from net.parameters.parameters_modes import MODE_FAMILY

# experiment-ID keys of each mode family (train and test of a family read/write the same experiment)
EXPERIMENT_ID_KEYS = {
    # training parameters (ep, lr, bs, optimizer)
    'yolo': ['dataset', 'split', 'ep', 'lr', 'bs', 'optimizer', 'model', 'eval', 'GPU'],
    # training parameters, number of visual examples and what is trained (savpe / head / neck_head / full)
    'yoloe_visual': ['dataset', 'split', 'ep', 'lr', 'bs', 'optimizer', 'model', 'visual_examples', 'visual_training', 'eval', 'GPU'],
    # no training parameters, text prompt after the model
    'yoloe_zeroshot_text': ['dataset', 'split', 'model', 'text_prompt', 'eval', 'GPU'],
    # no training parameters, number of visual examples after the model (all if None)
    'yoloe_zeroshot_visual': ['dataset', 'split', 'model', 'visual_examples', 'eval', 'GPU'],
}


def experimentID(parameters: argparse.Namespace,
                 complete: bool = False) -> str:
    """
    Concatenate experiment-ID

    :param parameters: parameters-parsing
    :param complete: experiment complete (all the folds together, no 'split' in the ID)
    :return: experiment-ID
    """

    parameters_ID_dict = parameters_ID(parameters=parameters)
    keys = EXPERIMENT_ID_KEYS[MODE_FAMILY[parameters.mode]]

    return "|".join(parameters_ID_dict[key] for key in keys if not (complete and key == 'split'))
