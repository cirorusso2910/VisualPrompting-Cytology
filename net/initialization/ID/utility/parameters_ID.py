import argparse
import re

from net.device.get_GPU_name import get_GPU_name
from net.metrics.utility.my_notation import scientific_notation
from net.parameters.k_fold_splits import is_shared_test_set
from net.parameters.parameters_modes import MODE_FAMILY


def visual_training(mode: str) -> str:
    """
    What is trained with visual prompts (part of the experiment-ID of the yoloe_visual modes)

    :param mode: execution mode
    :return: neck_head | head | full | savpe
    """
    # neck_head before head: 'neck_head' also contains '_head'
    if 'visual_neck_head' in mode:
        return 'neck_head'
    elif 'visual_head' in mode:
        return 'head'
    elif 'visual_full' in mode:
        return 'full'
    else:
        return 'savpe'


def parameters_ID(parameters: argparse.Namespace) -> dict[str, str]:
    """
    Get parameters ID

    :param parameters: parameters-parsing
    :return: parameters ID dictionary
    """

    split = parameters.split
    if MODE_FAMILY[parameters.mode] == 'yoloe_zeroshot_text' and is_shared_test_set(dataset=parameters.dataset, split=split):
        # zero-shot text does not use train/validation: same result in every fold of a dataset with the test set shared by the folds
        split = 'test-set'

    if parameters.yolo_version is not None:
        model = "YOLO{}".format(parameters.yolo_version)  # YOLOv26l
    else:
        model = parameters.yoloe_version.upper()  # YOLOE-26L

    return {
        'dataset': "dataset={}{}".format(parameters.dataset, "-augmented" if parameters.do_dataset_augmentation else ""),
        'split': "split={}".format(split),
        'ep': "ep={}".format(parameters.epochs),
        'lr': "lr={}".format(scientific_notation(parameters.learning_rate)),
        'bs': "bs={}".format(parameters.batch_size_train),
        'optimizer': "optimizer={}".format(parameters.optimizer),
        'model': "model={}".format(model),
        'text_prompt': "text_prompt={}".format(re.sub(r'[^A-Za-z0-9]+', '-', parameters.text_prompt).strip('-')),  # 'abnormal cell' -> abnormal-cell
        'visual_examples': "visual_examples={}".format('all' if parameters.num_visual_examples is None else parameters.num_visual_examples),
        'visual_training': "visual_training={}".format(visual_training(mode=parameters.mode)),
        'eval': "eval=ultralytics",
        'GPU': "GPU={}".format(parameters.GPU if parameters.GPU is not None else get_GPU_name()),
    }
