import argparse
import copy

from net.parameters.parameters_modes import MODES

# ------------- #
# CROSS-DATASET #
# ------------- #
# Test of a model trained on parameters.dataset (source) on another dataset (target: --test_dataset, --test_split).
#   - the experiment (experiment-ID, model weights) is the one of the source dataset
#   - the dataset (dataset yaml: test images, train images used as visual examples, image shape) is the target dataset
#   - the results are saved in a separate test folder: test-ultralytics|test_dataset=<target>|split=<target split>[|visual_examples=<N>]
#   - visual prompt modes: the visual examples are train images of the target dataset, --test_num_visual_examples of them
#     (num_visual_examples is part of the experiment-ID: number of visual examples used in training)
#
# Number of visual examples in test (--test_num_visual_examples, also without cross-dataset):
#   - models trained with visual prompts (yoloe_visual test modes): test with N train images as visual examples
#     instead of the num_visual_examples of the training (e.g. sweep 1, 10, 100, 1000 on HMCHH-TCT)
#   - the results are saved in a separate test folder: test-ultralytics|visual_examples=<N>
#   - zero-shot visual: not used, num_visual_examples is already the number of visual examples of the test (experiment-ID)
#
# Number of seeds in test (--test_num_seed, visual prompt modes and zero-shot visual, also cross-dataset):
#   - K random selections of the visual examples (seeds seed, seed+1, ..., seed+K-1), one test for each selection
#   - metrics-test-ultralytics: mean over the seeds (same format, read by the script-test-complete modes)
#   - metrics-test-ultralytics-seeds: metrics of each seed + mean and std over the seeds
#   - the results are saved in a separate test folder (K > 1): test-ultralytics[...]|num_seed=<K>


def is_cross_dataset(parameters: argparse.Namespace) -> bool:
    """
    Cross-dataset test

    :param parameters: parameters-parsing
    :return: True if a test dataset is set
    """
    return getattr(parameters, 'test_dataset', None) is not None


def test_folder_suffix(parameters: argparse.Namespace) -> str:
    """
    Suffix of the test folder (cross-dataset results and tests with a different number of visual examples are saved in a separate test folder)

    :param parameters: parameters-parsing
    :return: '' | '|test_dataset=<target>|split=<target split>' (cross-dataset) + '|visual_examples=<N>' (--test_num_visual_examples) + '|num_seed=<K>' (--test_num_seed > 1)
    """
    suffix = ''

    # cross-dataset
    if is_cross_dataset(parameters):
        if parameters.test_split is None:
            raise ValueError("--test_dataset={} requires --test_split. File: {}".format(parameters.test_dataset, __file__))
        suffix += "|test_dataset={}|split={}".format(parameters.test_dataset, parameters.test_split)

    # number of visual examples in test
    if getattr(parameters, 'test_num_visual_examples', None) is not None:
        check_test_num_visual_examples(parameters=parameters)
        suffix += "|visual_examples={}".format(parameters.test_num_visual_examples)

    # number of seeds in test (random selections of the visual examples)
    if test_num_seed(parameters=parameters) > 1:
        suffix += "|num_seed={}".format(parameters.test_num_seed)

    return suffix


def test_num_seed(parameters: argparse.Namespace) -> int:
    """
    Number of seeds in test (random selections of the visual examples): only for the visual prompt modes (yoloe_visual, yoloe_zeroshot_visual)

    :param parameters: parameters-parsing
    :return: --test_num_seed (1 if not set)
    """
    num_seed = getattr(parameters, 'test_num_seed', None)
    if num_seed is None or num_seed == 1:
        return 1

    if num_seed < 1:
        raise ValueError("--test_num_seed must be >= 1 (got {}). File: {}".format(num_seed, __file__))

    family = MODES[parameters.mode].family
    if family not in ['yoloe_visual', 'yoloe_zeroshot_visual']:
        raise ValueError("--test_num_seed is supported only by the visual prompt modes (yoloe_visual, yoloe_zeroshot_visual), got '{}' ({}). File: {}".format(
            parameters.mode, family, __file__))

    return num_seed


def check_test_num_visual_examples(parameters: argparse.Namespace) -> None:
    """
    --test_num_visual_examples only for the models trained with visual prompts (yoloe_visual modes)

    :param parameters: parameters-parsing
    """
    family = MODES[parameters.mode].family
    if family != 'yoloe_visual':
        raise ValueError("--test_num_visual_examples is supported only by the modes of the models trained with visual prompts (yoloe_visual), got '{}' ({}){}. File: {}".format(
            parameters.mode, family,
            ": use --num_visual_examples (number of visual examples of the zero-shot test, part of the experiment-ID)" if family == 'yoloe_zeroshot_visual' else "",
            __file__))
    if parameters.test_num_visual_examples < 1:
        raise ValueError("--test_num_visual_examples must be >= 1 (got {}). File: {}".format(parameters.test_num_visual_examples, __file__))


def test_num_visual_examples(parameters: argparse.Namespace):
    """
    Number of visual examples used in test (visual prompt modes)

    :param parameters: parameters-parsing
    :return: --test_num_visual_examples (if set, also without cross-dataset), num_visual_examples otherwise (None = all train images)
    """
    if getattr(parameters, 'test_num_visual_examples', None) is not None:
        check_test_num_visual_examples(parameters=parameters)
        return parameters.test_num_visual_examples

    return parameters.num_visual_examples


def data_parameters(parameters: argparse.Namespace) -> argparse.Namespace:
    """
    Parameters of the dataset used by the mode: the target dataset in a cross-dataset test, the dataset otherwise

    :param parameters: parameters-parsing
    :return: parameters (same object if not cross-dataset, copy with dataset/split of the target otherwise)
    """

    # not cross-dataset, or a mode that does not read the test dataset (train, script): dataset of the experiment
    if not is_cross_dataset(parameters) or MODES[parameters.mode].action not in ['test', 'zeroshot']:
        return parameters

    # check test split
    test_folder_suffix(parameters=parameters)

    # target dataset
    target_parameters = copy.copy(parameters)
    target_parameters.dataset = parameters.test_dataset
    target_parameters.split = parameters.test_split

    return target_parameters
