import os
import random
from typing import List, Optional

import natsort
import yaml

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def select_visual_examples(train_images_dir: str,
                           num_visual_examples: Optional[int],
                           seed: int) -> List[str]:
    """
    Select the train images used as visual examples (reproducible random sampling)

    :param train_images_dir: train images directory
    :param num_visual_examples: number of visual examples (None = all train images)
    :param seed: seed for the random sampling
    :return: list of image paths (natural sorted)
    """

    # all train images (natural sorted)
    filenames = natsort.natsorted([f for f in os.listdir(train_images_dir) if f.lower().endswith(IMAGE_EXTENSIONS)])
    if len(filenames) == 0:
        raise ValueError("No images found in {}. File: {}".format(train_images_dir, __file__))

    # all images
    if num_visual_examples is None or num_visual_examples >= len(filenames):
        selected = filenames
    else:
        if num_visual_examples < 1:
            raise ValueError("num_visual_examples must be >= 1 (got {}). File: {}".format(num_visual_examples, __file__))
        # dedicated generator: do not alter the global random state
        selected = natsort.natsorted(random.Random(seed).sample(filenames, num_visual_examples))

    return [os.path.join(train_images_dir, f) for f in selected]


def write_refer_yaml(dataset_yaml_path: str,
                     image_paths: List[str],
                     folder: str,
                     visual_prompt: bool = False) -> str:
    """
    Write the Ultralytics reference dataset (refer_data) whose train split is the list of visual example images

    visual_prompt=True (test with visual prompts): also val and test splits are the list of visual example images.
    Ultralytics (YOLOEDetectValidator.get_vpe_dataloader) extracts the visual prompt embeddings from
    refer_data[split] with split = split of the validation ('test'), not from refer_data['train']:
    without this, the visual prompts would be extracted from the test images (and their annotations).
    The evaluation is done on the original dataset yaml (data), not on refer_data.

    :param dataset_yaml_path: original dataset yaml path
    :param image_paths: visual example image paths (absolute)
    :param folder: folder where refer-train.txt and refer.yaml are written
    :param visual_prompt: True for the test with visual prompts (all the splits = visual examples)
    :return: refer yaml path
    """

    # list of visual example images (one absolute path per line)
    refer_list_path = os.path.join(folder, "refer-train.txt")
    with open(refer_list_path, "w") as f:
        f.write("\n".join(os.path.abspath(p) for p in image_paths) + "\n")

    # same dataset yaml with train split replaced by the list (absolute path: ignores 'path')
    with open(dataset_yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg['train'] = refer_list_path
    if visual_prompt:
        # visual prompt embeddings extracted only from the visual examples, whatever split Ultralytics reads
        cfg['val'] = refer_list_path
        cfg['test'] = refer_list_path

    refer_yaml_path = os.path.join(folder, "refer.yaml")
    with open(refer_yaml_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    return refer_yaml_path
