import os
from typing import Dict, List, Tuple

from tqdm import tqdm


def write_ultralytics_dataset(dataset_path: str,
                              split: Dict[str, str],
                              images: Dict[str, str],
                              boxes: Dict[str, List[Tuple[float, float, float, float]]]) -> None:
    """
    Write a dataset split in the Ultralytics detection format (single class)

        - images/{train, validation, test}: symbolic links to the images (the images are not duplicated for each fold)
        - labels/{train, validation, test}: one txt file for each image, a line '0 x_center y_center width height' (normalized)
          for each box (empty file: image without boxes)

    :param dataset_path: folder of the split (e.g. datasets/HMCHH-TCT/1-fold)
    :param split: {filename without extension: train | validation | test}
    :param images: {filename without extension: image path}
    :param boxes: {filename without extension: normalized boxes (x_center, y_center, width, height)}
    """

    # check before writing
    missing = [filename for filename in split if filename not in images]
    if len(missing) > 0:
        raise FileNotFoundError("{} images of the split not found (e.g. {}). File: {}".format(len(missing), ", ".join(missing[:5]), __file__))

    for subset in sorted(set(split.values())):
        os.makedirs(os.path.join(dataset_path, "images", subset), exist_ok=True)
        os.makedirs(os.path.join(dataset_path, "labels", subset), exist_ok=True)

    num_images = {subset: 0 for subset in set(split.values())}
    num_boxes = {subset: 0 for subset in set(split.values())}

    for filename, subset in tqdm(split.items(), desc=dataset_path):

        # image
        image_path = os.path.abspath(images[filename])
        link_path = os.path.join(dataset_path, "images", subset, filename + os.path.splitext(image_path)[1])
        if os.path.islink(link_path):
            os.remove(link_path)
        os.symlink(image_path, link_path)

        # labels
        with open(os.path.join(dataset_path, "labels", subset, filename + ".txt"), "w") as f:
            f.write("\n".join("0 {} {} {} {}".format(*box) for box in boxes[filename]))

        num_images[subset] += 1
        num_boxes[subset] += len(boxes[filename])

    for subset in ['train', 'validation', 'test']:
        print("{}: {} images, {} annotations".format(subset, num_images[subset], num_boxes[subset]))
