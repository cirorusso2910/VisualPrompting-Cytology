import numpy as np

# image shape (H x W) used for the test of each dataset
IMAGE_SHAPE = {
    'HMCHH-TCT': (2048, 2048),
    'CRIC': (1024, 1376),  # images of 1020 x 1376 pixels: height rounded to a multiple of the model stride (32)
}


def get_image_shape(dataset_name: str) -> np.ndarray:
    """
    Get image shape (H x W) according to dataset

    :param dataset_name: dataset name
    :return: image shape
    """

    if dataset_name not in IMAGE_SHAPE:
        raise ValueError("Invalid dataset name '{}'. Expected one of [{}]. File: {}".format(dataset_name, ', '.join(IMAGE_SHAPE), __file__))

    return np.array(IMAGE_SHAPE[dataset_name])
