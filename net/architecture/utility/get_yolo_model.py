import os


def get_yolo_model(yolo_version: str,
                   weights_path: str) -> str:
    """
    Get YOLO26 pretrained weights according to version

    :param yolo_version: YOLO version (v26n, v26s, v26m, v26l, v26x)
    :param weights_path: weights folder
    :return: YOLO weights path (official filename, e.g. yolo26l.pt: downloaded by Ultralytics if missing)
    """

    return os.path.join(weights_path, 'yolo{}.pt'.format(yolo_version.removeprefix('v')))
