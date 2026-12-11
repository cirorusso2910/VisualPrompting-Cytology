import os


def get_yoloe_model(yoloe_version: str,
                    architecture_path: str,
                    weights_path: str) -> tuple[str, str]:
    """
    Get YOLOE-26 architecture and pretrained weights according to version

    :param yoloe_version: YOLOE version (yoloe-26n, yoloe-26s, yoloe-26m, yoloe-26l, yoloe-26x)
    :param architecture_path: architecture folder
    :param weights_path: weights folder
    :return: YOLOE architecture path (detection head): Ultralytics reads the scale from the filename (yoloe-26l.yaml -> yoloe-26.yaml with scale 'l'),
             YOLOE weights path (the official pretrained weights are segmentation checkpoints: downloaded by Ultralytics if missing)
    """

    yoloe_model_path = os.path.join(architecture_path, '{}.yaml'.format(yoloe_version))
    yoloe_weights_path = os.path.join(weights_path, '{}-seg.pt'.format(yoloe_version))

    return yoloe_model_path, yoloe_weights_path
