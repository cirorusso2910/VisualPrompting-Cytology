import os
from typing import Any, Dict, Optional

import torch

from net.data.utility.get_image_shape import get_image_shape
from net.evaluation.AR_COCO import AR_COCO


def test_ultralytics(dataset_name: str,
                     model: Any,
                     path: dict,
                     device: torch.device,
                     batch: Optional[int] = None,
                     **val_kwargs: Any) -> Dict[str, float]:

    """
    Test function on best trained model with Ultralytics validation (box annotations, IoU-based)

    :param dataset_name: dataset name
    :param model: model
    :param path: path (Ultralytics test folder where predictions.json is saved: path['ultralytics']['folders']['test'])
    :param device: device
    :param batch: test batch size (None = Ultralytics default)
    :param val_kwargs: additional Ultralytics validation arguments (e.g. YOLOE visual prompt: load_vp=True, refer_data=<yaml>)
    :return: Ultralytics metrics dictionary (AP50, AP75, AP50-95, AR50-95, precision, recall, F1)
    """

    # image shape (H x W)
    image_shape = get_image_shape(dataset_name=dataset_name)
    height, width = image_shape

    # test batch size (only if set: otherwise Ultralytics default)
    if batch is not None:
        val_kwargs['batch'] = batch

    # Ultralytics validation on test split
    results = model.val(data=path['dataset_yaml'],
                        split='test',
                        imgsz=(height, width),
                        conf=0.001,
                        iou=0.6,
                        device=str(device),
                        save_json=True,
                        project=os.path.dirname(path['ultralytics']['folders']['test']),
                        name=os.path.basename(path['ultralytics']['folders']['test']),
                        exist_ok=True,
                        **val_kwargs)

    # precision and recall (mean over classes, at the confidence that maximizes F1)
    precision = float(results.box.mp)
    recall = float(results.box.mr)

    # F1 (harmonic mean of precision and recall)
    f1 = 2 * precision * recall / (precision + recall + 1e-16)

    # metrics
    metrics = {
        'AP50': float(results.box.map50),
        'AP75': float(results.box.map75),
        'AP50-95': float(results.box.map),
        'AR50-95': AR_COCO(predictions_path=os.path.join(path['ultralytics']['folders']['test'], 'predictions.json'),
                           images_dir=path['dataset_yaml_path']['test'],
                           image_shape=image_shape),
        'precision': precision,
        'recall': recall,
        'F1': f1
    }

    return metrics
