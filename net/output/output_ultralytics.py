import json
import os
from collections import defaultdict

import cv2
import natsort
import numpy as np

from net.output.colors import AQUA, GREEN, YELLOW


def output_ultralytics(num_images: int,
                       test_images_dir: str,
                       predictions_path: str,
                       output_path: str,
                       suffix: str,
                       score_threshold: float = 0.05,
                       iou_threshold: float = 0.5) -> None:
    """
    Save the first test images with annotations and predictions.

    Annotations (ground truth boxes, read from the Ultralytics YOLO label files) are drawn in yellow.
    Predictions are drawn as boxes (predicted size): true positives (IoU >= iou_threshold with a not already matched annotation) in green, false positives in cyan.

    Predictions are read from predictions.json (COCO format) saved by Ultralytics validation:
        - image_id: filename without extension
        - bbox: [x top-left, y top-left, width, height] in pixels
        - score: confidence score

    :param num_images: number of images to save
    :param test_images_dir: test images directory (labels directory: same path with 'images' replaced by 'labels')
    :param predictions_path: predictions.json path
    :param output_path: output path
    :param suffix: filename suffix
    :param score_threshold: only predictions with score >= score_threshold are drawn
    :param iou_threshold: IoU threshold to match a prediction with an annotation (true positive), as in Ultralytics validation
    """

    # read predictions.json
    with open(predictions_path, 'r') as file:
        predictions_list = json.load(file)

    # group predictions by image filename
    predictions_by_image = defaultdict(list)
    for prediction in predictions_list:
        if prediction['score'] >= score_threshold:
            predictions_by_image[str(prediction['image_id'])].append(prediction)

    # Ultralytics labels directory (images/test -> labels/test)
    labels_dir = test_images_dir.replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep)
    if labels_dir == test_images_dir:
        raise ValueError("Cannot derive the labels directory from '{}' (expected an 'images' folder). File: {}".format(test_images_dir, __file__))

    # first test images (natural sorted)
    filenames = natsort.natsorted(os.listdir(test_images_dir))[:num_images]

    # for each image
    for idx, filename in enumerate(filenames):

        image_filename = os.path.splitext(filename)[0]
        image = cv2.imread(os.path.join(test_images_dir, filename))  # HxWxC BGR uint8
        image_height, image_width = image.shape[:2]

        # ---------------- #
        # DRAW ANNOTATIONS #
        # ---------------- #
        # ground truth boxes: YOLO format (class, x center, y center, width, height) normalized
        label_path = os.path.join(labels_dir, image_filename + ".txt")
        annotation_boxes = np.loadtxt(label_path, ndmin=2) if os.path.isfile(label_path) and os.path.getsize(label_path) > 0 else np.empty((0, 5))

        # annotation boxes in pixels (x1, y1, x2, y2)
        annotation_xyxy = np.stack([(annotation_boxes[:, 1] - annotation_boxes[:, 3] / 2) * image_width,
                                    (annotation_boxes[:, 2] - annotation_boxes[:, 4] / 2) * image_height,
                                    (annotation_boxes[:, 1] + annotation_boxes[:, 3] / 2) * image_width,
                                    (annotation_boxes[:, 2] + annotation_boxes[:, 4] / 2) * image_height], axis=1)

        for box in annotation_xyxy:
            draw_box(image=image, box=box, color=YELLOW)

        # ---------------- #
        # DRAW PREDICTIONS #
        # ---------------- #
        image_predictions = predictions_by_image[image_filename]

        # true positive flag for each prediction
        is_TP = match_predictions_IoU(prediction_boxes=[prediction['bbox'] for prediction in image_predictions],
                                      annotation_xyxy=annotation_xyxy,
                                      iou_threshold=iou_threshold)

        for prediction, TP in zip(image_predictions, is_TP):
            x, y, w, h = prediction['bbox']
            draw_box(image=image, box=(x, y, x + w, y + h), color=GREEN if TP else AQUA)

        cv2.imwrite(os.path.join(output_path, image_filename + suffix + ".png"), image)
        print("Image {}/{}: {} saved".format(idx + 1, len(filenames), image_filename))


def draw_box(image: np.ndarray,
             box: np.ndarray,
             color: tuple[int, int, int],
             thickness: int = 10) -> None:
    """
    Draw a box on the image

    :param image: image (modified)
    :param box: box [x1, y1, x2, y2] in pixels
    :param color: BGR color
    :param thickness: line thickness
    """
    x1, y1, x2, y2 = [int(round(float(value))) for value in box]
    cv2.rectangle(image, pt1=(x1, y1), pt2=(x2, y2), color=color, thickness=thickness)


def match_predictions_IoU(prediction_boxes: list,
                          annotation_xyxy: np.ndarray,
                          iou_threshold: float) -> list:
    """
    Match predictions with annotations by IoU (same one-to-one matching of Ultralytics validation):
    candidate pairs with IoU >= iou_threshold are taken by decreasing IoU, each prediction and each annotation is used at most once.

    :param prediction_boxes: predictions boxes [x top-left, y top-left, width, height] in pixels
    :param annotation_xyxy: annotation boxes (N x 4) [x1, y1, x2, y2] in pixels
    :param iou_threshold: IoU threshold
    :return: list of booleans, True if the prediction is a true positive
    """

    is_TP = [False] * len(prediction_boxes)
    if len(prediction_boxes) == 0 or len(annotation_xyxy) == 0:
        return is_TP

    boxes = np.array(prediction_boxes, dtype=float)
    pred_xyxy = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]], axis=1)

    # IoU matrix (predictions x annotations)
    inter_w = np.clip(np.minimum(pred_xyxy[:, None, 2], annotation_xyxy[None, :, 2]) - np.maximum(pred_xyxy[:, None, 0], annotation_xyxy[None, :, 0]), 0, None)
    inter_h = np.clip(np.minimum(pred_xyxy[:, None, 3], annotation_xyxy[None, :, 3]) - np.maximum(pred_xyxy[:, None, 1], annotation_xyxy[None, :, 1]), 0, None)
    inter = inter_w * inter_h
    area_pred = (pred_xyxy[:, 2] - pred_xyxy[:, 0]) * (pred_xyxy[:, 3] - pred_xyxy[:, 1])
    area_ann = (annotation_xyxy[:, 2] - annotation_xyxy[:, 0]) * (annotation_xyxy[:, 3] - annotation_xyxy[:, 1])
    iou = inter / (area_pred[:, None] + area_ann[None, :] - inter + 1e-9)

    # candidate pairs by decreasing IoU
    pred_idx, ann_idx = np.nonzero(iou >= iou_threshold)
    order = np.argsort(-iou[pred_idx, ann_idx])
    used_pred, used_ann = set(), set()
    for k in order:
        i, j = int(pred_idx[k]), int(ann_idx[k])
        if i not in used_pred and j not in used_ann:
            used_pred.add(i)
            used_ann.add(j)
            is_TP[i] = True

    return is_TP
