import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# ------------------------ #
# ERROR ANALYSIS (1 CLASS) #
# ------------------------ #
# Decomposition of the errors of an Ultralytics test (predictions.json) with a single class (abnormal cell):
#
#   - conf: confidence threshold of the max F1 (IoU 0.5); TP/FP/FN are counted on the predictions with score >= conf
#   - matching: greedy per image in score order (COCO): a prediction is TP if IoU >= 0.5 with a GT not yet matched
#
#   FP (predictions >= conf not matched):
#       FP_DUPLICATE     IoU >= 0.5 with a GT already matched by a prediction with higher score
#       FP_LOCALIZATION  0.1 <= max IoU with the GT < 0.5 (box on a cell, wrong extent/position)
#       FP_BACKGROUND    max IoU with the GT < 0.1 (no abnormal cell)
#
#   FN (GT not matched), in this order:
#       FN_LOCALIZATION  a prediction >= conf with 0.1 <= IoU < 0.5 (cell found, box not accurate enough)
#       FN_LOW_SCORE     a prediction < conf with IoU >= 0.5 (cell found, score below the threshold)
#       FN_MISSED        no prediction (cell not found)
#
#   GT size: sqrt(area) of the GT box, small/medium/large = terciles of the GT of the test set
#            (not computed with GT boxes of fixed size, e.g. CRIC: boxes built around the nucleus points)
#   GT border: GT box within BORDER pixels of the image border

IOU_TP = 0.5
IOU_LOCALIZATION = 0.1
BORDER = 2  # pixels

FP_TYPES = ['FP_DUPLICATE', 'FP_LOCALIZATION', 'FP_BACKGROUND']
FN_TYPES = ['FN_LOCALIZATION', 'FN_LOW_SCORE', 'FN_MISSED']
SIZES = ['SMALL', 'MEDIUM', 'LARGE']


def load_ground_truth(test_images_dir: str) -> Dict[str, dict]:
    """
    Ground truth of the test set (YOLO labels: class x_center y_center width height, normalized)

    :param test_images_dir: test images directory (labels in the same path with 'labels' instead of 'images')
    :return: {image_id: {'boxes': (N, 4) xyxy pixels, 'width': W, 'height': H}}
    """
    labels_dir = os.path.join(os.path.dirname(os.path.dirname(test_images_dir)), 'labels', os.path.basename(test_images_dir))
    if not os.path.isdir(labels_dir):
        raise FileNotFoundError("Labels directory not found: {}. File: {}".format(labels_dir, __file__))

    ground_truth = {}
    for filename in sorted(os.listdir(test_images_dir)):
        image_id, _ = os.path.splitext(filename)
        with Image.open(os.path.join(test_images_dir, filename)) as image:
            width, height = image.size

        boxes = np.zeros((0, 4))
        label_path = os.path.join(labels_dir, image_id + '.txt')
        labels = np.zeros((0, 5))
        if os.path.isfile(label_path):
            with open(label_path) as file:
                lines = [line.split() for line in file if line.strip()]
            if lines:
                labels = np.array(lines, dtype=float).reshape(-1, 5)
        if len(labels) > 0:
            xc, yc, w, h = labels[:, 1] * width, labels[:, 2] * height, labels[:, 3] * width, labels[:, 4] * height
            boxes = np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], axis=1)

        ground_truth[image_id] = {'boxes': boxes, 'width': width, 'height': height}

    return ground_truth


def load_predictions(predictions_path: str,
                     image_ids: List[str]) -> Dict[str, dict]:
    """
    Predictions of the Ultralytics test (COCO json: bbox = x, y, width, height in pixels)

    :param predictions_path: predictions.json path
    :param image_ids: test images
    :return: {image_id: {'boxes': (M, 4) xyxy pixels, 'scores': (M,)}} sorted by score (descending)
    """
    with open(predictions_path) as file:
        predictions_json = json.load(file)

    predictions = {image_id: {'boxes': [], 'scores': []} for image_id in image_ids}
    for prediction in predictions_json:
        image_id = str(prediction['image_id'])
        if image_id not in predictions:
            raise ValueError("Prediction on an image not in the test set: {}. File: {}".format(image_id, __file__))
        x, y, w, h = prediction['bbox']
        predictions[image_id]['boxes'].append([x, y, x + w, y + h])
        predictions[image_id]['scores'].append(prediction['score'])

    for image_id, prediction in predictions.items():
        boxes = np.array(prediction['boxes']).reshape(-1, 4)
        scores = np.array(prediction['scores'])
        order = np.argsort(-scores, kind='stable')
        predictions[image_id] = {'boxes': boxes[order], 'scores': scores[order]}

    return predictions


def box_iou(boxes1: np.ndarray,
            boxes2: np.ndarray) -> np.ndarray:
    """
    IoU between two sets of boxes (xyxy)

    :return: (N, M) IoU matrix
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    return intersection / (area1[:, None] + area2[None, :] - intersection + 1e-9)


def match_image(gt_boxes: np.ndarray,
                pred_boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Greedy matching (predictions in score order) at IoU >= IOU_TP: independent from the confidence threshold
    (the predictions >= conf are the first ones in score order)

    :return: IoU matrix (M predictions x N GT), index of the matched GT for each prediction (-1 = not matched),
             IoU of the match
    """
    iou = box_iou(pred_boxes, gt_boxes)
    matched_gt = np.full(len(pred_boxes), -1)
    matched_iou = np.zeros(len(pred_boxes))
    gt_taken = np.zeros(len(gt_boxes), dtype=bool)
    for p in range(len(pred_boxes)):
        if len(gt_boxes) == 0:
            break
        candidates = np.where(~gt_taken & (iou[p] >= IOU_TP))[0]
        if len(candidates) > 0:
            g = candidates[np.argmax(iou[p, candidates])]
            gt_taken[g] = True
            matched_gt[p] = g
            matched_iou[p] = iou[p, g]
    return iou, matched_gt, matched_iou


def best_f1_conf(matches: Dict[str, dict],
                 num_gt: int) -> float:
    """
    Confidence threshold of the max F1 (IoU 0.5)

    :param matches: matching of each image
    :param num_gt: number of GT
    :return: conf
    """
    scores = np.concatenate([m['scores'] for m in matches.values()])
    is_tp = np.concatenate([m['matched_gt'] >= 0 for m in matches.values()])
    if len(scores) == 0:
        return 1.0
    order = np.argsort(-scores, kind='stable')
    scores, is_tp = scores[order], is_tp[order]
    tp = np.cumsum(is_tp)
    fp = np.cumsum(~is_tp)
    precision = tp / (tp + fp)
    recall = tp / max(num_gt, 1)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    # threshold = score of the last prediction kept (same score: keep all)
    best = int(np.argmax(f1))
    return float(scores[best])


def error_analysis(ground_truth: Dict[str, dict],
                   predictions: Dict[str, dict]) -> Tuple[dict, pd.DataFrame]:
    """
    Error analysis of an Ultralytics test

    :param ground_truth: ground truth (load_ground_truth)
    :param predictions: predictions (load_predictions)
    :return: summary (dict), per-image errors (DataFrame)
    """
    # matching
    matches = {}
    for image_id, gt in ground_truth.items():
        pred = predictions[image_id]
        iou, matched_gt, matched_iou = match_image(gt_boxes=gt['boxes'], pred_boxes=pred['boxes'])
        matches[image_id] = {'iou': iou, 'matched_gt': matched_gt, 'matched_iou': matched_iou, 'scores': pred['scores']}

    num_gt = int(sum(len(gt['boxes']) for gt in ground_truth.values()))
    conf = best_f1_conf(matches=matches, num_gt=num_gt)

    # GT size terciles (sqrt area, pixels)
    gt_sizes_all = np.concatenate([np.sqrt((g['boxes'][:, 2] - g['boxes'][:, 0]) * (g['boxes'][:, 3] - g['boxes'][:, 1]))
                                   for g in ground_truth.values()]) if num_gt > 0 else np.zeros(0)
    terciles = np.quantile(gt_sizes_all, [1 / 3, 2 / 3]) if num_gt > 0 else np.array([0.0, 0.0])
    # GT boxes of fixed size (e.g. CRIC: boxes built around the nucleus points): no size analysis
    fixed_size = num_gt == 0 or np.ptp(gt_sizes_all) < 0.01 * np.mean(gt_sizes_all)

    counts = {key: 0 for key in ['TP'] + FP_TYPES + FN_TYPES}
    size_gt = {size: 0 for size in SIZES}
    size_tp = {size: 0 for size in SIZES}
    border_gt, border_tp = 0, 0
    tp_ious = []
    num_pred = 0
    rows = []

    for image_id, gt in ground_truth.items():
        m = matches[image_id]
        keep = m['scores'] >= conf
        iou = m['iou']
        image_counts = {key: 0 for key in ['TP'] + FP_TYPES + FN_TYPES}

        # predictions >= conf
        num_pred += int(keep.sum())
        for p in np.where(keep)[0]:
            if m['matched_gt'][p] >= 0:
                image_counts['TP'] += 1
                tp_ious.append(m['matched_iou'][p])
                continue
            max_iou = iou[p].max() if iou.shape[1] > 0 else 0.0
            if max_iou >= IOU_TP:
                image_counts['FP_DUPLICATE'] += 1
            elif max_iou >= IOU_LOCALIZATION:
                image_counts['FP_LOCALIZATION'] += 1
            else:
                image_counts['FP_BACKGROUND'] += 1

        # GT
        gt_matched = np.zeros(len(gt['boxes']), dtype=bool)
        gt_matched[m['matched_gt'][keep & (m['matched_gt'] >= 0)]] = True
        for g, box in enumerate(gt['boxes']):
            size = np.sqrt((box[2] - box[0]) * (box[3] - box[1]))
            size_bin = SIZES[int(np.searchsorted(terciles, size, side='right'))]
            border = box[0] <= BORDER or box[1] <= BORDER or box[2] >= gt['width'] - BORDER or box[3] >= gt['height'] - BORDER
            size_gt[size_bin] += 1
            border_gt += int(border)
            if gt_matched[g]:
                size_tp[size_bin] += 1
                border_tp += int(border)
                continue
            iou_g = iou[:, g] if iou.shape[0] > 0 else np.zeros(0)
            if np.any(keep & (iou_g >= IOU_LOCALIZATION) & (iou_g < IOU_TP)):
                image_counts['FN_LOCALIZATION'] += 1
            elif np.any(~keep & (iou_g >= IOU_TP)):
                image_counts['FN_LOW_SCORE'] += 1
            else:
                image_counts['FN_MISSED'] += 1

        for key in counts:
            counts[key] += image_counts[key]
        rows.append({'IMAGE': image_id,
                     'GT': len(gt['boxes']),
                     **image_counts,
                     'FP': sum(image_counts[k] for k in FP_TYPES),
                     'FN': sum(image_counts[k] for k in FN_TYPES),
                     'ERRORS': sum(image_counts[k] for k in FP_TYPES + FN_TYPES)})

    tp = counts['TP']
    fp = sum(counts[k] for k in FP_TYPES)
    fn = sum(counts[k] for k in FN_TYPES)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(num_gt, 1)
    num_inner = num_gt - border_gt

    summary = {
        'CONF': conf,
        'IMAGES': len(ground_truth),
        'GT': num_gt,
        'PRED': num_pred,
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'PRECISION': precision,
        'RECALL': recall,
        'F1': 2 * precision * recall / max(precision + recall, 1e-9),
        **{k: counts[k] for k in FP_TYPES},
        **{k + '_%': counts[k] / max(fp, 1) for k in FP_TYPES},
        **{k: counts[k] for k in FN_TYPES},
        **{k + '_%': counts[k] / max(fn, 1) for k in FN_TYPES},
        'FP_PER_IMAGE': fp / max(len(ground_truth), 1),
        'TP_MEAN_IOU': float(np.mean(tp_ious)) if tp_ious else 0.0,
        'SIZE_TERCILE_1': np.nan if fixed_size else float(terciles[0]),
        'SIZE_TERCILE_2': np.nan if fixed_size else float(terciles[1]),
        **{'RECALL_' + s: np.nan if fixed_size else size_tp[s] / max(size_gt[s], 1) for s in SIZES},
        'GT_BORDER': border_gt,
        'RECALL_BORDER': border_tp / max(border_gt, 1),
        'RECALL_INNER': (tp - border_tp) / max(num_inner, 1),
    }

    images = pd.DataFrame(rows).sort_values(by=['ERRORS', 'IMAGE'], ascending=[False, True]).reset_index(drop=True)

    return summary, images
