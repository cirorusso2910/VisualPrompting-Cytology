import os
import sys

import numpy as np
import pandas as pd

# project root in the import path (the script can be run from any folder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.initialization.initialization import initialization
from net.metrics.error_analysis.error_analysis_ultralytics import best_f1_conf, box_iou, load_ground_truth, load_predictions, match_image
from net.parameters.get_parameters import experiments_parser, get_experiment_parameters
from net.parameters.k_fold_splits import get_k_fold_splits

DATASET = 'HMCHH-TCT'

# configuration, test mode
CONFIGURATIONS = [('Full-VP', 'test_visual_full_ultralytics'),
                  ('YOLO26', 'test_ultralytics')]


def main():
    """
        | ----------------- |
        | OVERLAPPING CELLS |
        | ----------------- |

        Recall of Full-VP and YOLO26 on overlapping cells (annotation that overlaps another annotation of the same image)
        and on isolated cells, at the confidence threshold that maximizes the F1-score (IoU 0.5): mean and std over the folds

        LOOSE TP: true positives with IoU < 0.75

    """

    print("| ----------------- |\n"
          "| OVERLAPPING CELLS |\n"
          "| ----------------- |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    parameters = experiments_parser().parse_args()

    ground_truth = None
    rows = []
    for name, mode in CONFIGURATIONS:
        for split in get_k_fold_splits(dataset=DATASET):

            path = initialization(parameters=get_experiment_parameters(mode=mode, parameters=parameters, dataset=DATASET, split=split), read_only=True)

            # test set shared by the folds
            if ground_truth is None:
                ground_truth = load_ground_truth(test_images_dir=path['dataset_yaml_path']['test'])
                overlapping = np.concatenate([is_overlapping(boxes=gt['boxes']) for gt in ground_truth.values()])
                print("Overlapping annotations: {} of {} ({:.1%})\n".format(overlapping.sum(), len(overlapping), overlapping.mean()))

            predictions = load_predictions(predictions_path=path['ultralytics']['predictions']['test'], image_ids=list(ground_truth))

            matches = {}
            for image, gt in ground_truth.items():
                _, matched_gt, matched_iou = match_image(gt_boxes=gt['boxes'], pred_boxes=predictions[image]['boxes'])
                matches[image] = {'matched_gt': matched_gt, 'matched_iou': matched_iou, 'scores': predictions[image]['scores']}
            conf = best_f1_conf(matches=matches, num_gt=len(overlapping))

            # IoU of each annotation with its true positive (0: not detected)
            detected_iou = []
            for image, gt in ground_truth.items():
                iou = np.zeros(len(gt['boxes']))
                keep = (matches[image]['scores'] >= conf) & (matches[image]['matched_gt'] >= 0)
                iou[matches[image]['matched_gt'][keep]] = matches[image]['matched_iou'][keep]
                detected_iou.append(iou)
            detected_iou = np.concatenate(detected_iou)
            detected = detected_iou > 0

            rows.append({'CONFIGURATION': name,
                         'RECALL OVERLAPPING (%)': 100 * detected[overlapping].mean(),
                         'RECALL ISOLATED (%)': 100 * detected[~overlapping].mean(),
                         'LOOSE TP (%)': 100 * (detected_iou[detected] < 0.75).mean()})

    print(pd.DataFrame(rows).groupby('CONFIGURATION').agg(['mean', 'std']).round(1).to_string())


def is_overlapping(boxes: np.ndarray) -> np.ndarray:
    """
    Boxes that overlap another box of the same image

    :param boxes: boxes (N x 4) [x1, y1, x2, y2]
    :return: N booleans
    """
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)

    iou = box_iou(boxes, boxes)
    np.fill_diagonal(iou, 0)

    return iou.max(axis=1) > 0


if __name__ == "__main__":
    main()
