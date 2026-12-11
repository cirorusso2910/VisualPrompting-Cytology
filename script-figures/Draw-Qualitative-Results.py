import os
import sys

import cv2
import numpy as np

# project root in the import path (the script can be run from any folder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.initialization.initialization import initialization
from net.metrics.error_analysis.error_analysis_ultralytics import best_f1_conf, load_ground_truth, load_predictions, match_image
from net.output.colors import AQUA, GREEN, YELLOW
from net.output.output_ultralytics import draw_box
from net.parameters.get_parameters import experiments_parser, get_experiment_parameters

DATASET = 'HMCHH-TCT'
SPLIT = '1-fold'

# models of the figures: name, test mode
MODELS = [('visual-zero-shot', 'zeroshot_visual_ultralytics'),
          ('full-VP', 'test_visual_full_ultralytics'),
          ('yolo26', 'test_ultralytics')]

# qualitative results: whole images
IMAGES = ['1654bj005_0021', '1654bj005_0022', '1654bj005_0023', '1654bj005_0025', '1654bj005_0026']
IMAGE_SIZE = 853  # size of the saved images

# representative errors: enlarged regions (case, image, top-left corner of the region)
CASES = [('a-correct', '1775bj112_0207', (1011, 225)),
         ('b-localization', '1668bj019_0285', (1304, 0)),
         ('c-duplicate', '1748bj085_0293', (153, 1064)),
         ('d-missed', '1656bj007_0108', (55, 1163)),
         ('e-background', '1751bj088_0154', (485, 274)),
         ('f-yolo26-low-score', '1728bj068_0064', (351, 1328))]
CROP_SIZE = 720


def main():
    """
        | ------------------------ |
        | DRAW QUALITATIVE RESULTS |
        | ------------------------ |

        Annotations (yellow), true positives (green) and false positives (cyan) of the visual zero-shot, Full-VP and YOLO26
        models of the first fold, at the confidence threshold that maximizes the F1-score of each model (IoU 0.5)

        Output:
            - qualitative-results/<model>/<image>.png: whole test images
            - qualitative-errors/<case>-<model>.png: enlarged regions with representative errors

    """

    print("| ------------------------ |\n"
          "| DRAW QUALITATIVE RESULTS |\n"
          "| ------------------------ |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    parser = experiments_parser()
    parser.add_argument('--output_path', type=str, default='figures', help="output folder (default: figures)")
    parameters = parser.parse_args()

    paths = {name: initialization(parameters=get_experiment_parameters(mode=mode, parameters=parameters, dataset=DATASET, split=SPLIT), read_only=True)
             for name, mode in MODELS}
    test_images_dir = paths['yolo26']['dataset_yaml_path']['test']
    ground_truth = load_ground_truth(test_images_dir=test_images_dir)

    # boxes to draw: {name: {image: [(box, color)]}}
    boxes = {'annotations': {image: [(box, YELLOW) for box in gt['boxes']] for image, gt in ground_truth.items()}}
    for name, path in paths.items():

        predictions = load_predictions(predictions_path=path['ultralytics']['predictions']['test'],
                                       image_ids=list(ground_truth))
        matches = {image: {'scores': predictions[image]['scores'],
                           'matched_gt': match_image(gt_boxes=gt['boxes'], pred_boxes=predictions[image]['boxes'])[1]} for image, gt in ground_truth.items()}
        conf = best_f1_conf(matches=matches, num_gt=sum(len(gt['boxes']) for gt in ground_truth.values()))
        print("{}: confidence threshold {:.3f}".format(name, conf))

        # annotations, then predictions with score >= conf
        boxes[name] = {image: boxes['annotations'][image] + [(box, GREEN if matched_gt >= 0 else AQUA)
                                                             for box, score, matched_gt in zip(predictions[image]['boxes'], matches[image]['scores'], matches[image]['matched_gt'])
                                                             if score >= conf]
                       for image in ground_truth}

    for name in boxes:

        # whole images
        folder = os.path.join(parameters.output_path, "qualitative-results", name)
        os.makedirs(folder, exist_ok=True)
        for image in IMAGES:
            drawn = draw(test_images_dir=test_images_dir, image=image, boxes=boxes[name][image], thickness=10)
            cv2.imwrite(os.path.join(folder, "{}.png".format(image)), cv2.resize(drawn, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA))

        # enlarged regions
        folder = os.path.join(parameters.output_path, "qualitative-errors")
        os.makedirs(folder, exist_ok=True)
        for case, image, (x, y) in CASES:
            drawn = draw(test_images_dir=test_images_dir, image=image, boxes=boxes[name][image], thickness=8)
            cv2.imwrite(os.path.join(folder, "{}-{}.png".format(case, name)), drawn[y:y + CROP_SIZE, x:x + CROP_SIZE])

    print("Saved: {}".format(os.path.abspath(parameters.output_path)))


def draw(test_images_dir: str,
         image: str,
         boxes: list,
         thickness: int) -> np.ndarray:
    """
    Draw boxes on a test image

    :param test_images_dir: test images directory
    :param image: image filename without extension
    :param boxes: list of (box [x1, y1, x2, y2], color)
    :param thickness: line thickness
    :return: image with the boxes
    """
    drawn = cv2.imread(os.path.join(test_images_dir, image + ".png"))
    for box, color in boxes:
        draw_box(image=drawn, box=box, color=color, thickness=thickness)

    return drawn


if __name__ == "__main__":
    main()
