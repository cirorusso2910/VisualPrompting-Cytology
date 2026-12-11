import argparse
import os
import sys

import cv2

# project root in the import path (the script can be run from any folder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.data.utility.read_dataset_yaml import get_dataset_yaml_path, read_dataset_yaml
from net.initialization.utility.get_default_folders import get_default_folders
from net.metrics.error_analysis.error_analysis_ultralytics import load_ground_truth
from net.output.colors import YELLOW
from net.output.output_ultralytics import draw_box
from net.parameters.parameters_choices import parameters_choices


def main():
    """
        | ---------------- |
        | DRAW ANNOTATIONS |
        | ---------------- |

        Draw the annotations (yellow) on the given test images of a dataset

        Output: annotations/<dataset>/<image>.png

    """

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument('images', type=str, nargs='+', help="test images (filename without extension, e.g. image_100)")
    parser.add_argument('--dataset', type=str, required=True, choices=parameters_choices['dataset'], help="dataset name")
    parser.add_argument('--split', type=str, required=True, help="dataset split")
    parser.add_argument('--thickness', type=int, default=10, help="line thickness (default: 10)")
    parser.add_argument('--where', type=str, default='home', help="folders: entry of net/initialization/config/default/default.yaml (default: home)")
    parser.add_argument('--output_path', type=str, default='figures', help="output folder (default: figures)")
    parameters = parser.parse_args()

    folders = get_default_folders(where=parameters.where)
    test_images_dir = read_dataset_yaml(dataset_yaml_path=get_dataset_yaml_path(doc_path=folders['doc'], dataset=parameters.dataset, split=parameters.split),
                                        datasets_path=folders['datasets'])['test']
    ground_truth = load_ground_truth(test_images_dir=test_images_dir)

    output_path = os.path.join(parameters.output_path, "annotations", parameters.dataset)
    os.makedirs(output_path, exist_ok=True)
    for name in parameters.images:
        if name not in ground_truth:
            raise ValueError("{} is not a test image of {} ({}). File: {}".format(name, parameters.dataset, parameters.split, __file__))
        image = cv2.imread(os.path.join(test_images_dir, name + ".png"))
        for box in ground_truth[name]['boxes']:
            draw_box(image=image, box=box, color=YELLOW, thickness=parameters.thickness)
        cv2.imwrite(os.path.join(output_path, name + ".png"), image)
        print("{}: {} annotations".format(name, len(ground_truth[name]['boxes'])))


if __name__ == "__main__":
    main()
