import argparse
import os
import sys

from PIL import Image
from pandas import read_csv

# project root in the import path (the script can be run from any folder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.data.utility.read_split import read_split
from net.data.utility.write_ultralytics_dataset import write_ultralytics_dataset
from net.initialization.utility.get_default_folders import get_default_folders
from net.parameters.k_fold_splits import get_k_fold_splits

DATASET = 'CRIC'

# classes of the abnormal cells ('Negative for intraepithelial lesion' excluded)
ABNORMAL_CLASSES = ['ASC-H', 'ASC-US', 'HSIL', 'LSIL', 'SCC']


def main():
    """
        | ------------ |
        | PREPARE CRIC |
        | ------------ |

        Write the 2 folds of CRIC Cervix (abnormal cells only) in the Ultralytics format: datasets/CRIC/{1,2}-fold-abnormal

        Input:
            - --images_path: images, named as in the image_filename column of classifications.csv (<hash>.png), <image_id>.png or image_<image_id>.png
            - --classifications_path: classifications.csv of CRIC Cervix Cell Classification

        Same task of HMCHH-TCT-CellDet (only the abnormal cells are annotated):
            - class: 0 (abnormal cell) for every abnormal class (ASC-US, ASC-H, LSIL, HSIL, SCC)
            - box: CRIC provides only the nucleus centre, the box is a square of --box_size pixels around it
            - the same nucleus centre annotated twice is counted once
            - image without abnormal cells: empty label file (background image, counted for the false positives)

    """

    print("| ------------ |\n"
          "| PREPARE CRIC |\n"
          "| ------------ |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument('--images_path', type=str, required=True, help="images folder")
    parser.add_argument('--classifications_path', type=str, required=True, help="classifications.csv path")
    parser.add_argument('--box_size', type=int, default=50, help="box size in pixels (square box around the nucleus centre) (default: 50)")
    parser.add_argument('--where', type=str, default='home', help="folders: entry of net/initialization/config/default/default.yaml (default: home)")
    parameters = parser.parse_args()

    folders = get_default_folders(where=parameters.where)

    classifications = read_csv(parameters.classifications_path, usecols=["image_id", "image_filename", "bethesda_system", "nucleus_x", "nucleus_y"])

    images = {}
    boxes = {}
    for (image_id, image_filename), cells in classifications.groupby(["image_id", "image_filename"]):

        filename = "image_{}".format(image_id)

        # image
        candidates = [os.path.join(parameters.images_path, name) for name in [image_filename, "{}.png".format(image_id), "{}.png".format(filename)]]
        images_found = [path for path in candidates if os.path.isfile(path)]
        if len(images_found) == 0:
            raise FileNotFoundError("Image {} not found, tried: {}. File: {}".format(image_id, ", ".join(candidates), __file__))
        images[filename] = images_found[0]
        with Image.open(images[filename]) as image:
            width, height = image.size

        # abnormal cells (same nucleus centre annotated twice: counted once)
        abnormal = cells[cells["bethesda_system"].isin(ABNORMAL_CLASSES)].drop_duplicates(subset=["nucleus_x", "nucleus_y"])
        boxes[filename] = [(x / width, y / height, parameters.box_size / width, parameters.box_size / height)
                           for x, y in zip(abnormal["nucleus_x"].tolist(), abnormal["nucleus_y"].tolist())]

    # for each fold
    for fold in get_k_fold_splits(dataset=DATASET):
        write_ultralytics_dataset(dataset_path=os.path.join(folders['datasets'], DATASET, fold),
                                  split=read_split(path_split=os.path.join(folders['doc'], "split", DATASET, "split-{}.csv".format(fold))),
                                  images=images,
                                  boxes=boxes)


if __name__ == "__main__":
    main()
