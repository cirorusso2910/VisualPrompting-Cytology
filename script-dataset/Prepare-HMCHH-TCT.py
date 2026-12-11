import argparse
import os
import sys

from pandas import concat, read_csv

# project root in the import path (the script can be run from any folder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.data.utility.get_image_shape import get_image_shape
from net.data.utility.read_split import read_split
from net.data.utility.write_ultralytics_dataset import write_ultralytics_dataset
from net.initialization.utility.get_default_folders import get_default_folders
from net.parameters.k_fold_splits import get_k_fold_splits

DATASET = 'HMCHH-TCT'


def main():
    """
        | ------------------------- |
        | PREPARE HMCHH-TCT-CELLDET |
        | ------------------------- |

        Write the 5 folds of HMCHH-TCT-CellDet in the Ultralytics format: datasets/HMCHH-TCT/{1..5}-fold

        Input:
            - --images_path: images of the dataset (Figshare, JPEGImages)
            - --csv_path: csvfiles folder of the repository of the dataset authors (https://github.com/zx333445/TCT_data):
              test.csv, fold{1..5}/train.csv, fold{1..5}/val.csv

        The partitions are the patient-level partitions of the dataset authors (doc/split/HMCHH-TCT).

    """

    print("| ------------------------- |\n"
          "| PREPARE HMCHH-TCT-CELLDET |\n"
          "| ------------------------- |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument('--images_path', type=str, required=True, help="images folder (JPEGImages)")
    parser.add_argument('--csv_path', type=str, required=True, help="csvfiles folder of the repository of the dataset authors")
    parser.add_argument('--where', type=str, default='home', help="folders: entry of net/initialization/config/default/default.yaml (default: home)")
    parameters = parser.parse_args()

    folders = get_default_folders(where=parameters.where)

    # image shape (H x W)
    height, width = [int(value) for value in get_image_shape(dataset_name=DATASET)]

    # images
    images = {os.path.splitext(filename)[0]: os.path.join(parameters.images_path, filename) for filename in os.listdir(parameters.images_path)}

    # annotations: train and validation of a fold + test = all the images
    annotations = concat([read_csv(os.path.join(parameters.csv_path, filename), usecols=["image_path", "annotation"])
                          for filename in [os.path.join("fold1", "train.csv"), os.path.join("fold1", "val.csv"), "test.csv"]])
    boxes = {}
    for image_path, annotation in zip(annotations["image_path"], annotations["annotation"]):
        filename = os.path.splitext(os.path.basename(image_path))[0]
        boxes[filename] = [normalize_box(box=box, height=height, width=width) for box in annotation.split(";")]

    # for each fold
    for fold in get_k_fold_splits(dataset=DATASET):
        write_ultralytics_dataset(dataset_path=os.path.join(folders['datasets'], DATASET, fold),
                                  split=read_split(path_split=os.path.join(folders['doc'], "split", DATASET, "split-{}.csv".format(fold))),
                                  images=images,
                                  boxes=boxes)


def normalize_box(box: str,
                  height: int,
                  width: int) -> tuple[float, float, float, float]:
    """
    Box in the Ultralytics format

    :param box: box of the dataset authors: 'class x y x y' (two opposite corners, in pixels)
    :param height: image height
    :param width: image width
    :return: normalized x center, y center, width, height
    """
    coordinates = [float(value) for value in box.split(" ")[1:]]
    x, y = coordinates[0::2], coordinates[1::2]
    x_min, x_max, y_min, y_max = min(x), max(x), min(y), max(y)

    return (x_min + x_max) / 2 / width, (y_min + y_max) / 2 / height, (x_max - x_min) / width, (y_max - y_min) / height


if __name__ == "__main__":
    main()
