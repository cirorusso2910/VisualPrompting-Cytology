from pandas import read_csv


def read_split(path_split: str) -> dict[str, str]:
    """
    Read a dataset split (CSV file: INDEX, FILENAME, SPLIT)

    :param path_split: path to the split CSV file
    :return: {filename without extension: train | validation | test}
    """

    images_split = read_csv(filepath_or_buffer=path_split, usecols=["FILENAME", "SPLIT"], dtype=str)

    return dict(zip(images_split["FILENAME"], images_split["SPLIT"]))
