# ------------- #
# K-FOLD SPLITS #
# ------------- #
# K-fold splits of each dataset: folds averaged by the script_test_complete modes
K_FOLD_SPLITS = {
    'HMCHH-TCT': ["{}-fold".format(fold) for fold in range(1, 6)],
    'CRIC': ['1-fold-abnormal', '2-fold-abnormal'],
}

# datasets whose K-fold splits share the same test set (the folds differ only in train/validation)
#   - HMCHH-TCT: same 1111 test images in the 5 folds
SHARED_TEST_SET = ['HMCHH-TCT']


def is_shared_test_set(dataset: str,
                       split: str) -> bool:
    """
    Test set shared by the K-fold splits of the dataset: a test that does not use train/validation
    (e.g. zero-shot text) gives the same result in every fold

    :param dataset: dataset name
    :param split: split
    :return: True if the split is a K-fold split of a dataset with the test set shared by the folds
    """
    return dataset in SHARED_TEST_SET and split in K_FOLD_SPLITS[dataset]


def get_k_fold_splits(dataset: str) -> list[str]:
    """
    K-fold splits of the dataset

    :param dataset: dataset name
    :return: list of the K-fold splits
    """

    if dataset not in K_FOLD_SPLITS:
        raise ValueError("K-fold splits not defined for dataset '{}' (defined: {}). File: {}".format(dataset, list(K_FOLD_SPLITS), __file__))

    return K_FOLD_SPLITS[dataset]
