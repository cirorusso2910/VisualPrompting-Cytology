import numpy as np
from ultralytics.data import build_dataloader
from ultralytics.models.yolo.yoloe import YOLOEVPTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import torch_distributed_zero_first


class YOLOEVPTrainerDropLast(YOLOEVPTrainer):
    """
    YOLOEVPTrainer that drops the last incomplete train batch.

    The visual prompts are built from the boxes of the batch: a last batch with a single image whose boxes
    are all removed by the augmentation has 0 classes (nc = 0) and breaks the YOLOE head reshape.
    Based on ultralytics 8.4.155 DetectionTrainer.get_dataloader (only drop_last changes).
    """

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        """
        Construct the dataloader, dropping the last incomplete batch in train mode.

        :param dataset_path: path to the dataset
        :param batch_size: number of images per batch
        :param rank: process rank for distributed training
        :param mode: 'train' or 'val'
        :return: dataloader
        """

        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        with torch_distributed_zero_first(rank):  # init dataset *.cache only once if DDP
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        if getattr(dataset, "rect", False) and shuffle and not np.all(dataset.batch_shapes == dataset.batch_shapes[0]):
            LOGGER.warning("'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
            shuffle = False
        return build_dataloader(
            dataset,
            batch=batch_size,
            workers=self.args.workers if mode == "train" else self.args.workers * 2,
            shuffle=shuffle,
            rank=rank,
            drop_last=mode == "train",
            device=self.device,
        )
