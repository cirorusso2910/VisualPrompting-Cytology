import csv
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from net.data.utility.visual_examples import select_visual_examples, write_refer_yaml
from net.inference.test.test_ultralytics.test_ultralytics import test_ultralytics
from net.metrics.utility.my_round_value import my_round_value
from net.metrics.utility.timer import timer

# metrics of the Ultralytics test (keys of test_ultralytics) and CSV header
METRICS = ['AP50', 'AP75', 'AP50-95', 'AR50-95', 'precision', 'recall', 'F1']
METRICS_HEADER = ["AP50", "AP75", "AP50-95", "AR50-95", "PRECISION", "RECALL", "F1"]


def test_ultralytics_visual_seeds(dataset_name: str,
                                  model: Any,
                                  path: dict,
                                  device: torch.device,
                                  batch: Optional[int],
                                  num_visual_examples: Optional[int],
                                  seed: int,
                                  num_seed: int) -> Tuple[Dict[str, float], float]:
    """
    Ultralytics test with visual prompts repeated for num_seed random selections of the visual examples

        - seeds: seed+1, ..., seed+num_seed-1 and seed as last one, so that the files of the test folder overwritten by each
          test (predictions.json, confusion matrix, refer-train.txt) and the output images are the ones of seed
        - metrics-test-ultralytics-seeds (num_seed > 1): metrics of each seed + mean and std over the seeds
        - num_seed = 1: single test with seed (same as before, no seeds CSV)

    :param dataset_name: dataset name
    :param model: model
    :param path: path
    :param device: device
    :param batch: test batch size (None = Ultralytics default)
    :param num_visual_examples: number of visual examples (None = all train images)
    :param seed: first seed
    :param num_seed: number of seeds (random selections of the visual examples)
    :return: metrics (mean over the seeds), test time (sum over the seeds, seconds)
    """

    # seeds: seed as last one
    seeds = [seed + k for k in range(1, num_seed)] + [seed]

    # more seeds only with a subset of the train images (all train images: same selection for each seed)
    if num_seed > 1:
        num_train_images = len(select_visual_examples(train_images_dir=path['dataset_yaml_path']['train'],
                                                      num_visual_examples=None,
                                                      seed=seed))
        if num_visual_examples is None or num_visual_examples >= num_train_images:
            raise ValueError("--test_num_seed={} requires a number of visual examples lower than the train images ({}), got {}: "
                             "with all the train images the selection is the same for each seed. File: {}".format(
                              num_seed, num_train_images, 'all' if num_visual_examples is None else num_visual_examples, __file__))

    # metrics-test-ultralytics-seeds path
    metrics_seeds_path = metrics_seeds_csv_path(metrics_path=path['ultralytics']['metrics']['test'])

    metrics_seeds = []
    times_seeds = []
    for i, seed_k in enumerate(seeds):

        print("\n-----------------"
              "\nSEED {} ({}/{})".format(seed_k, i + 1, num_seed) +
              "\n-----------------")

        # visual examples: random train images (reproducible with seed), all train images if num_visual_examples is None
        visual_examples = select_visual_examples(train_images_dir=path['dataset_yaml_path']['train'],
                                                 num_visual_examples=num_visual_examples,
                                                 seed=seed_k)
        print("Visual examples: {} train images".format(len(visual_examples)))

        # reference dataset yaml (train split = visual examples) used by Ultralytics to extract the visual embeddings
        refer_data = write_refer_yaml(dataset_yaml_path=path['dataset_yaml'],
                                      image_paths=visual_examples,
                                      folder=path['ultralytics']['folders']['test'],
                                      visual_prompt=True)

        # visual prompts: Ultralytics extracts the visual embeddings (VPE) from the refer_data train images
        time_test_start = time.time()
        metrics = test_ultralytics(dataset_name=dataset_name,
                                   model=model,
                                   path=path,
                                   device=device,
                                   batch=batch,
                                   load_vp=True,
                                   refer_data=refer_data)
        times_seeds.append(time.time() - time_test_start)
        metrics_seeds.append(metrics)

        # metrics-test-ultralytics-seeds.csv (rewritten after each seed: the completed seeds are kept if the test stops)
        if num_seed > 1:
            print("Seed {}: AP50 {:.3f}, F1 {:.3f}".format(seed_k, metrics['AP50'], metrics['F1']))
            metrics_seeds_csv(metrics_path=metrics_seeds_path,
                              seeds=seeds[:i + 1],
                              metrics_seeds=metrics_seeds,
                              times_seeds=times_seeds,
                              complete=(i + 1 == num_seed))

    # mean over the seeds
    metrics_mean = {metric: float(np.mean([m[metric] for m in metrics_seeds])) for metric in METRICS}

    return metrics_mean, float(sum(times_seeds))


def metrics_seeds_csv_path(metrics_path: str) -> str:
    """
    Path of metrics-test-ultralytics-seeds (same folder and experiment-ID of metrics-test-ultralytics)

    :param metrics_path: metrics-test-ultralytics path
    :return: metrics-test-ultralytics-seeds path
    """
    folder, filename = os.path.split(metrics_path)
    if not filename.startswith("metrics-test-ultralytics"):
        raise ValueError("Unexpected metrics filename: {}. File: {}".format(filename, __file__))

    return os.path.join(folder, filename.replace("metrics-test-ultralytics", "metrics-test-ultralytics-seeds", 1))


def metrics_seeds_csv(metrics_path: str,
                      seeds: list,
                      metrics_seeds: list,
                      times_seeds: list,
                      complete: bool) -> None:
    """
    Save the metrics of each seed (+ mean and std over the seeds when complete) to CSV

    :param metrics_path: metrics-test-ultralytics-seeds path
    :param seeds: seeds tested
    :param metrics_seeds: metrics of each seed
    :param times_seeds: test time of each seed (seconds)
    :param complete: all seeds tested (write mean and std)
    """

    def time_str(seconds: float) -> str:
        t = timer(time_elapsed=seconds)
        return "{} h {} m {} s".format(t['hours'], t['minutes'], t['seconds'])

    with open(metrics_path, 'w') as file:
        writer = csv.writer(file)
        writer.writerow(["SEED"] + METRICS_HEADER + ["TIME TEST"])

        # each seed (sorted by seed)
        for seed_k, metrics, time_k in sorted(zip(seeds, metrics_seeds, times_seeds), key=lambda x: x[0]):
            writer.writerow([seed_k] + [my_round_value(value=metrics[metric], digits=3) for metric in METRICS] + [time_str(time_k)])

        # mean and std (sample std) over the seeds
        if complete:
            values = np.array([[metrics[metric] for metric in METRICS] for metrics in metrics_seeds])
            writer.writerow(["mean"] + [my_round_value(value=float(v), digits=3) for v in values.mean(axis=0)] + [time_str(sum(times_seeds))])
            writer.writerow(["std"] + [my_round_value(value=float(v), digits=3) for v in values.std(axis=0, ddof=1)] + [""])
