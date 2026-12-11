import os
import sys

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

# project root in the import path (the script can be run from any folder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.inference.test.test_ultralytics.test_ultralytics_visual_seeds import metrics_seeds_csv_path
from net.initialization.initialization import initialization
from net.parameters.get_parameters import experiments_parser, get_experiment_parameters
from net.parameters.k_fold_splits import get_k_fold_splits

DATASET = 'HMCHH-TCT'
# number of reference images, number of random selections for each number
NUM_REFERENCE_IMAGES = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
NUM_SEED = 5
# mean number of train images of the folds (position of 'All' on the x axis)
NUM_TRAIN_IMAGES = 5540

# configuration, test mode, color
CONFIGURATIONS = [('Full-VP', 'test_visual_full_ultralytics', '#257de0'),
                  ('Neck-Head-VP', 'test_visual_neck_head_ultralytics', '#f47230'),
                  ('SAVPE-only', 'test_visual_ultralytics', '#00b894'),
                  ('Head-VP', 'test_visual_head_ultralytics', '#f2a600'),
                  ('Visual zero-shot', 'zeroshot_visual_ultralytics', '#666666')]


def main():
    """
        | ---------------------------- |
        | PLOT NUMBER REFERENCE IMAGES |
        | ---------------------------- |

        AP50 and F1 of the YOLOE-26 visual prompting configurations for different numbers of reference images:
        mean over the folds of the mean over the random selections of the reference images, band = mean over the folds
        of the std over the random selections

        Output: number-reference-images-AP50.pdf, number-reference-images-F1.pdf, number-reference-images.csv

    """

    print("| ---------------------------- |\n"
          "| PLOT NUMBER REFERENCE IMAGES |\n"
          "| ---------------------------- |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    parser = experiments_parser()
    parser.add_argument('--output_path', type=str, default='figures', help="output folder (default: figures)")
    parameters = parser.parse_args()
    os.makedirs(parameters.output_path, exist_ok=True)

    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.labelsize': 8.5, 'pdf.fonttype': 42, 'axes.linewidth': 0.6,
                         'axes.edgecolor': '#999999', 'xtick.color': '#444444', 'ytick.color': '#444444'})

    x = np.array(NUM_REFERENCE_IMAGES + [NUM_TRAIN_IMAGES], dtype=float)
    rows = []

    # one figure for each metric
    for metric, label in [('AP50', r'AP$_{50}$ (%)'), ('F1', 'F1-score (%)')]:

        fig, ax = plt.subplots(figsize=(3.2, 2.4))
        for name, mode, color in CONFIGURATIONS:
            mean, std = read_metrics(mode=mode, metric=metric, parameters=parameters)
            ax.fill_between(x[:-1], mean[:-1] - std[:-1], mean[:-1] + std[:-1], color=color, alpha=0.18, lw=0)
            ax.plot(x, mean, color=color, lw=1.4, marker='o', ms=3.6, mec='white', mew=0.4, label=name)
            rows += [{'METRIC': metric, 'CONFIGURATION': name, 'N': n, 'MEAN': round(m, 2), 'STD SEEDS': round(s, 2)}
                     for n, m, s in zip(NUM_REFERENCE_IMAGES + ['all'], mean, std)]

        ax.set_xscale('log')
        ax.set_xlim(0.8, 7500)
        ax.set_ylim(0, 50)
        ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, NUM_TRAIN_IMAGES]))
        ax.xaxis.set_major_formatter(FixedFormatter(['1', '10', '100', '1000', 'All']))
        ax.xaxis.set_minor_locator(FixedLocator([2, 5, 20, 50, 200, 500, 2000]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlabel('Number of reference images')
        ax.set_ylabel(label)
        ax.legend(loc='upper left', bbox_to_anchor=(0, 0.66), fontsize=6, frameon=False)
        fig.tight_layout(pad=0.3)
        fig.savefig(os.path.join(parameters.output_path, "number-reference-images-{}.pdf".format(metric)))
        plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(parameters.output_path, "number-reference-images.csv"), index=False)
    for metric in ['AP50', 'F1']:
        print("\n{} (%)".format(metric))
        print(table[table['METRIC'] == metric].pivot(index='CONFIGURATION', columns='N', values='MEAN')[NUM_REFERENCE_IMAGES + ['all']].to_string())


def read_metrics(mode: str,
                 metric: str,
                 parameters) -> tuple[np.ndarray, np.ndarray]:
    """
    Metric of a configuration for each number of reference images

    :param mode: test mode of the configuration
    :param metric: metric
    :param parameters: command line parameters
    :return: mean (%), std over the random selections (%), for each number of reference images and for all the train images
    """

    # zero-shot: the number of reference images is part of the experiment, otherwise it is a test option
    number = 'num_visual_examples' if mode.startswith('zeroshot') else 'test_num_visual_examples'

    mean, std = [], []
    for n in NUM_REFERENCE_IMAGES + [None]:

        mean_folds, std_folds = [], []
        for split in get_k_fold_splits(dataset=DATASET):

            options = {} if n is None else {number: n, 'test_num_seed': NUM_SEED}
            path = initialization(parameters=get_experiment_parameters(mode=mode, parameters=parameters, dataset=DATASET, split=split, **options),
                                  read_only=True)
            metrics_path = path['ultralytics']['metrics']['test']

            # all the train images: single test
            if n is None:
                mean_folds.append(float(pd.read_csv(metrics_path)[metric].iloc[0]))
                std_folds.append(0.0)
            # metrics of each random selection (the mean and std rows are not read)
            else:
                metrics = pd.read_csv(metrics_seeds_csv_path(metrics_path=metrics_path))
                metrics = metrics[metrics['SEED'].astype(str).str.isdigit()][metric].astype(float)
                if len(metrics) != NUM_SEED:
                    raise ValueError("Expected {} seeds, found {}: {}. File: {}".format(NUM_SEED, len(metrics), metrics_path, __file__))
                mean_folds.append(metrics.mean())
                std_folds.append(metrics.std(ddof=1))

        mean.append(100 * np.mean(mean_folds))
        std.append(100 * np.mean(std_folds))

    return np.array(mean), np.array(std)


if __name__ == "__main__":
    main()
