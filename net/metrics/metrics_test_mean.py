import csv

import pandas as pd

from net.metrics.utility.my_round_value import my_round_value


def metrics_test_mean(metrics_path: str,
                      metrics_mean: pd.Series) -> None:
    """
    Save the mean of the test Ultralytics metrics (K-fold) to CSV.

    :param metrics_path: metrics path
    :param metrics_mean: mean of the metrics (index = metric name, TIME columns excluded)
    """

    # save metrics-test-ultralytics-mean.csv
    with open(metrics_path, 'w') as file:
        # writer
        writer = csv.writer(file)

        # write header
        writer.writerow(list(metrics_mean.index))

        # write row
        writer.writerow([my_round_value(value=float(value), digits=3) for value in metrics_mean.values])
