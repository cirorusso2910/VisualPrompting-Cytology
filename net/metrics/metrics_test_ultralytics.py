import csv

from net.metrics.utility.my_round_value import my_round_value
from net.metrics.utility.timer import timer


def metrics_test_ultralytics_csv(metrics_path: str,
                                 metrics: dict,
                                 time_test: float) -> None:
    """
    Save test Ultralytics metrics to CSV.

    :param metrics_path: metrics path
    :param metrics: Ultralytics metrics dictionary (AP50, AP75, AP50-95, AR50-95, precision, recall, F1)
    :param time_test: test time in seconds
    """

    # metrics round
    AP50 = my_round_value(value=metrics['AP50'], digits=3)
    AP75 = my_round_value(value=metrics['AP75'], digits=3)
    AP50_95 = my_round_value(value=metrics['AP50-95'], digits=3)
    AR50_95 = my_round_value(value=metrics['AR50-95'], digits=3)
    precision = my_round_value(value=metrics['precision'], digits=3)
    recall = my_round_value(value=metrics['recall'], digits=3)
    F1 = my_round_value(value=metrics['F1'], digits=3)

    # metrics timer conversion
    metrics_time_test = timer(time_elapsed=time_test)

    # save metrics-test-ultralytics.csv
    with open(metrics_path, 'w') as file:
        # writer
        writer = csv.writer(file)

        # write header
        header = ["AP50", "AP75", "AP50-95", "AR50-95", "PRECISION", "RECALL", "F1", "TIME TEST"]
        writer.writerow(header)

        # write row
        writer.writerow([AP50,
                         AP75,
                         AP50_95,
                         AR50_95,
                         precision,
                         recall,
                         F1,
                         "{} h {} m {} s".format(metrics_time_test['hours'], metrics_time_test['minutes'], metrics_time_test['seconds'])])
