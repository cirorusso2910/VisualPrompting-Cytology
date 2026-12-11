from net.metrics.utility.my_round_value import my_round_value
from net.metrics.utility.timer import timer


def show_metrics_test_ultralytics(metrics: dict,
                                  time_test: float) -> None:
    """
    Show test Ultralytics metrics.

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

    print("\n-------------------------"
          "\nMETRICS TEST ULTRALYTICS:"
          "\n-------------------------"
          "\nAP50: {}".format(AP50),
          "\nAP75: {}".format(AP75),
          "\nAP50-95: {}".format(AP50_95),
          "\nAR50-95: {}".format(AR50_95),
          "\nPrecision: {}".format(precision),
          "\nRecall: {}".format(recall),
          "\nF1: {}".format(F1))

    print("\n-----"
          "\nTIME:"
          "\n-----"
          "\nTEST: {} h {} m {} s".format(metrics_time_test['hours'], metrics_time_test['minutes'], metrics_time_test['seconds']))
