# ------------------ #
# PARAMETERS CHOICES #
# ------------------ #

parameters_choices = {
    'dataset': ['HMCHH-TCT', 'CRIC'],
    'yolo_version': ['v26n', 'v26s', 'v26m', 'v26l', 'v26x'],
    'yoloe_version': ['yoloe-26n', 'yoloe-26s', 'yoloe-26m', 'yoloe-26l', 'yoloe-26x'],
    'optimizer': ['Adam', 'AdamW', 'SGD'],
    'test_dataset': ['CRIC'],  # cross-dataset target: same task as HMCHH-TCT (abnormal cervical cells)
}
