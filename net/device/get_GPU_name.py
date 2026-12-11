import re

import torch


def get_GPU_name() -> str:
    """
    Get GPU-device name (part of the experiment-ID)

    :return: GPU-device name: V100 and A100 for these GPUs, the name of the device otherwise (e.g. NVIDIA-GeForce-RTX-4090), cpu without GPU
    """

    if not torch.cuda.is_available():
        return 'cpu'

    GPU_device_name = torch.cuda.get_device_name(0)
    for GPU_name in ['V100', 'A100']:
        if GPU_name in GPU_device_name:
            return GPU_name

    return re.sub(r'[^A-Za-z0-9]+', '-', GPU_device_name).strip('-')
