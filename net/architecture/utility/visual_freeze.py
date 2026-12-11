from ultralytics import YOLOE


def visual_freeze(model: YOLOE,
                  mode: str) -> list[str] | None:
    """
    Layers frozen during the visual prompt training (Ultralytics 'freeze' argument)

    YOLOE-26 layers: backbone 0-10, neck 11-22, head 23 (YOLOESegment26 / YOLOEDetect, it contains SAVPE)

    :param model: YOLOE model
    :param mode: train_visual (SAVPE-only: only SAVPE is trained) | train_visual_head (Head-VP: backbone + neck frozen) |
                 train_visual_neck_head (Neck-Head-VP: backbone frozen) | train_visual_full (Full-VP: nothing frozen)
    :return: list of frozen layer names, None if nothing is frozen
    """

    head_index = len(model.model.model) - 1
    num_backbone_layers = len(model.model.yaml['backbone'])

    # SAVPE: all the layers before the head, and all the head modules except SAVPE (visual prompt encoder)
    if mode == 'train_visual':
        freeze = [str(i) for i in range(head_index)]
        for name, child in model.model.model[-1].named_children():
            if "savpe" not in name:
                freeze.append("{}.{}".format(head_index, name))

    # HEAD: backbone + neck frozen, the whole head is trained
    elif mode == 'train_visual_head':
        freeze = [str(i) for i in range(head_index)]

    # NECK + HEAD: backbone frozen, neck and head are trained
    elif mode == 'train_visual_neck_head':
        freeze = [str(i) for i in range(num_backbone_layers)]

    # FULL: nothing frozen
    elif mode == 'train_visual_full':
        freeze = None

    else:
        raise ValueError("Invalid visual training mode '{}'. File: {}".format(mode, __file__))

    return freeze
