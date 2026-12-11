from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.yoloe.val import YOLOEDetectValidator
from ultralytics.utils.torch_utils import select_device


class YOLOETextPromptValidator(YOLOEDetectValidator):
    """
    YOLOE validator that keeps the text prompt already set on the model with model.set_classes(...).

    The standard YOLOEDetectValidator overwrites the prompt with the class names of the dataset yaml
    (get_text_pe(names) + set_classes(names, ...)), so a user-defined text prompt would be ignored.
    """

    def get_model(self, model=None, trainer=None, refer_data=None, load_vp=False):
        """
        Prepare the model for validation without changing its prompt embeddings

        :param model: YOLOE model (text prompt already set)
        :param trainer: unused (standalone validation only)
        :param refer_data: unused (visual prompt only)
        :param load_vp: unused (visual prompt only)
        :return: model copy ready for validation
        """

        # independent copy of the model (as the standard validator), with its text embeddings
        model = DetectionValidator.get_model(self, model, trainer)

        self.device = select_device(self.args.device, verbose=False)
        model.eval().to(self.device)

        return model
