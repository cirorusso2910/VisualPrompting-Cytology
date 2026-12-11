import contextlib
import io
import json
import os


def AR_COCO(predictions_path: str,
            images_dir: str,
            image_shape: tuple[int, int]) -> float:
    """
    Average Recall AR@[0.50:0.95] (COCO-style, maxDets=100, all areas, class-agnostic)
    computed with pycocotools on the Ultralytics predictions.json

    NOTE: the datasets have a single class, so the evaluation is class-agnostic (no category mapping needed)

    :param predictions_path: Ultralytics predictions.json path (saved by model.val(save_json=True))
    :param images_dir: test images directory (YOLO labels in the sibling 'labels' directory)
    :param image_shape: image shape (H x W)
    :return: AR@[0.50:0.95]
    """

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    height, width = image_shape

    # labels directory (Ultralytics convention: /images/ -> /labels/)
    labels_dir = images_dir.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
    if labels_dir == images_dir:
        raise ValueError("Labels directory not found from images directory '{}'. File: {}".format(images_dir, __file__))

    # ------------------------- #
    # GROUND TRUTH (COCO FORMAT) #
    # ------------------------- #
    images = []
    annotations = []
    image_id_dict = {}  # image stem -> COCO image id

    for image_filename in sorted(os.listdir(images_dir)):
        stem, extension = os.path.splitext(image_filename)
        if extension.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']:
            continue

        image_id = len(images) + 1
        image_id_dict[stem] = image_id
        images.append({'id': image_id, 'file_name': image_filename, 'height': height, 'width': width})

        label_path = os.path.join(labels_dir, stem + ".txt")
        if not os.path.isfile(label_path):
            continue

        with open(label_path, 'r') as file:
            for line in file:
                values = line.split()
                if len(values) < 5:
                    continue
                # class, x_center, y_center, width, height (normalized)
                x_center, y_center, w, h = [float(value) for value in values[1:5]]
                w_abs, h_abs = w * width, h * height
                annotations.append({'id': len(annotations) + 1,
                                    'image_id': image_id,
                                    'category_id': 1,
                                    'bbox': [x_center * width - w_abs / 2, y_center * height - h_abs / 2, w_abs, h_abs],
                                    'area': w_abs * h_abs,
                                    'iscrowd': 0})

    # ----------- #
    # PREDICTIONS #
    # ----------- #
    with open(predictions_path, 'r') as file:
        predictions_json = json.load(file)

    predictions = []
    for prediction in predictions_json:
        predictions.append({'image_id': image_id_dict[str(prediction['image_id'])],
                            'category_id': 1,
                            'bbox': prediction['bbox'],
                            'score': prediction['score']})

    if len(predictions) == 0 or len(annotations) == 0:
        return 0.0

    # ---------- #
    # EVALUATION #
    # ---------- #
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = {'images': images,
                           'annotations': annotations,
                           'categories': [{'id': 1, 'name': 'object'}]}
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(predictions)

        coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
        coco_eval.params.useCats = 0  # class-agnostic
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    # stats[8] = AR@[0.50:0.95] | area=all | maxDets=100
    return float(coco_eval.stats[8])
