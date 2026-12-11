# VisualPrompting-Cytology

Visual prompting for the detection of abnormal cells in cytology images, with **YOLOE-26** (text and visual prompts) and **YOLO26** (closed-set baseline).

This repository contains the code, the configuration files and the data partitions of the article:

> C. Russo, M. Cantone, D. Paolo, M. Molinara, A. Bria, C. Marrocco.
> *Visual Prompting for Abnormal Cell Detection in Cervical Cytology: A Comparative Study of YOLOE-26 and YOLO26.*
> Submitted to Applied Sciences.

It covers the experiments of the article: 5-fold cross-validation on **HMCHH-TCT-CellDet** and cross-dataset test on **CRIC Cervix**. Images and trained weights are not included: the images are downloaded from their official sources and the pretrained weights are downloaded automatically.

## Models

| Name in the article | Trained components | Training mode | Test mode |
|---|---|---|---|
| Text zero-shot | none | – | `zeroshot_text_ultralytics` |
| Visual zero-shot | none | – | `zeroshot_visual_ultralytics` |
| SAVPE-only | visual prompt encoder (SAVPE) | `train_visual` | `test_visual_ultralytics` |
| Head-VP | detection head (it contains SAVPE) | `train_visual_head` | `test_visual_head_ultralytics` |
| Neck-Head-VP | neck and detection head | `train_visual_neck_head` | `test_visual_neck_head_ultralytics` |
| Full-VP | whole network | `train_visual_full` | `test_visual_full_ultralytics` |
| YOLO26 | whole network (no prompts) | `train` | `test_ultralytics` |

The first six are run with `YOLOE-cytology.py` (YOLOE-26L), the last one with `YOLO-cytology.py` (YOLO26l). The layers frozen by each mode are defined in [`net/architecture/utility/visual_freeze.py`](net/architecture/utility/visual_freeze.py).

In every test with visual prompts, the reference images come **only from the training images** of the fold (of the CRIC fold in the cross-dataset test), never from the test images.

## Installation

Linux, Python 3.10 and an NVIDIA GPU. Windows is not supported: the experiment folders contain the character `|` in their names.

```bash
git clone https://github.com/XXXX/VisualPrompting-Cytology.git
cd VisualPrompting-Cytology
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the experiments (Ultralytics 8.4.155, PyTorch 2.7.1 with CUDA 11.8). The trainings were run on an NVIDIA A100 with 80 GB (images of 2048 × 2048 pixels, batch size 8); the tests also run on a GPU with 16 GB.

**Pretrained weights.** At the first run Ultralytics downloads `yolo26l.pt` and `yoloe-26l-seg.pt` into `doc/weights/`, and the text encoder `mobileclip2_b.ts` into the current folder. On a machine without internet access, put the files there by hand (Ultralytics assets, release `v8.4.0`).

**Folders.** By default datasets and experiments are saved in the repository (`datasets/`, `experiments/`, `experiments-complete/`). To use another disk, add an entry to [`net/initialization/config/default/default.yaml`](net/initialization/config/default/default.yaml) and select it with `--where=<entry>` (or `WHERE=<entry>` for the bash scripts).

## Data

The partitions are in [`doc/split`](doc/split) (one CSV file for each fold: image, split). The scripts below create the folds in the Ultralytics format, with a single class (abnormal cell).

### HMCHH-TCT-CellDet

1. Download the images from [Figshare](https://doi.org/10.6084/m9.figshare.27901206) (CC BY 4.0, about 41 GB): `JPEGImages` is an archive split in several parts (`.z01`, `.z02`, …, `.zip`), to be extracted together, e.g. with `7z x JPEGImages.zip`.
2. Download the annotations, i.e. the `csvfiles` folder, from the [repository of the dataset authors](https://github.com/zx333445/TCT_data).
3. Create the 5 folds:

```bash
python3 script-dataset/Prepare-HMCHH-TCT.py --images_path=<path>/JPEGImages --csv_path=<path>/csvfiles
```

The folds are the patient-level folds of the dataset authors; the test set is the same for all of them.

### CRIC Cervix

1. Download images and annotations (about 1 GB) from the [Figshare collection](https://doi.org/10.6084/m9.figshare.c.4960286). The collection has one page for each of the 400 images, so a script downloads them all; if Figshare refuses the requests for a while, run it again and it continues from where it stopped. Check the terms of use on the Figshare pages.

```bash
python3 script-dataset/Download-CRIC.py --output_path=<path>/CRIC
```

2. Create the 2 folds:

```bash
python3 script-dataset/Prepare-CRIC.py --images_path=<path>/CRIC/images --classifications_path=<path>/CRIC/classifications.csv
```

Only the abnormal cells are kept (ASC-US, ASC-H, LSIL, HSIL, SCC). CRIC provides the centre of the nucleus and not a box: each box is a square of 50 pixels around it.

The experiments of the article used the images of the [CRIC website](https://database.cric.com.br). The Figshare images are the same pictures with small differences in the pixel values, so the metrics are close but not identical. In a check on one fold with four models, AP50 changed by at most 0.6 points; F1 changed more for the models with a low score (Full-VP from 14.5 to 8.4).

## Reproducing the article

The scripts in [`bash`](bash) run all the experiments with the settings of the article. Run them from the root of the repository, in this order:

| Script | Content | Article |
|---|---|---|
| `bash/1-train.sh` | training of YOLO26 and of the four YOLOE-26 configurations on the 5 folds | – |
| `bash/2-test.sh` | test on HMCHH-TCT-CellDet, mean over the folds | Tables 4 and 6 |
| `bash/3-zero-shot.sh` | zero-shot test with text prompts and with visual prompts | Tables 3 and 6 |
| `bash/4-number-reference-images.sh` | test with 1, 2, 5, …, 2000 reference images, 5 random selections | Table 5, Figure 4 |
| `bash/5-error-analysis.sh` | error analysis and images with the predictions | Table 7, Figures 5 and 6 |
| `bash/6-cross-dataset.sh` | test on CRIC of the models trained on HMCHH-TCT-CellDet, zero-shot test on CRIC | Table 8 |

```bash
bash bash/1-train.sh
```

`CUDA_VISIBLE_DEVICES=<id>` selects the GPU. The trainings are long: each script is a list of independent commands that can be split over several GPUs.

### Single experiments

Training and test of Full-VP on the first fold:

```bash
python3 YOLOE-cytology.py train_visual_full --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --do_dataset_augmentation
python3 YOLOE-cytology.py test_visual_full_ultralytics --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --do_dataset_augmentation
```

The same test with 10 reference images, mean over 5 random selections:

```bash
python3 YOLOE-cytology.py test_visual_full_ultralytics --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --do_dataset_augmentation --test_num_visual_examples=10 --test_num_seed=5
```

Zero-shot test with a text prompt (no training needed):

```bash
python3 YOLOE-cytology.py zeroshot_text_ultralytics --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --text_prompt="abnormal cervical cell"
```

`python3 YOLOE-cytology.py <mode> --help` lists the parameters of a mode. The default values are the settings of the article: AdamW, learning rate 1e-4, batch size 8, at most 50 epochs, early stopping after 20 epochs without improvement.

Notes:

- The parameters of the training are part of the name of the experiment, so the test must receive the same values as the training.
- `--do_dataset_augmentation` passes `augment=True` to the Ultralytics training and adds `-augmented` to the name of the experiment. It was used in all the trainings of the article. The standard online augmentations of Ultralytics are active with or without it.
- The visual prompts of a training batch are built from its annotated cells. With a very small `--batch_size_train` (e.g. 2) a batch can be left without cells after the augmentation, and the YOLOE-26 training stops with an error: use 8 as in the article, or reduce it with care.
- If the GPU runs out of memory at the start of a training, Ultralytics halves the batch size and continues with a warning, but the name of the experiment keeps the requested value: check the log when the GPU has less than 80 GB.
- The name of the experiment contains the GPU. To read on another machine an experiment trained on an A100, add `--GPU=A100`.

### Output

```
experiments/<dataset>/<experiment>/
    weights/best.pt
    test-ultralytics/
        predictions.json
        metrics-test-ultralytics/
experiments-complete/<dataset>/<experiment>/     mean and standard deviation over the folds
```

Metrics: AP50, AP75, AP50:95, AR50:95 (COCO, at most 100 detections per image), and precision, recall and F1 at the confidence threshold that maximizes F1 on the evaluated set. The tests use a minimum confidence of 0.001 and an IoU threshold of 0.6 for non-maximum suppression.

### Figures

```bash
python3 script-figures/Plot-Number-Reference-Images.py --do_dataset_augmentation
python3 script-figures/Draw-Qualitative-Results.py --do_dataset_augmentation
python3 script-figures/Draw-Annotations.py image_100 --dataset=CRIC --split=1-fold-abnormal
```

They read the experiments above and write to `figures/`.

## Results

Mean over the folds, in %.

| Model | HMCHH AP50:95 | HMCHH AP50 | HMCHH F1 | CRIC AP50:95 | CRIC AP50 | CRIC F1 |
|---|---|---|---|---|---|---|
| Text zero-shot | 0.2 | 0.7 | 2.1 | 0.4 | 1.7 | 8.0 |
| Visual zero-shot | 0.8 | 2.0 | 5.1 | 4.3 | 16.0 | 24.9 |
| SAVPE-only | 2.7 | 7.0 | 14.4 | **4.9** | **18.7** | **28.9** |
| Head-VP | 1.0 | 5.5 | 12.1 | 2.0 | 7.6 | 14.9 |
| Neck-Head-VP | 12.7 | 37.5 | 42.6 | 1.6 | 6.4 | 14.0 |
| Full-VP | 12.7 | 40.9 | 44.0 | 1.8 | 7.6 | 13.2 |
| YOLO26 | **37.7** | **72.3** | **67.7** | 0.2 | 1.0 | 8.0 |

Text prompt: "abnormal cervical cell". CRIC: models trained on HMCHH-TCT-CellDet and tested on CRIC without retraining, visual prompts from the CRIC training images.

## Structure

```
YOLO-cytology.py, YOLOE-cytology.py    training and test
net/                                   code of the project
doc/                                   partitions, dataset and model configurations
script-dataset/                        preparation of the datasets
script-test-complete/                  mean over the folds
script-error-analysis/                 error analysis
script-figures/                        figures
bash/                                  experiments of the article
```

## Licence

The code is released under the [GNU Affero General Public License v3.0](LICENSE), the licence of [Ultralytics](https://github.com/ultralytics/ultralytics), on which it is based. The datasets keep the licences of their authors.

## Citation

If you use this code, please cite the article (see [`CITATION.cff`](CITATION.cff)) and the datasets:

- X. Zhang et al., *A large annotated cervical cytology images dataset for AI models to aid cervical cancer screening*, Scientific Data 12, 23 (2025). [doi:10.1038/s41597-025-04374-5](https://doi.org/10.1038/s41597-025-04374-5)
- M. T. Rezende et al., *Cric searchable image database as a public platform for conventional pap smear cytology data*, Scientific Data 8, 151 (2021). [doi:10.1038/s41597-021-00933-8](https://doi.org/10.1038/s41597-021-00933-8)
