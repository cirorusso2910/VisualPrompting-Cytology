# VisualPrompting-Cytology

Visual prompting for abnormal cell detection in cytology images.

A promptable detector can be told what to look for with a text ("abnormal cell") or with some annotated example images, instead of being trained on a fixed set of classes. This repository adapts and evaluates such a detector on cytology images: zero-shot inference with text and visual prompts, training with visual prompts at different depths of the network, effect of the number of reference images, transfer to another dataset and error analysis. A closed-set detector is included for comparison.

Detectors ([Ultralytics](https://github.com/ultralytics/ultralytics)): **YOLOE-26** (text and visual prompts) and **YOLO26** (closed-set), in all sizes from `n` to `x`.

## Configurations

| Configuration | Trained components | Training mode | Test mode |
|---|---|---|---|
| Text zero-shot | none | – | `zeroshot_text_ultralytics` |
| Visual zero-shot | none | – | `zeroshot_visual_ultralytics` |
| SAVPE-only | visual prompt encoder (SAVPE) | `train_visual` | `test_visual_ultralytics` |
| Head-VP | detection head, SAVPE included | `train_visual_head` | `test_visual_head_ultralytics` |
| Neck-Head-VP | neck and detection head | `train_visual_neck_head` | `test_visual_neck_head_ultralytics` |
| Full-VP | whole network | `train_visual_full` | `test_visual_full_ultralytics` |
| YOLO26 | whole network, no prompts | `train` | `test_ultralytics` |

The YOLOE-26 configurations run with `YOLOE-cytology.py`, YOLO26 with `YOLO-cytology.py`. The reference images of the visual prompts are always taken from the training images of the dataset under test, never from its test images.

## Pipeline

1. **Prepare** the datasets in the Ultralytics format (`script-dataset/`).
2. **Train** YOLOE-26 with visual prompts (`YOLOE-cytology.py train_visual[_head|_neck_head|_full]`) or YOLO26 (`YOLO-cytology.py train`).
3. **Test** the trained models, or the pretrained ones with zero-shot prompts, on the same dataset or on another one (`--test_dataset`).
4. **Average** the metrics over the folds (`script-test-complete/`).
5. **Analyze** the errors (`script-error-analysis/`) and **draw** plots and predictions (`script-figures/`).

## Repository structure

```
VisualPrompting-Cytology/
├── YOLOE-cytology.py            # YOLOE-26: training with visual prompts, test, zero-shot
├── YOLO-cytology.py             # YOLO26: training and test
├── script-dataset/              # dataset download and preparation
├── script-test-complete/        # mean and standard deviation over the folds
├── script-error-analysis/       # detection errors, recall on overlapping cells
├── script-figures/              # plots, images with annotations and predictions
├── bash/                        # commands used for all the experiments
├── net/                         # library code (architecture, data, test, metrics, paths, ...)
└── doc/
    ├── architecture/            # YOLOE-26 detection architecture
    ├── dataset-yaml/            # Ultralytics dataset YAML of each fold
    ├── split/                   # data partitions (image, split)
    └── weights/                 # pretrained weights (downloaded automatically)
```

Outputs are written to `experiments/<dataset>/<experiment>/` (weights, predictions and metrics of each run) and `experiments-complete/<dataset>/<experiment>/` (mean over the folds). To use another disk, add an entry to `net/initialization/config/default/default.yaml` and select it with `--where=<entry>`.

## Installation

Tested on Linux with Python 3.10 and CUDA 11.8. Windows is not supported, because the experiment folders contain the character `|`.

```bash
git clone https://github.com/cirorusso2910/VisualPrompting-Cytology.git
cd VisualPrompting-Cytology
pip install -r requirements.txt
```

The pretrained weights are downloaded by Ultralytics at the first run: the detectors into `doc/weights/`, the text encoder `mobileclip2_b.ts` into the current folder.

Training YOLOE-26L on 2048 × 2048 images with batch size 8 was run on an NVIDIA A100 with 80 GB. The tests also run on a GPU with 16 GB.

## Datasets

The datasets are not redistributed here: download them from the official sources and follow their licenses. All the abnormal cells belong to a single class.

| Dataset | Images | Preparation | Folds |
|---|---|---|---|
| HMCHH-TCT-CellDet | liquid-based cytology, 2048 × 2048 | 5 patient-level folds of the dataset authors, common test set | `1-fold` … `5-fold` |
| CRIC Cervix | conventional Pap smears, 1376 × 1020 | 2 folds, abnormal cells only (ASC-US, ASC-H, LSIL, HSIL, SCC) | `1-fold-abnormal`, `2-fold-abnormal` |

**HMCHH-TCT-CellDet.** Download the images from [Figshare](https://doi.org/10.6084/m9.figshare.27901206) (about 41 GB; `JPEGImages` is an archive split in several parts, to be extracted together, e.g. `7z x JPEGImages.zip`) and the `csvfiles` folder from the [repository of the dataset authors](https://github.com/zx333445/TCT_data). Then:

```bash
python3 script-dataset/Prepare-HMCHH-TCT.py --images_path=<path>/JPEGImages --csv_path=<path>/csvfiles
```

**CRIC Cervix.** Images and annotations (about 1 GB) come from the [Figshare collection](https://doi.org/10.6084/m9.figshare.c.4960286). If Figshare refuses the requests for a while, run the download again: it continues from where it stopped.

```bash
python3 script-dataset/Download-CRIC.py --output_path=<path>/CRIC
python3 script-dataset/Prepare-CRIC.py --images_path=<path>/CRIC/images --classifications_path=<path>/CRIC/classifications.csv
```

CRIC provides the centre of the nucleus and not a box: each box is a square of 50 pixels around it.

**Other datasets.** The code expects the Ultralytics layout, with YOLO labels (class 0 = object to detect) and, for the figure scripts, PNG images:

```
datasets/<dataset>/<split>/
├── images/{train, validation, test}/<image>.png
└── labels/{train, validation, test}/<image>.txt
```

Then add `doc/dataset-yaml/<dataset>/<split>.yaml` and register the dataset in `net/parameters/parameters_choices.py` (name, also in `test_dataset` to use it as target of a cross-dataset test), `net/parameters/k_fold_splits.py` (folds) and `net/data/utility/get_image_shape.py` (image size).

## Usage

Run the scripts from the repository root. Examples on the first fold of HMCHH-TCT-CellDet:

```bash
# zero-shot with a text prompt
python3 YOLOE-cytology.py zeroshot_text_ultralytics --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --text_prompt="abnormal cervical cell"

# zero-shot with visual prompts
python3 YOLOE-cytology.py zeroshot_visual_ultralytics --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l

# train with visual prompts (whole network)
python3 YOLOE-cytology.py train_visual_full --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --do_dataset_augmentation

# test
python3 YOLOE-cytology.py test_visual_full_ultralytics --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --do_dataset_augmentation

# test with 10 reference images, mean over 5 random selections
python3 YOLOE-cytology.py test_visual_full_ultralytics --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --do_dataset_augmentation --test_num_visual_examples=10 --test_num_seed=5

# test on another dataset, with visual prompts from its training images
python3 YOLOE-cytology.py test_visual_full_ultralytics --dataset=HMCHH-TCT --split=1-fold --yoloe_version=yoloe-26l --do_dataset_augmentation --test_dataset=CRIC --test_split=1-fold-abnormal

# train and test the closed-set detector
python3 YOLO-cytology.py train --dataset=HMCHH-TCT --split=1-fold --yolo_version=v26l --do_dataset_augmentation
python3 YOLO-cytology.py test_ultralytics --dataset=HMCHH-TCT --split=1-fold --yolo_version=v26l --do_dataset_augmentation

# mean over the folds (after the test of all the folds)
python3 script-test-complete/Test-Mean-Complete.py script_test_complete_visual_full --dataset=HMCHH-TCT --yoloe_version=yoloe-26l --do_dataset_augmentation
```

`python3 YOLOE-cytology.py <mode> --help` lists the options of a mode. By default the training uses AdamW, learning rate 1e-4, batch size 8, at most 50 epochs and early stopping after 20 epochs without improvement.

The files in `bash/` contain the commands used for all the models, folds and prompts:

| Script | Content |
|---|---|
| `bash/1-train.sh` | training of all the configurations |
| `bash/2-test.sh` | test and mean over the folds |
| `bash/3-zero-shot.sh` | zero-shot with ten text prompts and with visual prompts |
| `bash/4-number-reference-images.sh` | test with 1 to 2000 reference images |
| `bash/5-error-analysis.sh` | error analysis and images with the predictions |
| `bash/6-cross-dataset.sh` | test on CRIC of the models trained on HMCHH-TCT-CellDet |

Notes:

- The training options are part of the experiment name, so the test needs the same values as the training. The GPU is also part of the name: to read on another machine an experiment trained on an A100, add `--GPU=A100`.
- `--do_dataset_augmentation` passes `augment=True` to the Ultralytics training and adds `-augmented` to the experiment name. The standard online augmentations of Ultralytics are active with or without it.
- With a very small batch size (e.g. 2), a training batch can be left without cells after the augmentation, and the YOLOE-26 training stops with an error.
- If the GPU runs out of memory at the start of a training, Ultralytics halves the batch size and continues with a warning, but the experiment name keeps the requested value.

## Results

Models of size `l`, mean over the folds (%). Precision, recall and F1 are computed at the confidence threshold that maximizes F1 on the evaluated set. The text prompt is "abnormal cervical cell".

**HMCHH-TCT-CellDet** (training and test on the same dataset, 5 folds)

| Configuration | AP50:95 | AP50 | AP75 | F1 |
|---|---|---|---|---|
| Text zero-shot | 0.2 | 0.7 | 0.1 | 2.1 |
| Visual zero-shot | 0.8 | 2.0 | 0.4 | 5.1 |
| SAVPE-only | 2.7 | 7.0 | 1.4 | 14.4 |
| Head-VP | 1.0 | 5.5 | 0.0 | 12.1 |
| Neck-Head-VP | 12.7 | 37.5 | 3.9 | 42.6 |
| Full-VP | 12.7 | 40.9 | 2.9 | 44.0 |
| YOLO26 | **37.7** | **72.3** | **35.9** | **67.7** |

**CRIC Cervix** (models trained on HMCHH-TCT-CellDet and not retrained, 5 × 2 folds; zero-shot: 2 folds)

| Configuration | AP50:95 | AP50 | AP75 | F1 |
|---|---|---|---|---|
| Text zero-shot | 0.4 | 1.7 | 0.1 | 8.0 |
| Visual zero-shot | 4.3 | 16.0 | **0.9** | 24.9 |
| SAVPE-only | **4.9** | **18.7** | 0.8 | **28.9** |
| Head-VP | 2.0 | 7.6 | 0.4 | 14.9 |
| Neck-Head-VP | 1.6 | 6.4 | 0.2 | 14.0 |
| Full-VP | 1.8 | 7.6 | 0.1 | 13.2 |
| YOLO26 | 0.2 | 1.0 | 0.0 | 8.0 |

On CRIC the YOLOE-26 configurations with visual prompts receive reference images from CRIC, while YOLO26 receives no information from it.

These CRIC results were obtained with the images of the [CRIC website](https://database.cric.com.br). The Figshare images have small differences in the pixel values and give close but not identical metrics: in a check on one fold with four models, AP50 changed by at most 0.6 points, while F1 changed more for the weakest models (Full-VP from 14.5 to 8.4).

## Citation

If you use this code, please cite:

```bibtex
@article{VisualPromptingCytology,
  title   = {Visual Prompting for Abnormal Cell Detection in Cervical Cytology: A Comparative Study of YOLOE-26 and YOLO26},
  author  = {Russo, Ciro and Cantone, Marco and Paolo, Domenico and Molinara, Mario and Bria, Alessandro and Marrocco, Claudio},
  journal = {To be announced},
  year    = {2026}
}
```

Please also cite the datasets you use:

```bibtex
@article{zhang2025hmchh,
  title   = {A large annotated cervical cytology images dataset for AI models to aid cervical cancer screening},
  author  = {Zhang, Xuan and Ji, Jianxin and Zhang, Qi and Zheng, Xiaohan and Ge, Kaiyuan and Hua, Menglei and Cao, Lei and Wang, Liuying},
  journal = {Scientific Data},
  volume  = {12},
  pages   = {23},
  year    = {2025},
  doi     = {10.1038/s41597-025-04374-5}
}

@article{rezende2021cric,
  title   = {Cric searchable image database as a public platform for conventional pap smear cytology data},
  author  = {Rezende, Mariana T. and Silva, Raniere and Bernardo, Fagner de O. and Tobias, Alessandra H. G. and Oliveira, Paulo H. C. and Machado, Tales M. and Costa, Caio S. and Medeiros, Fatima N. S. and Ushizima, Daniela M. and Carneiro, Claudia M. and Bianchi, Andrea G. C.},
  journal = {Scientific Data},
  volume  = {8},
  pages   = {151},
  year    = {2021},
  doi     = {10.1038/s41597-021-00933-8}
}
```

## License

This project is released under the [GNU AGPL-3.0](LICENSE), consistent with [Ultralytics](https://github.com/ultralytics/ultralytics), on which it builds.
