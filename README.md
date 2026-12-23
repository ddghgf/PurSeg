<div align="center">

# PurSeg

### Few-Shot Point Cloud Semantic Segmentation via Iterative Prototype Purification

**Menghui Shi · Wei Zhang · Qiang Li**

Northwestern Polytechnical University

**AAAI 2027** · [Code](https://github.com/ddghgf/PurSeg)

</div>

---

## Overview

**PurSeg** is a recurrent prototype-purification framework for few-shot point cloud semantic segmentation. It addresses **query-conditioned background contamination** through two complementary modules:

- **Density-Aware Background Estimation (DABE):** Calibrates prototype–query similarities using local point density and mines reliable, geometry-aware negative context from query background.
- **Discriminative Prototype Purification (DPP):** Uses negative context to identify and explicitly remove background-sensitive components from foreground prototypes.

DABE and DPP interact recurrently to refine prototypes for query segmentation. PurSeg is built upon [COSeg](https://github.com/ZhaochongAn/COSeg) and uses a Stratified Transformer backbone.

## Installation

```bash
 git clone https://github.com/ddghgf/PurSeg.git
 cd PurSeg
 conda create -n purseg python=3.8 -y
 conda activate purseg
 pip install -r requirements.txt
 cd lib/pointops2
 python setup.py install
 cd ../..
```

The repository pins **PyTorch 1.11.0 + CUDA 11.3**. A compatible CUDA toolkit, compiler, and GPU are required to build `pointops2`.

## Data Preparation

PurSeg follows the [COSeg data preparation protocol](https://github.com/ZhaochongAn/COSeg#datasets-preparation) for **S3DIS** and **ScanNet**. Preprocess the raw scenes into `.npy` blocks using the scripts in `preprocess/`, or use the compatible preprocessed datasets linked by COSeg.

The supplied configurations expect:

```text
datasets/
├── S3DIS/Stanford3dDataset_v1.2_Aligned_Version/blocks_bs1_s1/data/
└── ScanNet/blocks_bs1_s1/data/
```

Update `DATA.data_root` in the corresponding configuration file if your data is stored elsewhere.

## Training

### 1. Backbone Pretraining

```bash
# S3DIS
python train_backbone.py --config config/s3dis_stratified_pretraining.yaml

# ScanNet
python train_backbone.py --config config/scannetv2_stratified_pretraining.yaml
```

Set `DATA.data_root`, `TRAIN.train_gpu`, and `TRAIN.save_path` in the corresponding YAML configuration before running.

### 2. Few-Shot Training

Set `Few-shot.pretrain_backbone` to the pretrained encoder checkpoint and `TEST.test: False` in the selected PurSeg configuration.

```bash
# S3DIS
python main_fs.py --config config/s3dis_PurSeg_fs.yaml

# ScanNet
python main_fs.py --config config/scannetv2_PurSeg_fs.yaml
```

Configure the desired fold and episode setting (`cvfold`, `n_way`, and `k_shot`) in the YAML file. The evaluation protocol uses **1,000 episodes per class** for 1-way settings and **100 category-pair episodes** for 2-way settings.

## Evaluation

Set `TRAIN.resume` to your trained PurSeg checkpoint and `TEST.test: True` in the corresponding configuration, then run:

```bash
# S3DIS
python main_fs.py --config config/s3dis_PurSeg_fs.yaml

# ScanNet
python main_fs.py --config config/scannetv2_PurSeg_fs.yaml
```

The evaluation reports **mIoU**, **mAcc**, and **allAcc**. 

## Citation

```bibtex
@inproceedings{shi2027purseg,
  title={Few-Shot Point Cloud Semantic Segmentation via Iterative Prototype Purification},
  author={Shi, Menghui and Zhang, Wei and Li, Qiang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## Acknowledgements

This implementation builds upon [COSeg](https://github.com/ZhaochongAn/COSeg). We thank its authors for releasing their code and benchmark protocol.
