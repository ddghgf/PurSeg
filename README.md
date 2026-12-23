# PurSeg

Training and episodic evaluation code for *Few-Shot Point Cloud Semantic Segmentation via Iterative Prototype Purification*.

PurSeg builds on COSeg and uses a Stratified Transformer encoder. Its recurrent prototype refinement consists of Density-Aware Background Estimation (DABE) and Discriminative Prototype Purification (DPP).

## Contents

- `train_backbone.py`: pretrain the point-cloud encoder.
- `main_fs.py`: episodic training and test-time evaluation.
- `model/`: PurSeg, DABE, DPP, and encoder code.
- `preprocess/`: scripts for preparing S3DIS and ScanNet blocks.
- `lib/pointops2/`: CUDA operators needed by the encoder and PurSeg.

The repository contains no datasets or model weights.

## Environment

Use a CUDA-enabled PyTorch environment compatible with the versions in `requirements.txt`. Install the Python dependencies, then build the local CUDA extension:

```bash
pip install -r requirements.txt
cd lib/pointops2
python setup.py install
cd ../..
```

## Data

Set `DATA.data_root` in the chosen YAML config to a directory of preprocessed `.npy` blocks. Each block contains XYZ, RGB, and a semantic label. The supplied configs use these relative locations:

```text
datasets/S3DIS/Stanford3dDataset_v1.2_Aligned_Version/blocks_bs1_s1/data/
datasets/ScanNet/blocks_bs1_s1/data/
```

Class-name metadata is included. Raw datasets, generated blocks, episode caches, and ScanNet's `scannetv2-labels.combined.tsv` mapping file must be obtained separately. The scripts in `preprocess/` prepare scene arrays and blocks from the raw datasets.

## Training

First pretrain the encoder with the matching dataset config:

```bash
python train_backbone.py --config config/s3dis_stratified_pretraining.yaml
```

Then set `Few-shot.pretrain_backbone` in `config/s3dis_PurSeg_fs.yaml` to the encoder checkpoint, set `TEST.test` to `False`, and run:

```bash
python main_fs.py --config config/s3dis_PurSeg_fs.yaml
```

For ScanNet, use `config/scannetv2_stratified_pretraining.yaml` and `config/scannetv2_PurSeg_fs.yaml` instead. Set `TRAIN.train_gpu`, `TRAIN.save_path`, and `DATA.data_root` for your machine.

## Test-time evaluation

Set `TRAIN.resume` to a PurSeg training checkpoint and `TEST.test` to `True` in the corresponding PurSeg config, then run `main_fs.py` with that config. The script samples support/query episodes and reports mIoU, mAcc, and allAcc. The configured pretrained backbone is skipped when a full PurSeg checkpoint is resumed.

## License

See `LICENSE.md` for the license inherited from the COSeg codebase.
