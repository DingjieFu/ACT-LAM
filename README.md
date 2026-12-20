<div align="center">
<h1> ACT-LAM </h1>
<h3> Reconstructing Is Not Acting: Action-Centric Latent Dynamics Modeling </h3>
</div>

## 📅News
* **` Dec. 20th, 2026`:** We released the training and evaluation code.
* **` Sep. 14th, 2026`:** We created this repository alongside the [arXiv](https://arxiv.org/abs/2609.15189) submission of our paper.


## 🔍Overview
### Framework
<div align="center"><img src="assets/framework.png" /></div>

ACT-LAM learns latent actions from unlabeled videos with an **Action Query IDM**, which extracts action-related transition cues through learnable action queries and gated aggregation, and an **Action Token FDM**, which jointly updates the state and an action token at every layer to strengthen action utilization.

### Main Results
Visual planning success rates (%) on the VP² benchmark, averaged over 4 seeds. The aggregate score is normalized by the simulator's success rate.

| Method | RoboSuite Push | Open Slide | Blue Button | Green Button | Red Button | Upright Block | Aggregate |
| :----- | :------------: | :--------: | :---------: | :----------: | :--------: | :-----------: | :-------: |
| AdaWorld | 63.50 | 5.83 | 29.17 | 10.83 | 10.00 | 5.00 | 21.54 |
| DiLA | 68.00 | **15.00** | 78.33 | 35.83 | 20.83 | 3.33 | 41.44 |
| **ACT-LAM** | **71.25** | 10.83 | **90.83** | **65.00** | **25.00** | **6.67** | **49.04** |

Linear probing MSE (lower is better), averaged over 4 runs.

| Dataset | AdaWorld | MFormer | DiLA | ACT-LAM |
| :-----: | :------: | :-----: | :--: | :-----: |
| Push-T | 0.033 | 0.016 | 0.009 | **0.007** |
| Block Pushing | 0.039 | 0.048 | 0.037 | **0.031** |


## ⚙️Environments setup

```shell
git clone git@github.com:DingjieFu/ACT-LAM.git
cd ACT-LAM
conda env create -f environment.yml
conda activate act-lam
```

Set the data, model cache and output roots:

```shell
export ACT_LAM_DATA_ROOT=/path/to/datasets
export ACT_LAM_MODEL_ROOT=/path/to/models
export ACT_LAM_EXPERIMENT_ROOT=/path/to/experiments
```

The frozen DINOv2 encoder and the RAE ViT-XL decoder are downloaded into `$ACT_LAM_MODEL_ROOT` on first use.


## 📂Datasets Preparation

Pretraining uses SSv2, RT-1, RECON and LoopNav. Prepare each dataset and the VP² data with

```shell
DATASET=ssv2 bash shell/data/prepare.sh    # ssv2 | rt1 | recon | loopnav
bash shell/data/download_vp2.sh
```

The structure:
```
datasets/
├── ssv2
│   ├── frames
│   └── manifest.jsonl
├── rt1
├── recon
├── loopnav
├── linearprobe
│   ├── pusht
│   └── block_pushing
└── vp2
    ├── raw
    └── trajectories
```


## 🚀Training

Pretrain ACT-LAM with teacher forcing on 4 GPUs (global batch 32, 50k steps):

```shell
GPU_IDS=0,1,2,3 NPROC_PER_NODE=4 bash shell/train/train.sh
```

Model and training settings are in `configs/model/act_lam.yaml` and `configs/train/teacher_forcing.yaml`.


## 📊Evaluation

**Rollout and video generation**

```shell
python scripts/eval/evaluate.py model.checkpoint=/path/to/checkpoint.pt data=ssv2   # or data=rt1
```

**Linear probing**

```shell
python scripts/downstream/run.py --config-name downstream/linear_probe \
    model.checkpoint=/path/to/checkpoint.pt \
    data.name=pusht data.root=$ACT_LAM_DATA_ROOT/linearprobe/pusht
```

**Visual planning on VP²**

```shell
# 1. warm up the action-to-latent MLP
bash shell/downstream/fit_action_adapter.sh --checkpoint /path/to/checkpoint.pt \
    --data-root $ACT_LAM_DATA_ROOT/vp2/trajectories/robosuite \
    --max-train-trajectories 100 --trajectory-sampling random
# 2. jointly finetune the MLP and the FDM
NPROC_PER_NODE=4 bash shell/downstream/run_visual_planning.sh \
    model.checkpoint=/path/to/checkpoint.pt data.name=robosuite \
    data.root=$ACT_LAM_DATA_ROOT/vp2/trajectories/robosuite \
    adapter.init_from=/path/to/adapter_checkpoint_best.pt
```

Then run the official VP² benchmark with the adapted checkpoint, following [third_party/vp2/README.md](third_party/vp2/README.md).


## 🙏Acknowledgement

This project builds on [DINOv2](https://github.com/facebookresearch/dinov2), [RAE](https://github.com/bytetriper/RAE) and [VP²](https://github.com/s-tian/vp2). Thanks for their wonderful works.


## 📝Citation

If you find ACT-LAM useful in your research or applications, please consider giving us a star 🌟 and citing it by the following BibTeX entry.

```bibtex
@article{fu2026reconstructing,
  title={Reconstructing Is Not Acting: Action-Centric Latent Dynamics Modeling},
  author={Fu, Dingjie and Shi, Dianxing and Xu, Yangyang and Yu, Jun},
  journal={arXiv preprint arXiv:2609.15189},
  year={2026}
}
```
