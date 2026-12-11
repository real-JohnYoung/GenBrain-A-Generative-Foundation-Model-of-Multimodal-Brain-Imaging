<div align="center">

# GenBrain - A Generative Foundation Model of Multimodal Brain Imaging

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-orange.svg)](https://pytorch.org/)
[![medRxiv](https://img.shields.io/badge/medRxiv-2025.12.19-red.svg)](https://www.medrxiv.org/content/10.64898/2025.12.19.25342614v1)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24916965.svg)](https://doi.org/10.5281/zenodo.24916965)

</div>

The version corresponding to the manuscript is released as **v1.0.0** and archived on Zenodo. This repository is currently being organized and further updates will be added over time.

---

## Overview

**GenBrain** is a generative foundation model designed for multimodal brain imaging.

GenBrain is pre-trained on a large-scale multimodal neuroimaging dataset (referred to as `brain_dataset` in this repository) and evaluated on **6 datasets** spanning **60 independent sites**, demonstrating strong generalization across imaging modalities and downstream tasks.

This repository provides the core implementation of GenBrain for research and development in neuroimaging and AI-driven brain analysis.

---

## System Requirements

- **OS:** Ubuntu 22.04.5 LTS (kernel 3.10.0-1160)
- **Python:** 3.10.12
- **Core libraries:** Versions for training and inference are listed in [requirements.txt](requirements.txt).
- **GPU:** NVIDIA A100-SXM, 80 GB memory

---

## Installation Guide

```bash
conda create -n genbrain python=3.10.12
conda activate genbrain

# Linux with CUDA 11.8, as used for training
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

For other platforms, use the matching [PyTorch 2.4.1 wheels](https://pytorch.org/get-started/previous-versions/#v241) in the first pip command.

Install additional packages only for the steps you plan to run.

| Step | Command |
| --- | --- |
| Simulate motion artifacts during image enhancement preprocessing | `python -m pip install scipy==1.14.1` |
| Run the cross-cohort LightGBM classifiers | `python -m pip install lightgbm==4.6.0 scikit-learn==1.5.2 matplotlib==3.9.2` |
| Plot the cross-cohort summary heatmap | `python -m pip install seaborn==0.13.2 matplotlib==3.9.2` |
| View demo images in `demo/visualize.ipynb` using a Jupyter environment | `python -m pip install nilearn==0.11.1 matplotlib==3.9.2` |

- A Docker image enabling direct execution of the code will be made available shortly.

---

## Demo

The image enhancement demo generates two synthetic inputs from a geometric phantom and the bundled MNI152 mask. For the checkpoint and its matching normalization configuration, contact the corresponding author. Place the configuration in `labels/data_info.json` and follow the [demo instructions](demo/readme.txt).

- **Expected output:** One model prediction per synthetic input.
- **Runtime:** On a standard desktop computer equipped with an NVIDIA GPU with more than 20 GB of memory, inference for a single sample using DDIM (50 steps) takes approximately 10–30 seconds.

---

## Instructions for Use

### GenBrain Pretraining

1. **Data Preprocessing:** The `brain_dataset` multimodal brain images are non-linearly registered to the MNI152 2mm standard space (template provided in  [preprocess_file] folder, orientation: LAS). Brain voxels are then extracted according to nonzero indices in the template and saved as `.npy` files (stored as 1D array, N_voxel=228,453). *(Note: [FSL software](https://fsl.fmrib.ox.ac.uk/fsl/docs/index.html) is recommended for preprocessing)*

2. **Configure Pretraining Settings and Files:** The CSVs in `labels/` use fictional participants to illustrate the input format. Use private manifests for your own images and labels. Copy [the configuration template](labels/data_info.example.json) to `labels/data_info.json` and fill in the clipping limits and normalization statistics from your training split. When loading a checkpoint, use the exact configuration supplied with it.

3. **Run Training:** Multi-GPU training requires support for Distributed Data Parallel (NVIDIA A100 GPUs recommended):
   ```bash
   torchrun --nnodes=N_Node --nproc_per_node=N_GPU train.py
   torchrun --nnodes=1 --nproc_per_node=6 train.py    # Our setup: 1 node with 6 A100 GPUs
   ```
   Pretraining code is in the `pretraining_evaluation/` directory.

### GenBrain Fine-tuning

1. **Data Preprocessing**
   - Perform data preprocessing similar to the pretraining stage.
   - Ensure input formats, normalization, and any filtering steps match the pretraining pipeline.

2. **Load Pretrained Weights and Adapt Model Architecture**
   - Load GenBrain's pretrained weights.
   - Modify the architecture according to the target task:
     - **Image-level tasks:** e.g. adjust patchify layer.
     - **Disease label fine-tuning:** e.g. add disease-label embedder.
     - ...

3. **Run Fine-tuning and Inference:**
   ```bash
   torchrun --nnodes=N_Node --nproc_per_node=N_GPU finetune.py  # fine-tune
   python evaluate.py                                            # inference
   ```

4. **Note:** Our downstream task code can be referenced for implementation details and examples.

**Reproduction instructions:** Follow the default hyper-parameter settings in the source code or according to our paper.

---

## Supported Downstream Tasks

### 1. Image Enhancement
- Denoising and motion correction.
- Fine-tuned GenBrain v1.0 supports T1w and T2-FLAIR modalities.
- See detailed instructions [README.md](downstream_task_image_enhancement/README.md)

### 2. Cross-modality Synthesis
It can be used for:
- **Structural Synthesis** (e.g. T1w ↔ FLAIR)
- **Functional Synthesis:** rs-fMRI FC to task-based fMRI activations (e.g. 15 [seed-based](https://freesurfer.net/fswiki/CorticalParcellation_DU15NET) rs-fMRI FCs → "shapes" task contrast maps in `brain_dataset`)
- **Structure-Function Synthesis:** dMRI scalar maps to rs-fMRI FC (e.g. 9 dMRI maps → Language Network FC)
- See detailed instructions [README.md](downstream_task_cross_modality_synthesis/README.md)


### 3. Cross-cohort Diagnosis
- Fine-tune GenBrain on images with disease labels. Synthetic images and real images volumetric measures are extracted by WMH-SynthSeg. These volumetric features serve as quantitative inputs for a machine learning classification model (LightGBM).
- By using synthetic images' features, the machine learning classifier's generalizability can be improved in cross-cohort diagnosis.
- Specifically, this approach enhances the prediction of **Schizophrenia** and **Alzheimer's disease**.
- See detailed instructions [README.md](downstream_task_cross_cohort_diagnosis/README.md)

### 4. Clinical Application
- Fine-tune GenBrain on clinical-grade images with disease labels. Synthetic images are added to real images at varying ratios to train the predictive model, improving its diagnostic performance.
- Specifically, this approach enhances the prediction of acute stroke severity ([ds004889](https://openneuro.org/datasets/ds004889/versions/1.1.2)) and chronic aphasia ([ds004884](https://openneuro.org/datasets/ds004884/versions/1.0.1)).
- See detailed instructions [README.md](downstream_task_clinical_application/README.md)

### 5. Image Super-resolution
- Fine-tune GenBrain for image super-resolution (e.g. 2 mm T1w → 1 mm T1w, operated in MNI152 standard space).
- The pipeline first applies nearest-neighbor interpolation to upsample the low-resolution image to the target resolution, followed by GenBrain for super-resolution.
- See detailed instructions [README.md](downstream_task_image_super_resolution/README.md)
---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Citation

For usage of the code and associated manuscript, please cite:

```bibtex
@article{yang2025genbrain,
  title={GenBrain: A Generative Foundation Model of Multimodal Brain Imaging},
  author={Yang, Chang and Feng, Jianfeng and Beckmann, Christian F and Smith, Stephen M and Gong, Weikang},
  journal={medRxiv},
  pages={2025--12},
  year={2025},
  publisher={Cold Spring Harbor Laboratory Press}
}
```

[GenBrain: A Generative Foundation Model of Multimodal Brain Imaging](https://www.medrxiv.org/content/10.64898/2025.12.19.25342614v1)

The code is archived on Zenodo. To cite the software, please use:

```bibtex
@software{yang2026genbrain_code,
  title={GenBrain: A Generative Foundation Model of Multimodal Brain Imaging},
  author={Yang, Chang and Feng, Jianfeng and Beckmann, Christian F and Smith, Stephen M and Gong, Weikang},
  publisher={Zenodo},
  year={2026},
  doi={10.5281/zenodo.24916965},
  url={https://doi.org/10.5281/zenodo.24916965}
}
```

---

## Contact

If you encounter any issues while using this code, please feel free to contact me. I will be happy to help.
