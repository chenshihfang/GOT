# :unicorn: Generic Object Tracking (GOT)

**Research on Robustness, Generalization, and Adaptability in Visual Tracking**

This repository presents a series of research toward advancing generic object tracking under challenging and dynamic visual conditions

The research investigates three complementary directions: **cross-modal test-time model adaptation, learning robust test-time adaptation, and automated visual prompting**, with the aim of addressing fundamental challenges in spatial intelligence, model generalization and adaptability, and target–distractor discrimination.  

🌐 [Research Website](https://chenshihfang.github.io/)

---

## 🔬 Research

### 🔥 GOT-Edit — ICLR 2026

**Geometry-Aware Generic Object Tracking via Online Model Editing**

[Paper & Project Page 👇](https://chenshihfang.github.io/GOT-EDIT)

GOT-Edit investigates reliable multimodal knowledge transfer for video perception through a cross-modal test-time adaptation framework

It introduces test-time model editing to integrate **3D geometric knowledge 🛰️** from VGGT/DA3 and **semantic representations 👁️** from DINO, enabling trackers to exploit complementary spatial and semantic information from streaming 2D video

This approach enhances spatial intelligence and supports generalization across diverse visual environments

#### 📊 Benchmark Results

Pretrained models and raw evaluation results:

- [Model and Result Archive 1](https://drive.google.com/drive/folders/1l0IuIkSHzVn0e93yWMO-ArQl0vyDRmVn?usp=sharing)
- [Model and Result Archive 2](https://drive.google.com/drive/folders/1vjDNXP6HDorD_8xdWkhaGAokT4aw1jel?usp=sharing)

| Dataset | Tracker | NPr | Suc | Pr | OP50 | OP75 |
|---|---|---:|---:|---:|---:|---:|
| NfS-30 | ToMP-50 | 84.00 | 66.86 | 80.58 | 84.36 | 53.50 |
| NfS-30 | PiVOT-L | 86.66 | 68.22 | 84.53 | 86.05 | 55.45 |
| NfS-30 | **GOT-Edit** | **87.47** | **71.12** | **86.64** | **89.30** | **59.83** |
| LaSOT | ToMP-50 | 77.98 | 67.57 | 72.24 | 79.79 | 65.06 |
| LaSOT | PiVOT-L | 84.68 | 73.37 | 82.09 | 85.64 | 75.18 |
| LaSOT | **GOT-Edit** | **85.08** | **75.31** | **83.17** | **86.13** | **77.52** |
| AVisT | ToMP-50 | 66.66 | 51.61 | 47.74 | 59.47 | 38.88 |
| AVisT | PiVOT-L | 81.20 | 62.18 | 65.55 | 73.25 | 55.46 |
| AVisT | **GOT-Edit** | **82.50** | **64.45** | **68.26** | **74.35** | **59.68** |
| OTB-100 | ToMP-50 | 85.98 | 70.07 | 90.83 | 87.83 | 57.79 |
| OTB-100 | PiVOT-L | 88.46 | 71.20 | 94.58 | 89.35 | 55.73 |
| OTB-100 | **GOT-Edit** | **91.47** | **74.96** | **97.42** | **93.02** | **63.22** |

**Evaluation Metrics**

- **Suc:** Success AUC
- **Pr:** Precision AUC
- **NPr:** Normalized Precision AUC
- **OP50 / OP75:** Overlap Precision at 0.50 / 0.75 thresholds

---

## 🛠️ Installation & Reproducibility

The implementation is built upon the [PyTracking](https://github.com/visionml/pytracking) framework. Familiarity with its tracking architecture and configuration system is recommended

### Prerequisites

The reference environment uses:

- CUDA 11.7
- PyTorch 2.0.0
- Anaconda / Miniconda

### 1. Clone the Repository

```bash
git clone https://github.com/chenshihfang/GOT.git
cd GOT
```

### 2. Install System Dependencies

```bash
sudo apt-get install libturbojpeg
```

### 3. Set Up the Environment

Run the installation script with your Anaconda installation path and the desired environment name

```bash
bash install_gotedit.sh /your_anaconda3_path/ gotedit
conda activate gotedit
```

### 4. Install Geometry Backbone Dependencies

Install Depth Anything 3:

```bash
cd /yourpath/GOT/pytracking/ltr/Depth-Anything-3/
python -m pip install -e . --no-deps
```

Other geometry backbones can be installed using their corresponding installation instructions

Return to the PyTracking directory:

```bash
cd /yourpath/GOT/pytracking/
```

### 5. Configure Dataset Paths

Follow the dataset setup instructions provided by [PyTracking](https://github.com/visionml/pytracking)

Configure the two `local.py` files:

- `ltr/admin/local.py`
- `pytracking/evaluation/local.py`

Update the dataset paths according to your local environment

### 6. Configure Model Checkpoints

Update the checkpoint paths in:

```text
ltr/models/backbone/resnet.py
```

This file contains the model loading configurations for both semantic and geometric backbones. Ensure that the corresponding pretrained checkpoint paths are correctly configured

---

## 🚀 Training & Evaluation

### 📈 Evaluate Tracking Performance

Run the evaluation script:

```bash
python evaluate_GOT_Edit_results.py
```

For GOT-10K and TrackingNet, refer to the official benchmark leaderboards under the tracker entries named **Edit** or **GOT-Edit**

NfS evaluation follows the protocol described in [PyTracking Issue #400](https://github.com/visionml/pytracking/issues/400)

### 🎯 Run the Tracker

```bash
CUDA_VISIBLE_DEVICES=0 python pytracking/run_experiment.py myexperiments_gotedit GOT_Edit --debug 0 --threads 1
```

### 🧠 Training

Navigate to the PyTracking directory:

```bash
cd GOT/pytracking/
```

Launch training using multiple GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python ltr/run_training_dsA.py tomp GOT-Edit_DA3_378
```

---

## 📚 Prior Research

The repository also includes versioned implementations and experimental resources for two complementary research projects, extending the investigation of adaptive visual tracking to self-supervised model adaptation and semantic visual prompting

### 🔥 GOT-JEPA — IEEE Transactions on Circuits and Systems for Video Technology, 2026

**Generic Object Tracking with Model Adaptation and Occlusion Handling using Joint-Embedding Predictive Architecture**

[Paper 👇](https://arxiv.org/abs/2602.14771) · [Code & Usage](https://github.com/chenshihfang/GOT/tree/84e9324317e4afe62c06b2c51a97563f79730a2e)

GOT-JEPA extends JEPA with a self-supervised pretraining framework that learns to predict task-specific tracker parameters for test-time adaptation under challenging visual conditions. This enables trackers to dynamically adapt to unseen targets and environments

It further incorporates **point tracking for object-level visibility estimation**, improving robustness to occlusion

**Models and Raw Results**

- [Model and Result Archive 1](https://drive.google.com/drive/folders/1fM0MKmMDTL7bmONtmaeVTVuEuf0cVryc?usp=sharing)
- [Model and Result Archive 2](https://drive.google.com/drive/folders/1ixG9UVb8ikcrBEi_IvCc8_6mCcbQJ1xm?usp=sharing)

### 🔥 PiVOT — IEEE Transactions on Multimedia, 2025

**Improving Visual Object Tracking Through Visual Prompting**

[Paper 👇](https://arxiv.org/abs/2409.18901) · [Code & Usage](https://github.com/chenshihfang/GOT/tree/c02e55fb2eeea087806e2f0b8dd75d67dfacd635)

PiVOT introduces an automated visual prompting framework for adaptive target–distractor discrimination in dynamic environments

Through **cross-model collaboration between CLIP and the tracker**, it leverages zero-shot contrastive knowledge to distinguish targets from distractors at test time, improving tracking robustness

**Raw Results**

- [Download Evaluation Results and Models](https://drive.google.com/drive/folders/1E0GUaat7rpBiqlRrfDpEgTXlD7GJEyQE?usp=sharing)

---

## 🙏 Acknowledgements

This project builds upon the [PyTracking](https://github.com/visionml/pytracking) framework. We acknowledge the original authors and contributors for providing the foundational tracking infrastructure

---

## 📖 Citation

If you find this repository or its research contributions useful, please consider citing the corresponding publications

**GOT-Edit — ICLR 2026**

```bibtex
@inproceedings{gotedit2026iclr,
  title     = {GOT-Edit: Geometry-Aware Generic Object Tracking via Online Model Editing},
  author    = {Chen, Shih-Fang and Chen, Jun-Cheng and Jhuo, I-Hong and Lin, Yen-Yu},
  booktitle = {Proc. Int. Conf. Learn. Represent. (ICLR)},
  year      = {2026}
}
```

**GOT-JEPA — IEEE TCSVT 2026**

```bibtex
@ARTICLE{TCSVT_GOT_JEPA,
  title   = {GOT-JEPA: Generic Object Tracking with Model Adaptation and Occlusion Handling using Joint-Embedding Predictive Architecture},
  author  = {Chen, Shih-Fang and Chen, Jun-Cheng and Jhuo, I-Hong and Lin, Yen-Yu},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  doi     = {10.1109/TCSVT.2026.3675005}
}
```

**PiVOT — IEEE TMM 2025**

```bibtex
@ARTICLE{TMM_PiVOT,
  title   = {Improving Visual Object Tracking Through Visual Prompting},
  author  = {Chen, Shih-Fang and Chen, Jun-Cheng and Jhuo, I-Hong and Lin, Yen-Yu},
  journal = {IEEE Transactions on Multimedia},
  year    = {2025},
  volume  = {27},
  pages   = {2682--2694},
  doi     = {10.1109/TMM.2025.3535323}
}
```

---

## 📬 Contact

**Shih-Fang Chen, Ph.D.**

- Email: csf.cs09@nycu.edu.tw
- Email: shihfang1207@gmail.com
- Website: https://chenshihfang.github.io/
