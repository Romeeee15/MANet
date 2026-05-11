# **MANet: Modality-Aware Network for Unpaired Mixed-Modality Esophageal Lesion Segmentation**

## **Overview**

This repository provides the official implementation of **MANet** (Modality-Aware Network), a novel framework for unpaired mixed-modality esophageal lesion segmentation in endoscopic images.

Early diagnosis of esophageal cancer via endoscopic screening is critical, especially when combining multiple imaging modalities (White-Light Endoscopy, Narrow-Band Imaging, and Iodine Staining) to capture comprehensive macroscopic features and infer pathological cues. However, real-world clinical practice typically generates **unpaired mixed-modality data streams** characterized by severe spatial displacement and modality heterogeneity. Existing multi-modal segmentation models that force such heterogeneous data into a shared latent space often suffer from cross-modal feature interference and representation degradation.

Inspired by the clinical diagnostic workflow, MANet formulates the segmentation process as a **modality-prior-guided cognitive loop**. The architecture explicitly extracts spatial priors via an independent **Auxiliary Modality Recognition Module (AMRM)**, which are then systematically injected through **Aux-Fusion Block (AFB)** for conditional feature calibration and a **Prior-Conditioned Modulation Block (PCMB)** at the bottleneck for deep representation demodulation. During decoding, **Prior-Driven Up Block (PDUB)** progressively refine high-frequency topological details to accurately recover lesion margins.

On our in-house multi-modal dataset **EsophagealSEG**, MANet surpasses state-of-the-art methods, achieving relative improvements of **0.61% in mDSC** and **0.55% in mIoU**. MANet also demonstrates strong generalization on three public gastrointestinal benchmarks: CVC-ClinicDB, Kvasir-SEG, and ETIS-LaribPolypDB.

## **Requirements**

### **Hardware**
- **GPU**: NVIDIA GPU with CUDA support (e.g., NVIDIA RTX 4090 or higher recommended).

### **Software**
- **Python**: 3.8
- **PyTorch**: 1.11.0+cu113
- **CUDA**: 11.3
- **Dependencies**: All required libraries are listed in `requirements.txt`.

To install the dependencies, run the following command:
```bash
pip install -r requirements.txt
```

> **Important**: This project requires `mmcv-full` (compiled version with CARAFE ops). The pre-built wheel included in `requirements.txt` targets CUDA 11.3 + PyTorch 1.11. For other CUDA/PyTorch combinations, follow the [official mmcv installation guide](https://mmcv.readthedocs.io/en/latest/get_started/installation.html) to install the matching version.

---

## **Pretrained Weights**

Place the following pretrained weights in the `pretrained/` directory:

| Filename | Description |
|---|---|
| `AMRM.pth` | Weights of the Auxiliary Modality Recognition Module (AMRM) pretrained on the EsophagealSEG dataset for the modality classification task (WLE / NBI / IS) |
| `MANet-EsophagealSEG.pth` | Weights of the full MANet model trained on the EsophagealSEG dataset for lesion segmentation |

The above pretrained weights can be downloaded from [Google Drive](https://drive.google.com/drive/folders/11_bmDZzffdSMgVEbIccZVM7qfRlmsK6q?usp=drive_link).

---

## **Dataset**

### **EsophagealSEG Dataset**
Our in-house multi-modal esophageal endoscopy dataset contains White-Light Endoscopy (WLE), Narrow-Band Imaging (NBI), and Iodine Staining (IS) images with pixel-level segmentation annotations across 4 pathological categories. This dataset is available upon reasonable request from the corresponding authors.

Update the `root_path` for `EsophagealSEG` in `train.py` to point to your local EsophagealSEG directory:
```python
'EsophagealSEG': {
    'root_path': '/your/path/to/EsophagealSEG/',
    'num_classes': 4,
},
```

### **Kvasir-SEG Dataset**
Publicly accessible. Download from the [official website](https://datasets.simula.no/kvasir-seg/) and update the corresponding `root_path` in `train.py`.

### **CVC-ClinicDB Dataset**
Publicly accessible. Download from the [official website](https://polyp.grand-challenge.org/CVCClinicDB/) and update the corresponding `root_path` in `train.py`.

### **ETIS-LaribPolypDB Dataset**
Publicly accessible. Download from the [official website](https://drive.google.com/drive/folders/10QXjxBg7L6vWhFHYDnFAFJxP7HQPpBSD) and update the corresponding `root_path` in `train.py`.

---

## **Training**

To train the MANet model, use the provided script:
```bash
bash train.sh
```

---

## **Evaluation**

To evaluate the performance of the trained model, run the following command:
```bash
bash test.sh
```

Evaluation metrics reported: Dice, mIoU, Pixel Accuracy, Precision, Recall, F1-Score, and MAE.

---

## **Visualization**

To generate and save prediction visualizations:
```bash
bash vis.sh
```

---

## **Citation**

If you use MANet in your research, please cite our paper:
```bibtex
@article{manet2025,
  title={MANet: Modality-Aware Network for Unpaired Mixed-Modality Esophageal Lesion Segmentation},
  author={},
  journal={},
  year={2025}
}
```

If you use the public benchmark datasets, please also cite:

**Kvasir-SEG**:
```bibtex
@inproceedings{jha2019kvasir,
  title={Kvasir-seg: A segmented polyp dataset},
  author={Jha, Debesh and Smedsrud, Pia H and Riegler, Michael A and Halvorsen, P{\aa}l and De Lange, Thomas and Johansen, Dag and Johansen, H{\aa}vard D},
  booktitle={International conference on multimedia modeling},
  pages={451--462},
  year={2019},
  organization={Springer}
}
```

**CVC-ClinicDB**:
```bibtex
@article{bernal2015wmcvc,
  title={WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians},
  author={Bernal, Jorge and S{\'a}nchez, F Javier and Fern{\'a}ndez-Esparrach, Gloria and Gil, Debora and Rodr{\'\i}guez, Cristina and Vilari{\~n}o, Fernando},
  journal={Computerized medical imaging and graphics},
  volume={43},
  pages={99--111},
  year={2015},
  publisher={Elsevier}
}
```

**ETIS-LaribPolypDB**:
```bibtex
@article{vazquez2017benchmarketis,
  title={A benchmark for endoluminal scene segmentation of colonoscopy images},
  author={V{\'a}zquez, David and Bernal, Jorge and S{\'a}nchez, F Javier and Fern{\'a}ndez-Esparrach, Gloria and L{\'o}pez, Antonio M and Romero, Adriana and Drozdzal, Michal and Courville, Aaron},
  journal={Journal of healthcare engineering},
  volume={2017},
  number={1},
  pages={4037190},
  year={2017},
  publisher={Wiley Online Library}
}
```
