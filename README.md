# RTFusionNet


**Radar-Thermal Fusion for Navigation in Low-Visibility Conditions**  
Sifat Zina Karim, Mars MacClain, Piyush Chaudhury, Ayan Islam, Sabyasachi Biswas, Lalita Dabbiru, John E. Ball  
Department of Electrical and Computer Engineering, Mississippi State University

---

## Overview

This repository contains the code and documentation for a two-stream convolutional fusion architecture that classifies humans and vehicles using paired 2D range-Doppler radar spectrograms and FLIR A400 thermal camera frames. The work addresses real-world limitations of single-sensor systems in defense and surveillance scenarios — radar alone suffers from classification ambiguity, while cameras degrade under low light, smoke, and fog.

Two fusion strategies are evaluated on an 8-class dataset collected at Mississippi State University:

- **Data-level fusion** — thermal and radar inputs are concatenated along the channel axis before any learning occurs (~111K parameters, **78.0%** validation accuracy)
- **Feature-level fusion** — parallel CNN branches extract modality-specific representations before merging (~255K parameters, **74.2%** validation accuracy)

Results demonstrate that data-level fusion is more stable and generalizes better under imperfect temporal synchronization conditions, which is a direct consequence of radar frame dropping during collection.

---

## Repository Structure

```
radar-thermal-fusion-nav/
├── simple_dataset_splitfirst.py
├── tf_fusion_splitfirst.py
├── conf.py
├── time_stamp.py
├── figures/
│   ├── architecture.png
│   ├── training_curves.png
│   ├── stability_analysis.png
│   └── performance_summary.png
└── README.md
```

---

## Dataset

Data was collected using a custom trolley-mounted platform with a **FLIR A400 thermal camera** (320×240 px, 7.5–14 µm) and a **Texas Instruments AWR2243 FMCW radar** (4 RX, 1 TX; 255 chirps × 256 ADC samples per frame). Range-Doppler spectrograms were generated from raw IQ data using a 2D STFT with a Hanning window, producing 128×128 px input frames.

### Classes (8 total)

| # | Class | Type |
|---|-------|------|
| 1 | Monster Truck | Vehicle |
| 2 | McLaren Sports Car | Vehicle |
| 3 | Small Buggy (Bugatti) | Vehicle |
| 4–7 | Four human subjects | Human |
| 8 | Environment | Static background |

### Temporal Pairing

A **split-first, nearest-neighbor timestamp pairing** strategy is used to avoid data leakage. Each modality is split into train/val/test independently before pairing. Pairs with |Δt| > 117 ms (p95 threshold across 1,148 pairs) are discarded. Median Δt across all accepted pairs is 51.3 ms.

---

## Models

### Data-Level Fusion (~111K parameters)

Thermal (1-ch) and radar (3-ch) inputs are concatenated into a 128×128×4 tensor. A single lightweight CNN processes the fused input through three convolutional blocks (32 → 64 → 128 filters, 3×3 kernels, BN + ReLU + MaxPool + Dropout=0.15), followed by global average pooling and a softmax classifier over 8 classes.

### Feature-Level Fusion (~255K parameters)

Two parallel branches with identical block structure process thermal and radar inputs independently. Their global-average-pooled feature vectors are concatenated into a 256-dim joint representation, then classified via a dense layer and softmax.

Both models are trained with Adam (lr=1×10⁻⁴), sparse categorical cross-entropy loss, batch size 4, and 20 epochs. Best checkpoint saved by validation loss.

---

## Results

| Fusion Strategy | Parameters | Train Accuracy | Val Accuracy |
|-----------------|-----------|----------------|--------------|
| Data-level | ~111K | 58.4% | **78.0%** |
| Feature-level | ~255K | 69.1% | 74.2% |

Data-level fusion achieves better generalization despite lower training accuracy, owing to its robustness to imperfect temporal pairing — both modalities are merged before any learning occurs, making the network less sensitive to frame-level misalignment noise.

---

## Installation

```bash
git clone https://github.com/<your-username>/radar-thermal-fusion-nav.git
cd radar-thermal-fusion-nav
pip install -r requirements.txt
```

**Requirements**: Python 3.8+, TensorFlow 2.x, NumPy, OpenCV, Matplotlib, SciPy

---

## Usage

**1. Preprocess radar IQ data into spectrograms:**
```bash
python src/preprocessing/radar_to_spectrogram.py --input data/raw/radar/ --output data/processed/radar/
```

**2. Pair thermal and radar frames:**
```bash
python src/preprocessing/pair_modalities.py --thermal data/processed/thermal/ --radar data/processed/radar/ --output data/paired/ --max_dt 117
```

**3. Train a model:**
```bash
python src/training/train.py --fusion_type data_level --epochs 20 --batch_size 4 --lr 1e-4
python src/training/train.py --fusion_type feature_level --epochs 20 --batch_size 4 --lr 1e-4
```

**4. Evaluate:**
```bash
python src/training/evaluate.py --checkpoint checkpoints/best_model.h5 --fusion_type data_level
```

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{karim2025radarThermal,
  title     = {Radar-Thermal Fusion for Navigation in Low-Visibility Conditions},
  author    = {Karim, Sifat Zina and MacClain, Mars and Chaudhury, Piyush and Islam, Ayan and Biswas, Sabyasachi and Dabbiru, Lalita and Ball, John E.},
  booktitle = {Proceedings of SPIE},
  year      = {2025},
  organization = {Mississippi State University}
}
```

---

## Acknowledgment

This work is funded by the U.S. Army Engineer Research and Development Center (ERDC), Cooperative Agreement W912HZ-20-BAA-01.

---

## Future Work

- Recollect data with hardware trigger / shared clock for stricter temporal synchronization (target: 1:1 thermal-to-radar frame ratio per class)
- Sequence-level modeling to exploit motion patterns across frames
- Attention modules and transformer-based fusion for more complex datasets
- Hyperparameter search and momentum tuning

---

## License

This repository is released for research purposes. Contact the authors for licensing inquiries.
