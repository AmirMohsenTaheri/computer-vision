# 👁️ Computer Vision Projects

A collection of my computer vision exercises and projects, covering both classical image processing and deep learning. Each project lives in its own folder with a dedicated README.

---

## 📌 Projects

| # | Project | Area | Main Tools | Highlights |
|---|---------|------|------------|------------|
| 1 | [Intel Image Classification](./intel-image-classification) | Deep Learning, Image Classification | TensorFlow, VGG16 | Transfer learning on 6 scene classes, ~92% test accuracy |
| 2 | [Document Scanner](./document-scanner) | Classical Computer Vision | OpenCV, NumPy | Corner detection, perspective correction, scan enhancement |

---

## 1. 🧠 Intel Image Classification using VGG16

Classifies natural scene images into six categories: **buildings, forest, glacier, mountain, sea, street**.

- VGG16 pretrained on ImageNet, with frozen convolutional layers and a custom classification head
- Data augmentation, `tf.data` input pipeline, `EarlyStopping` and `ReduceLROnPlateau`
- Dataset: [Intel Image Classification (Kaggle)](https://www.kaggle.com/datasets/puneet6060/intel-image-classification/data)

| Split | Accuracy | Loss |
|-------|----------|------|
| Train | ~98% | ~0.085 |
| Validation | ~98% | ~0.05 |
| Test | ~92% | ~0.2 |

➡️ [Project details](./intel-image-classification)

---

## 2. 📄 OpenCV Document Scanner

Detects a sheet of paper on a desk, flattens it and produces a clean black-and-white scan.

**Pipeline:** Resize → Grayscale → Gaussian blur → Canny → Dilation → Four-corner detection → Perspective warp → CLAHE → Adaptive thresholding

- Uses `convexHull` and `approxPolyDP`, with a `minAreaRect` fallback
- Saves intermediate debug images along with the final scan

➡️ [Project details](./document-scanner)

---

## 📂 Repository Structure

```text
.
├── intel-image-classification/
│   ├── <notebook>.ipynb
│   └── README.md
├── document-scanner/
│   ├── image/
│   ├── main.py
│   └── README.md
└── README.md
```

## 🚀 Getting Started

**Requirements:** Python 3.10+

```bash
git clone https://github.com/AmirMohsenTaheri/<repository-name>.git
cd <repository-name>
```

**Image classification:** download the dataset from Kaggle, update the dataset paths in the notebook, then run it.

```bash
pip install tensorflow numpy matplotlib jupyter
jupyter notebook
```

**Document scanner:** place your input image at `image/3.jpg` (or change `IMAGE_PATH`).

```bash
cd document-scanner
pip install opencv-python numpy
python main.py
```

## 🗺️ Roadmap

This repository will grow as I complete new exercises and projects.

## ✅ Contact

- **LinkedIn:** [amirmohsen-taheri](https://www.linkedin.com/in/amirmohsen-taheri)
- **GitHub:** [AmirMohsenTaheri](https://github.com/AmirMohsenTaheri)
- **Email:** amirmohsentaheri.k@gmail.com
