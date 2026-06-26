# AttCDCNet: Attention-Enhanced Chest Disease Classification Using X-Ray Images

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Overview
This repository contains the official implementation of **AttCDCNet**, an innovative deep learning model for diagnosing chest diseases (Pneumonia, Lung Opacity, COVID-19) from X-ray images. 

AttCDCNet enhances the standard DenseNet121 architecture by:
1. **Integrating an Attention Block:** Guides the model to focus on the most clinically relevant regions of the X-ray.
2. **Utilizing Focal Loss:** Directly addresses the severe class imbalance inherent in medical imaging datasets.
3. **Employing Depth-wise Convolutions:** Reduces the overall parameter count, creating a lighter, more hardware-efficient model without sacrificing accuracy.

## Repository Structure
```text
├── data/
│   ├── processed/          # Preprocessed tensors/images (ignored by Git)
│   └── raw/                # Raw X-ray images (ignored by Git)
├── docs/                   # Documentation and published papers
├── notebooks/              # Jupyter notebooks for EDA and visualization
├── src/
│   └── models/             # Source code for baseline models and AttCDCNet
├── .gitignore              # Protects repo from dataset bloat
├── README.md
└── requirements.txt        # Core dependencies


Dataset Setup
To reproduce the results, you will need the COVID-19 Radiography Dataset.

Download the dataset from its original source (e.g., Kaggle).

Extract the contents and place them into the data/raw/covid-19_radiography_dataset/ directory.


Installation
Clone the repository and install the required dependencies:

git clone [https://github.com/samiulhaq952/AttCDCNet-CXR.git](https://github.com/samiulhaq952/AttCDCNet-CXR.git)
cd AttCDCNet-CXR
pip install -r requirements.txt

Citation
If you find this code or our paper useful in your research, please consider citing:

@inproceedings{khater2025attcdcnet,
  title={Attcdcnet: Attention-enhanced chest disease classification using x-ray images},
  author={Khater, Omar H and Shuaibu, Abdullahi S and Haq, Sami Ul and Siddiqui, Abdul Jabbar},
  booktitle={2025 IEEE 22nd International Multi-Conference on Systems, Signals \& Devices (SSD)},
  pages={891--896},
  year={2025},
  organization={IEEE}
}
