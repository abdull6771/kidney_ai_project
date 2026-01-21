# 🏥 Kidney & Tumor Segmentation AI

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-Medical_AI-purple?style=for-the-badge)](https://monai.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

A state-of-the-art **3D Deep Learning pipeline** designed to automatically segment kidneys and tumors from CT scans. Built with **PyTorch** and **MONAI**, adhering to modern MLOps practices.

![Dashboard Preview](dashboard.jpeg)

---

## 🌟 Key Features

- **🧠 Advanced AI Model:** 3D U-Net architecture optimized for volumetric medical image segmentation.
- **🔄 Robust Data Pipeline:** Automatic preprocessing including spacing normalization, orientation correction, and intensity clipping.
- **📊 Interactive Dashboard:** Streamlit-based frontend for real-time visualization of 3D scans and segmentation masks.
- **⚡ Fast Inference API:** Production-ready FastAPI backend for serving model predictions.
- **🛡️ Error Handling:** Automated data verification and corruption checks.

---

## 📂 Project Structure

```bash
kidney_ai_project/
├── data/                  # Dataset directory (created automatically)
│   ├── imagesTr/          # CT Scans (NIfTI format)
│   └── labelsTr/          # Segmentation Masks
├── download_data.py       # Script to fetch KiTS19 dataset
├── check_data.py          # Integrity checker for downloaded files
├── train.py               # Model training script
├── app.py                 # FastAPI backend
├── dashboard.py           # Streamlit frontend
├── model.py               # 3D U-Net Model definition
├── requirements.txt       # Project dependencies
└── README.md              # Documentation
```

---

## 🚀 Getting Started

### 1. Environment Setup

Clone the repository and set up your Python environment:

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

Download the **KiTS19** (Kidney Tumor Segmentation Challenge) dataset subset:

```bash
python download_data.py
```

> _Note: This script automatically handles file integrity checks and retries failed downloads._

### 3. Training the Model

Start the training pipeline. The model will save checkpoints to the `checkpoints/` directory.

```bash
python train.py
```

### 4. Running the Application

Launch the full stack application (Backend API + Frontend Dashboard):

**Step 1: Start the API Server**

```bash
uvicorn app:app --reload
```

**Step 2: Start the Dashboard (in a new terminal)**

```bash
streamlit run dashboard.py
```

---

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch, MONAI
- **Image Processing:** Nibabel, NumPy, Scikit-image
- **Web Frameworks:** FastAPI, Streamlit
- **Utilities:** TQDM (Progress bars), GloB

---

## 📜 Dataset

This project uses data from the [KiTS19 Challenge](https://github.com/neheller/kits19) (2019 Kidney and Kidney Tumor Segmentation Challenge). Only a subset is downloaded by default for demonstration purposes.

---

## 👨‍💻 Author

**Abdullahi Ahmad**  
[🌐 Portfolio](https://abdull6771.github.io/aahmad.github.io/)

---

Made with ❤️ for Medical AI Research.
