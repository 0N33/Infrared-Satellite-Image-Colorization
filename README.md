# 🛰️ Infrared Satellite Image Colorization

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A deep learning-based pipeline designed to intelligently colorize infrared (IR) and thermal satellite imagery. By translating single-channel IR spectrum data into approximated visible light (RGB) representations, this tool enhances human interpretability for geographical, meteorological, and environmental analysis.

---

## ✨ Features

- **Advanced Deep Learning Architecture**: Utilizes PyTorch to accurately map infrared intensity to realistic terrain and cloud colors.
- **Client-Server Separation**: 
  - `server.py`: A robust backend inference API for handling model predictions.
  - `app.py`: A lightweight frontend application for easy image uploading and visualization.
- **Comprehensive Evaluation**: Built-in test suites (`tests/`) and designated environments for validation (`results_test/`, `checkpoints_test/`).
- **Research Ready**: Accompanied by full technical reports and presentation slides.

---

## 📂 Repository Structure

```text
├── .venv/                      # Virtual environment (Git ignored)
├── checkpoints/                # Primary model weights (.pth) (Git ignored)
├── checkpoints_test/           # Testing model weights (Git ignored)
├── data/                       # Sample IR satellite inputs and datasets
├── frontend/                   # Frontend assets and components
├── results_test/               # Output directory for evaluation samples
├── src/                        # Core model architecture and training scripts
├── tests/                      # Unit testing and pipeline verification
├── app.py                      # User Interface / Frontend execution
├── server.py                   # Backend inference server
├── requirements.txt            # Python dependencies
├── IR_Colorization_Presentation.pdf
└── IR_Colorization_Technical_Report.pdf
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/0N33/Infrared-Satellite-Image-Colorization.git
cd Infrared-Satellite-Image-Colorization
```

### 2. Set Up the Environment
It is highly recommended to use a virtual environment to manage dependencies:
```bash
python -m venv .venv

# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Model Checkpoints
> **Note:** Due to GitHub's file size limits, the large `.pth` model weights are not hosted directly in this repository. 
You will need to place your pre-trained model files (`color_model_latest.pth`) into the `checkpoints/` directory before running the inference servers.

---

## 💻 Usage

The project is split into a backend inference server and a frontend UI.

**1. Start the Backend Server**
Open a terminal and start the inference API:
```bash
python server.py
```

**2. Start the Frontend Application**
Open a second terminal window, ensure your virtual environment is activated, and run:
```bash
python app.py
```
*(If `app.py` is built with Streamlit, use `streamlit run app.py` instead).*

---

## 🔬 Testing

To verify the pipeline and ensure the model architecture is functioning correctly before full deployment, run the test suite:
```bash
python -m pytest tests/
```

---

## 👨‍💻 Author

**Piyush Kumar Singh**  
*Information Technology, NIT Raipur*  
[GitHub Profile](https://github.com/0N33)

---

## 📄 License
This project is open-source and available under the MIT License.
