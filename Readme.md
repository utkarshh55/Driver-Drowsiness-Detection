# 🚗 Real-Time Driver Drowsiness Detection System

<p align="center">
  <b>An AI-powered Driver Monitoring System for Road Accident Prevention</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv" />
  <img src="https://img.shields.io/badge/MediaPipe-Face%20Landmark-orange" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch" />
</p>

## 📌 Overview

Driver fatigue and drowsiness are major factors contributing to road accidents. This project presents a real-time Driver Drowsiness Detection System that monitors a driver's facial features and eye conditions using computer vision and deep learning techniques.

The system uses a webcam to capture live video, detects facial landmarks, analyzes eye and mouth movements, and monitors indicators associated with driver fatigue.

By combining facial landmark analysis, Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), head-pose estimation, and CNN-based eye-state classification, the system aims to identify signs of drowsiness and provide timely alerts.

**Project Objective:** To develop an intelligent, real-time driver monitoring solution that can help reduce fatigue-related road accidents.

## ✨ Key Features

- Real-time driver monitoring through a webcam.
- Facial landmark detection using MediaPipe Face Landmarker.
- Detection of 478 facial landmarks.
- Eye Aspect Ratio (EAR) calculation for eye closure analysis.
- Mouth Aspect Ratio (MAR) analysis for yawning detection.
- Head-pose estimation for monitoring head movement.
- CNN-based eye-state classification using PyTorch.
- Temporal analysis of facial features for drowsiness monitoring.
- Visual representation of training and evaluation results.
- Designed for CPU-based inference.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Video capture and image processing |
| MediaPipe | Facial landmark detection |
| PyTorch | CNN-based eye-state classification |
| NumPy | Numerical computations |
| Matplotlib | Result visualization and plotting |
| TFLite / XNNPACK | CPU-based landmark inference |

## 🧠 System Architecture

The proposed system follows a computer vision-based driver monitoring pipeline.

```text
       Webcam Input
             |
             v
      Video Frame Capture
             |
             v
     Image Preprocessing
             |
             v
   MediaPipe Face Landmarker
             |
             v
    Facial Landmark Detection
             |
       +-----+------+
       |     |      |
       v     v      v
      EAR   MAR   Head Pose
       |     |      |
       +-----+------+
             |
             v
    CNN-Based Eye Classification
             |
             v
      Temporal Analysis
             |
             v
    Drowsiness Assessment
             |
             v
       Alert Generation
```

## 🔬 Methodology

### 1. Video Acquisition

The system captures real-time video frames through a webcam. The input video is processed frame by frame.

### 2. Facial Landmark Detection

MediaPipe Face Landmarker is used to identify facial landmarks.

The implementation uses 478 facial landmarks to analyze important facial regions, including the eyes and mouth.

### 3. Eye Aspect Ratio (EAR)

EAR is used to estimate whether the driver's eyes are open or closed.

The formula is:

\[
EAR = \frac{||P_2-P_6||+||P_3-P_5||}{2||P_1-P_4||}
\]

Where:

- P1 and P4 represent horizontal eye landmarks.
- P2, P3, P5 and P6 represent vertical eye landmarks.

A decrease in EAR may indicate eye closure.

### 4. Mouth Aspect Ratio (MAR)

MAR is used to analyze mouth opening and identify possible yawning behavior.

\[
MAR = \frac{||P_2-P_6||+||P_3-P_5||}{2||P_1-P_4||}
\]

A higher MAR value may indicate an open mouth or yawning.

### 5. Head-Pose Estimation

Facial landmark coordinates are analyzed to estimate head orientation and identify possible head-dropping behavior.

### 6. CNN-Based Eye Classification

A Convolutional Neural Network (CNN) implemented using PyTorch is used for eye-state classification.

The trained model is stored in:

`mrl_eye_cnn.pth`

### 7. Temporal Analysis and Drowsiness Assessment

Facial measurements and eye-state predictions are analyzed over consecutive frames to assess signs of drowsiness and reduce reliance on individual-frame predictions.

## 📂 Project Structure

```text
Drowsiness_Project/
│
├── main.py
├── evaluate_all.py
├── plot_ablation.py
├── plot_accuracy_curve.py
├── plot_training.py
├── record_test_videos.py
│
├── face_landmarker.task
├── mrl_eye_cnn.pth
│
├── ablation_comparison.png
├── result_visualization.png.png
├── system_accuracy_curve.png
├── training_validation_curve.png
│
├── Readme.md
└── .gitignore
```

**Note:** The dataset, test videos, and virtual environment are excluded from this repository to keep it lightweight.

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.13
- Git
- VS Code
- Webcam
- Windows 64-bit system (CPU-based inference)

### Step 1: Clone the Repository

```bash
git clone https://github.com/utkarshh55/Driver-Drowsiness-Detection.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Driver-Drowsiness-Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

Install the required libraries:

```bash
pip install opencv-contrib-python mediapipe torch torchvision numpy matplotlib
```

### Step 5: Run the Application

Connect your webcam and execute:

```bash
python main.py
```

**Note:** The trained CNN model (`mrl_eye_cnn.pth`) and MediaPipe model (`face_landmarker.task`) must be available in the project directory. The exact dependency versions should match the development environment.

## 📊 Experimental Setup

The project was developed and tested in a Windows 64-bit CPU-based environment.

| Parameter | Configuration |
|---|---|
| Operating System | Windows 64-bit |
| Python Version | 3.13 |
| MediaPipe | 1.2.3 |
| OpenCV | 5.1.0.95 |
| CNN Framework | PyTorch |
| Inference | CPU |
| Webcam Resolution | 640 × 480 |
| Face Landmarks | 478 |

### Dataset and Evaluation

The development evaluation included four labeled video clips of approximately 10 seconds each.

| Class | Samples |
|---|---:|
| Alert | 607 |
| Drowsy | 606 |
| **Total** | **1,213** |

The dataset and test video files are maintained locally and are not included in this public repository.

## 📈 Results and Visualizations

The project includes visualizations generated during model training and evaluation.

### Training and Validation Curve

![Training and Validation Curve](training_validation_curve.png)

### System Accuracy Curve

![System Accuracy Curve](system_accuracy_curve.png)

### Ablation Comparison

![Ablation Comparison](ablation_comparison.png)

### Result Visualization

![Result Visualization](result_visualization.png.png)

**Note:** Quantitative performance metrics such as accuracy, precision, recall, F1-score, and inference latency should be reported after final evaluation.

## 🚀 Future Enhancements

- Improve detection robustness under different lighting conditions.
- Optimize real-time inference performance.
- Improve detection under different head orientations.
- Evaluate performance on larger and more diverse datasets.
- Integrate audio-based warning mechanisms.
- Explore deployment on embedded platforms.
- Extend the system for practical driver-assistance applications.

## 👨‍💻 Author

**Utkarsh Sharma**

B.Tech Computer Science and Engineering  
Galgotias University

- GitHub: [@utkarshh55](https://github.com/utkarshh55)
- LinkedIn: [Utkarsh Sharma](https://www.linkedin.com/in/utkarsh-sharma-1252622a8/)

## 📄 License

No license has currently been specified for this repository. All rights are reserved by the author unless a license is added.

---

<p align="center">
  <b>Real-Time Driver Drowsiness Detection for Safer Roads 🚗</b>
</p>
