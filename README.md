# 
Smart AI-Based Crowd Monitoring and Abnormality Detection System in Real-Time Video Surveillance — Hybrid Edge AI Crowd Monitoring System

<p align="center">
  <img src="https://img.shields.io/badge/IEEE-ITS%202025-blue?style=for-the-badge&logo=ieee&logoColor=white"/>
  <img src="https://img.shields.io/badge/YOLOv8-Computer%20Vision-00FFFF?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Raspberry%20Pi-4B-A22846?style=for-the-badge&logo=raspberry-pi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

> **Published at IEEE ITS 2025** — A real-time hybrid edge AI system for crowd monitoring, anomaly detection, and density analysis deployed entirely on Raspberry Pi 4B.

---

## 📌 Overview

Smart AI-Based Crowd Monitoring and Abnormality Detection System in Real-Time Video Surveillance is a complete edge AI pipeline that detects, tracks, and analyses crowd behaviour in real time — without any cloud dependency. Everything runs locally on a Raspberry Pi 4B, making it fast, private, and deployable anywhere.

---

## ✨ Features

- 🎯 **Real-time person detection** using YOLOv8-s optimised for edge hardware
- 👣 **Multi-object tracking** using ByteTrack with persistent Track IDs
- 🚨 **Anomaly detection** using Isolation Forest — flags crowd surges, loitering, stampede risk
- 🌊 **Optical flow** using Lucas-Kanade — motion trails and direction vectors
- 🔥 **Live heatmap** — crowd density overlay with decay
- 📊 **CrowdGuard Dashboard** — React frontend served via Flask REST API
- 📡 **WebSocket support** — real-time data streaming to dashboard
- ⚡ **ONNX export** — 2x faster inference on ARM CPU

---

## 🏗️ System Architecture

```
[Pi Camera / USB Webcam]
         ↓
[Raspberry Pi 4B — Edge Device]
    ├── YOLOv8-s       → Person detection
    ├── ByteTrack      → Multi-object tracking
    ├── Isolation Forest → Anomaly detection
    ├── Optical Flow   → Motion analysis
    ├── Heatmap        → Crowd density map
    └── Flask REST API → Serves live data
         ↓
[WiFi Network]
         ↓
[CrowdGuard React Dashboard — any browser]
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Person Detection | YOLOv8-s (Ultralytics) |
| Object Tracking | ByteTrack |
| Anomaly Detection | Isolation Forest (sklearn) |
| Motion Analysis | Lucas-Kanade Optical Flow (OpenCV) |
| Crowd Heatmap | Gaussian blur + COLORMAP_JET |
| Backend API | Flask (Python) |
| Frontend Dashboard | React.js |
| Edge Hardware | Raspberry Pi 4B (4GB RAM) |
| Model Optimisation | ONNX Export |

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install ultralytics opencv-python flask scikit-learn numpy
```

### Run on Raspberry Pi
```bash
git clone https://github.com/SAM-WESLEY/crowdguard-edge-ai
cd crowdguard-edge-ai
python crowd_monitor.py
```

### Access Dashboard
Open any browser on the same WiFi network:
```
http://<raspberry-pi-ip>:5000
```

---

## 📊 Performance (Raspberry Pi 4B)

| Model | Input Size | FPS | Accuracy |
|-------|-----------|-----|----------|
| YOLOv8-s | 640x640 | ~8 FPS | High |
| YOLOv8-s (ONNX) | 320x320 | ~15 FPS | Good |
| YOLOv8n | 320x320 | ~20 FPS | Moderate |

---

## 🎛️ Keyboard Controls

| Key | Action |
|-----|--------|
| `H` | Toggle heatmap on/off |
| `R` | Reset heatmap |
| `ESC` | Quit |

---

## 📄 Research Paper

This project was published at **IEEE International Conference on Intelligent Transportation Systems (ITS) 2025**.

**Title:** Hybrid Edge AI Crowd Monitoring System using YOLOv8, ByteTrack and Isolation Forest on Raspberry Pi 4B

**Authors:** Sam Wesley S et al.

---

## 🗂️ Project Structure

```
crowdguard-edge-ai/
├── crowd_monitor.py          # Main detection + optical flow + heatmap
├── crowd_monitor_basic.py    # Basic version (YOLO only)
├── requirements.txt
├── models/
│   └── yolov8s.onnx          # Optimised ONNX model
├── dashboard/
│   └── index.html            # React dashboard
└── README.md
```

---

## 📬 Contact

**Sam Wesley S**
📧 samwesley@karunya.edu.in
🔗 [LinkedIn](https://linkedin.com/in/samwesleys)

---

<p align="center">If this project helped you, please give it a ⭐</p>
