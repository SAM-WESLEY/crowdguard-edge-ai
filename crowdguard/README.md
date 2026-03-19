# CrowdGuard — Smart AI-Based Crowd Monitoring and Abnormality Detection System

<p align="center">
  <img src="https://img.shields.io/badge/IEEE-ITS%202025-blue?style=for-the-badge&logo=ieee&logoColor=white"/>
  <img src="https://img.shields.io/badge/YOLOv8-Computer%20Vision-00FFFF?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Raspberry%20Pi-4B-A22846?style=for-the-badge&logo=raspberry-pi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

> **Published at IEEE ITS 2025** — A real-time hybrid edge AI system for crowd monitoring, anomaly detection, optical flow tracking, and density heatmap analysis — deployed entirely on Raspberry Pi 4B without any cloud dependency.

---

## 📌 Overview

CrowdGuard is a complete edge AI pipeline that detects, tracks, and analyses crowd behaviour in real-time video surveillance. The system combines state-of-the-art computer vision models with classical machine learning for anomaly detection — all running locally on a Raspberry Pi 4B.

---

## ✨ Key Features

- 🎯 **Real-time person detection** — YOLOv8-s optimised for edge hardware
- 👣 **Multi-object tracking** — ByteTrack with persistent Track IDs across frames
- 🚨 **Abnormality detection** — Isolation Forest flags crowd surges, loitering, stampede risk
- 🌊 **Optical flow analysis** — Lucas-Kanade motion trails and direction vectors
- 🔥 **Live crowd density heatmap** — Gaussian blur overlay with temporal decay
- 📊 **CrowdGuard Web Dashboard** — Real-time React frontend via Flask REST API
- ⚡ **ONNX model export** — 2x faster inference on ARM CPU
- 🎛️ **Interactive controls** — Toggle heatmap, reset, keyboard shortcuts

---

## 🏗️ System Architecture

```
[Pi Camera / USB Webcam]
         ↓
[Raspberry Pi 4B — Edge Device]
    ├── YOLOv8-s         →  Person detection (every frame)
    ├── ByteTrack        →  Multi-object tracking with IDs
    ├── Isolation Forest →  Abnormality / anomaly detection
    ├── Optical Flow     →  Motion analysis (Lucas-Kanade)
    ├── Heatmap Engine   →  Crowd density visualisation
    └── Flask REST API   →  Serves live JSON data + dashboard
              ↓
       [WiFi Network]
              ↓
  [CrowdGuard Web Dashboard]
  (accessible from any browser)
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Person Detection | YOLOv8-s (Ultralytics) |
| Object Tracking | ByteTrack |
| Abnormality Detection | Isolation Forest (Scikit-learn) |
| Motion Analysis | Lucas-Kanade Optical Flow (OpenCV) |
| Crowd Heatmap | Gaussian blur + COLORMAP_JET |
| Backend API | Flask (Python) |
| Frontend Dashboard | HTML + Chart.js |
| Edge Hardware | Raspberry Pi 4B (4GB RAM) |
| Model Optimisation | ONNX Export |

---

## 📁 Project Structure

```
CrowdGuard/
├── crowd_monitor.py        # Main pipeline — detection + tracking + anomaly + flow + heatmap
├── requirements.txt        # Python dependencies
├── .gitignore
├── dashboard/
│   └── index.html          # Web dashboard (Chart.js live graph)
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/SAM-WESLEY/CrowdGuard
cd CrowdGuard
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run on Raspberry Pi (or any machine with camera)
```bash
python crowd_monitor.py
```

### 4. Open the dashboard
On any device connected to the same WiFi network:
```
http://<your-device-ip>:5000
```

---

## 📊 Performance on Raspberry Pi 4B

| Configuration | Input Size | FPS | Notes |
|---|---|---|---|
| YOLOv8-s (PyTorch) | 640×640 | ~8 FPS | High accuracy |
| YOLOv8-s (ONNX) | 320×320 | ~15 FPS | Recommended |
| YOLOv8n (PyTorch) | 320×320 | ~20 FPS | Fastest |

---

## 🎛️ Keyboard Controls

| Key | Action |
|---|---|
| `H` | Toggle heatmap overlay on/off |
| `R` | Reset heatmap accumulator |
| `ESC` | Quit application |

---

## 📊 Dashboard Features

- Live people count with real-time graph
- Crowd status — SAFE / ALERT
- Anomaly detection indicator
- FPS display
- Auto-reconnect when offline

---

## 📄 Research Publication

> **Title:** Smart AI-Based Crowd Monitoring and Abnormality Detection System in Real-Time Video Surveillance
>
> **Conference:** IEEE International Conference on Intelligent Transportation Systems (ITS) 2025
>
> **Authors:** Sam Wesley S et al.
>
> **Institution:** Karunya Institute of Technology and Sciences, Coimbatore, India

---

## 🔮 Future Improvements

- [ ] MQTT integration for IoT alert broadcasting
- [ ] Multi-camera support
- [ ] Cloud dashboard (AWS IoT Core)
- [ ] Zone-based crowd counting
- [ ] Mobile alert notifications

---

## 📬 Contact

**Sam Wesley S**
📧 samwesley@karunya.edu.in
🔗 [LinkedIn](https://linkedin.com/in/samwesleys)
🐙 [GitHub](https://github.com/SAM-WESLEY)

---

<p align="center">
  <i>Built with ❤️ at Karunya Institute of Technology and Sciences</i>
</p>

<p align="center">If this project helped you, please give it a ⭐</p>
