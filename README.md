# 🚗 Autonomous Vehicle Lane Tracking

A real-time, CPU-optimized road lane tracker that combines **Computer Vision** (Hough Transform for line detection) with **State Estimation** (Kalman Filter for temporal smoothing and prediction). 

The system processes video dashcam footage frame-by-frame, detects lane boundaries using classical computer vision techniques, and tracks them smoothly across frames without the need for heavy machine learning models or a dedicated GPU.

---

## 📑 Table of Contents
1. [System Overview](#1-system-overview)
2. [Detection Module](#2-detection-module)
3. [Tracking Module](#3-tracking-module)
4. [Data Flow](#4-data-flow)
5. [Installation & Usage](#5-installation--usage)
6. [Parameter Reference](#6-parameter-reference)

---

## 1. 🏗️ System Overview

The pipeline operates in a continuous loop for every frame of the input video:

```text
┌──────────────┐    ┌──────────────────┐    ┌──────────────┐
│  Video File  │───▶│  LaneDetector    │───▶│ LaneTracker  │
│  (frame by   │    │  (per-frame CV)  │    │ (Kalman FB)  │
│   frame)     │    └──────────────────┘    └──────┬───────┘
└──────────────┘                                   │
                                                   ▼
                                            ┌──────────────┐
                                            │ Visualisation│
                                            │ (overlay +   │
                                            │  imshow)     │
                                            └──────────────┘
