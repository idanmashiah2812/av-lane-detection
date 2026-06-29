# AV Lane Detection

Real-time road lane detection and tracking using computer vision and state estimation.

## Features

- **Lane detection** via Canny edge detection + Probabilistic Hough Transform
- **Lane tracking** with a Kalman filter for temporal smoothing and prediction
- **Real-time overlay** drawn directly onto video frames

## Quick Start

```bash
pip install opencv-python numpy scipy
python main.py --path assets/car_lane_detection_simulation.mp4
```

Press **q** to quit.

## How It Works

The system processes video frame-by-frame through three stages:

1. **Predict** — the Kalman filter projects lane positions forward by `Δt`
2. **Detect** — `LaneDetector` extracts left/right lane boundaries via Hough lines
3. **Update** — detections are fed back to the Kalman filter to refine the estimate

LaneDetector
- Crops the frame below a configurable horizon
- Runs median blur + Canny edge detection
- Applies Hough Transform to find line segments
- Selects the left and right lane closest to the image centre

LaneTracker
- Wraps OpenCV's KalmanFilter with a constant-velocity model
- Tracks position and velocity for both lane endpoints (16-dimensional state)
- Configurable process and measurement noise

## Project Structure

| File | Purpose |
|------|---------|
| `main.py` | Entry point — parses args, runs the detect-track loop |
| `detect.py` | `LaneDetector` class — image processing and lane finding |
| `track.py` | `LaneTracker` class — Kalman filter for lane smoothing |
| `assets/` | Sample video files for testing |
| `TECHNICAL.md` | Full technical deep-dive and parameter reference |

## Parameters

### `LaneDetector(road_horizon)`

- `road_horizon` — Y-coordinate where the road begins (e.g. `180` for a 360px frame)

### `LaneTracker(num_lanes, process_noise_scale, measurement_noise_scale)`

- `num_lanes` — number of lane lines to track (default `2`)
- `process_noise_scale` — how much to trust the motion model (default `0.1`)
- `measurement_noise_scale` — how much to trust the detector (default `500`)

## Requirements

- Python 3.6+
- opencv-python
- numpy
- scipy

## License

MIT
