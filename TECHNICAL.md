# Lane Tracking — End-to-End Technical Document

A real-time road lane tracker that combines **computer vision** (Hough Transform for line detection) with **state estimation** (Kalman Filter for temporal smoothing and prediction). The system processes a video frame-by-frame, detects lane boundaries, and tracks them smoothly across frames.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Detection Module — `LaneDetector`](#2-detection-module---lanedetector)
   - [2.1 Preprocessing Pipeline](#21-preprocessing-pipeline)
   - [2.2 Hough Transform (Line Detection)](#22-hough-transform-line-detection)
   - [2.3 Coordinate Remapping](#23-coordinate-remapping)
   - [2.4 Lane Selection Logic](#24-lane-selection-logic)
   - [2.5 Line Extension](#25-line-extension)
3. [Tracking Module — `LaneTracker`](#3-tracking-module---lanetracker)
   - [3.1 Kalman Filter Fundamentals](#31-kalman-filter-fundamentals)
   - [3.2 State and Measurement Design](#32-state-and-measurement-design)
   - [3.3 Noise Models](#33-noise-models)
   - [3.4 Filter Lifecycle](#34-filter-lifecycle)
4. [Orchestration — `main.py`](#4-orchestration---mainpy)
5. [Data Flow Diagram](#5-data-flow-diagram)
6. [Parameter Reference](#6-parameter-reference)
7. [Dependencies and Requirements](#7-dependencies-and-requirements)

---

## 1. System Overview

```
┌──────────────┐    ┌──────────────────┐    ┌──────────────┐
│  Video File  │───▶│  LaneDetector    │───▶│ LaneTracker  │
│  (frame by   │    │  (per-frame CV)  │    │ (Kalman FB)  │
│   frame)     │    └──────────────────┘    └──────┬───────┘
└──────────────┘                                   │
                                                   ▼
                                            ┌──────────────┐
                                            │  Visualisation│
                                            │  (overlay +   │
                                            │   imshow)     │
                                            └──────────────┘
```

Each frame follows this loop:

1. Compute elapsed time `dt` since the previous frame.
2. **Predict** — the Kalman filter projects the current state forward by `dt`, producing expected lane positions for this frame.
3. **Detect** — the Hough-based detector extracts left and right lane boundaries from the raw frame.
4. **Draw** — the predicted lanes are overlaid on the frame.
5. **Update** — the detector's output (if valid) is fed back to the Kalman filter to correct the state estimate.
6. **Display** — the annotated frame is shown in a window.

---

## 2. Detection Module — `LaneDetector`

File: `detect.py`

### 2.1 Preprocessing Pipeline

```
┌─────────┐    ┌──────────┐    ┌────────┐    ┌───────┐
│ BGR →   │───▶│ ROI Crop │───▶│ Median│───▶│ Canny │
│ Gray    │    │(horizon  │    │ Blur  │    │ Edge  │
│         │    │ to bottom│    │ (k=5) │    │Detect │
└─────────┘    └──────────┘    └────────┘    └───────┘
```

#### 2.1.1 Grayscale

`cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)` — standard luminance conversion.

#### 2.1.2 Region of Interest (ROI)

The upper portion of the frame (sky, distant scenery) contains no lane information and only adds noise. The ROI is defined as rows `[road_horizon : frame_height)` and all columns.

The `road_horizon` parameter is a Y-coordinate (pixel row) that separates the road from the sky. For a 360 pixel high frame, a value of `180` means only the lower half is processed.

#### 2.1.3 Median Blur

`cv2.medianBlur(roi, 5)` — replaces each pixel with the median value in a 5×5 neighbourhood. This removes salt-and-pepper noise while preserving edges better than a Gaussian blur. Important because Canny edge detection is sensitive to noise.

#### 2.1.4 Canny Edge Detection

`cv2.Canny(blurred, 60, 120)` — a multi-stage edge detector:
1. **Gaussian smoothing** (internal).
2. **Gradient computation** — Sobel operators give magnitude and direction.
3. **Non-maximum suppression** — thins edges to one-pixel wide.
4. **Double thresholding** — edges above `120` are "strong", below `60` are discarded, values in between are kept only if adjacent to a strong edge. This produces a binary edge map.

### 2.2 Hough Transform (Line Detection)

#### 2.2.1 Standard Hough Transform (fallback)

The standard Hough transform detects lines by mapping each edge pixel `(x, y)` to a sinusoid in Hough space `(ρ, θ)` where:

```
ρ = x·cos(θ) + y·sin(θ)
```

Every edge pixel votes for all `(ρ, θ)` pairs it could belong to. Peaks in the accumulator correspond to detected lines.

The result is infinite lines defined by `(ρ, θ)`. The method `_run_standard_hough` converts each to a finite segment long enough to span the frame:

```
a = cos(θ), b = sin(θ)
x0 = a·ρ, y0 = b·ρ
x1 = int(x0 + 1000·(-b)),  y1 = int(y0 + 1000·a)
x2 = int(x0 - 1000·(-b)),  y2 = int(y0 - 1000·a)
```

The 1000‑pixel extension ensures the segment reaches beyond the frame boundaries.

#### 2.2.2 Probabilistic Hough Transform (default)

`cv2.HoughLinesP(edges, 1, π/180, threshold, minLineLength=30, maxLineGap=100)`

An optimised variant that:
- Randomly samples edge points, reducing computation.
- Only returns line **segments** (with explicit endpoints), so no conversion step is needed.
- Parameters:
  - `1` — ρ resolution (1 pixel).
  - `π/180` — θ resolution (1 degree).
  - `threshold` — minimum votes (accumulator threshold). The `hough_vote_threshold` attribute defaults to **50**.
  - `minLineLength=30` — segments shorter than this are rejected.
  - `maxLineGap=100` — gaps larger than this break a segment into two.

### 2.3 Coordinate Remapping

The Hough transform runs on the cropped ROI, so detected line coordinates are relative to the ROI's top-left corner. An offset `(0, road_horizon, 0, road_horizon)` is added to each segment to convert to full-frame coordinates:

```python
y_offset = np.array([0, road_horizon, 0, road_horizon]).reshape((1, 1, 4))
lines_in_frame_coords = raw_lines + y_offset
```

### 2.4 Lane Selection Logic

From the many detected line segments, the algorithm must pick the **left** and **right** lane boundaries. The selection uses two criteria:

#### 2.4.1 Angular filter

Lines nearly horizontal (small angle relative to the horizontal axis) are unlikely to be lane markings. The angle is computed as:

```python
angle = |arctan2(y2 - y1, x2 - x1)|
```

Lines with `angle <= min_line_angle` (default 0.3 rad ≈ 17°) are discarded.

#### 2.4.2 Distance-from-centre ranking

For each remaining line, compute where it crosses the bottom edge of the frame and measure the signed distance from the frame's horizontal centre:

```python
slope = (y2 - y1) / (x2 - x1)
intercept = y1 - slope·x1
bottom_cross_x = -intercept / slope
distance = (frame_width / 2) - bottom_cross_x
```

- **`distance < 0`** — the line crosses the bottom edge left of centre → candidate for **left** lane.
- **`distance > 0`** — crosses right of centre → candidate for **right** lane.
- **`distance == 0`** — ignored (through the centre, ambiguous).

The selected left lane is the candidate whose crossing point is **closest to the centre from the left** (largest negative `distance` — i.e., the one with the highest value since it's negative). The selected right lane is the one **closest to the centre from the right** (smallest positive `distance`).

This is implemented with four conditional branches in the original code:

| Condition                                      | Action                     |
|------------------------------------------------|----------------------------|
| `left is None and dist < 0`                    | Set initial left boundary  |
| `right is None and dist > 0`                   | Set initial right boundary |
| `left is not None and 0 > dist > left_dist`    | Replace with closer left   |
| `right is not None and 0 < dist < right_dist`  | Replace with closer right  |

### 2.5 Line Extension

Detected line segments are often short. For visualisation and tracking consistency, each selected lane is extended so that one endpoint lies exactly on the horizon line (`road_horizon`) and the other on the bottom edge of the frame (`frame_height`).

The extension is linear — the segment's slope is used to extrapolate to the target Y-coordinates:

```
If x1 == x2 (vertical line):
    top endpoint goes to y = road_horizon
    bottom endpoint goes to y = frame_height

Else (non-vertical):
    slope = (y_top - y_bottom) / (x_top - x_bottom)
    Extrapolate to y = road_horizon and y = frame_height
```

The result is two full-height lane boundary lines anchored at the horizon and the bottom of the image.

---

## 3. Tracking Module — `LaneTracker`

File: `track.py`

### 3.1 Kalman Filter Fundamentals

The Kalman filter is a recursive estimator that fuses noisy measurements with a dynamic model to produce an optimal state estimate. It operates in two steps:

**Predict** (time update):

```
x̂ₖ|ₖ₋₁ = F·x̂ₖ₋₁|ₖ₋₁ + B·uₖ
Pₖ|ₖ₋₁ = F·Pₖ₋₁|ₖ₋₁·Fᵀ + Q
```

**Update** (measurement correction):

```
Kₖ = Pₖ|ₖ₋₁·Hᵀ·(H·Pₖ|ₖ₋₁·Hᵀ + R)⁻¹
x̂ₖ|ₖ = x̂ₖ|ₖ₋₁ + Kₖ·(zₖ - H·x̂ₖ|ₖ₋₁)
Pₖ|ₖ = (I - Kₖ·H)·Pₖ|ₖ₋₁
```

Where:
- `F` — transition matrix (how state evolves)
- `H` — measurement matrix (maps state to measurement space)
- `Q` — process noise covariance (uncertainty in the model)
- `R` — measurement noise covariance (uncertainty in the sensor)
- `P` — error covariance (estimate of current uncertainty)
- `K` — Kalman gain (blending factor)

### 3.2 State and Measurement Design

The state vector encodes position and velocity for each lane line endpoint. For `num_lanes = 2`:

```
State (16 elements):
  lane 0:  [x1, vx1, y1, vy1, x2, vx2, y2, vy2]
  lane 1:  [x1, vx1, y1, vy1, x2, vx2, y2, vy2]

Measurement (8 elements):
  lane 0:  [x1, y1, x2, y2]
  lane 1:  [x1, y1, x2, y2]
```

#### Transition Matrix `F`

Initialised as identity. Before each predict step, the velocity-to-position coupling is set:

```
F[i, i+1] = dt    for even i (position indices)
```

This implements the constant-velocity model:
```
xₖ = xₖ₋₁ + dt · vₖ₋₁
vₖ = vₖ₋₁
```

#### Measurement Matrix `H`

Maps even-indexed state elements (positions) directly to measurements:

```
H[i, 2i] = 1    for i in [0, measurement_size)
```

Odd-indexed state elements (velocities) are not directly measured.

### 3.3 Noise Models

#### Process Noise `Q`

Represents how much we trust the constant-velocity model. Two modes:

- **`'white'` (default)**: For each position-velocity pair, a block `[[0.25, 0.5], [0.5, 1.0]]` is used (derived from the discrete white-noise acceleration model). The full `Q` is a block-diagonal concatenation of this block for each coordinate, scaled by `process_noise_scale` (default **0.1**).

- **`'identity'`**: Identity matrix scaled by the same factor — simpler but less physically motivated.

Additionally, off-diagonal blocks can couple parallel lanes through `process_cov_parallel` (default `0`). When nonzero, this adds covariance between corresponding coordinates of lane 0 and lane 1, modelling the fact that both lanes move together (e.g., the car turns).

#### Measurement Noise `R`

Identity scaled by `measurement_noise_scale` (default **500**). Higher values mean we trust the detector less and rely more on the prediction.

#### Initial Error Covariance `P₀`

Identity — initial uncertainty is uniform across all state dimensions.

### 3.4 Filter Lifecycle

```
First frame (both lanes detected):
    _initialise_state() — directly copy positions into state,
                           set statePost = state, initialised = True

Every frame:
    predict(dt) → update transition matrix F with dt,
                   run kf.predict(), extract positions (item() for scalar),
                   return list of (x1, y1, x2, y2) tuples

    update(lanes) → copy non-None detections into measurement vector,
                    run kf.correct()

Before initialisation, predict() returns None (no lanes drawn).
```

The `.item()` call is critical with NumPy ≥ 2.x because indexed Kalman filter state returns 0‑dimensional arrays rather than Python scalars; `.item()` safely converts them.

---

## 4. Orchestration — `main.py`

The main loop structure:

```
parse_args()           → read --path argument
video_capture.open()   → open video file

tick_count = 0
while video_capture.isOpened():
    # 1. Time delta
    previous_tick_count = tick_count
    tick_count = cv2.getTickCount()
    delta_time = (tick_count - previous) / getTickFrequency()

    # 2. Read frame
    ret, frame = video_capture.read()
    if not ret: break

    # 3. Kalman predict
    predicted = lane_tracker.predict(delta_time)

    # 4. Lane detection
    lanes = lane_detector.detect(frame)

    # 5. Draw predicted lanes (red, 5px thick)
    if predicted:
        cv2.line(frame, (int(predicted[0][0]), ...), ..., (0,0,255), 5)
        cv2.line(frame, (int(predicted[1][0]), ...), ..., (0,0,255), 5)

    # 6. Kalman update (only if detection succeeded)
    if lanes is not None:
        lane_tracker.update(lanes)

    # 7. Display
    cv2.imshow('', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break
```

Key points:
- **Predict runs before detect**, so the filter's prior is ready before the measurement arrives — standard Kalman filter usage.
- **Update only runs if detection is non-None**. If `detect()` returns `None` (no Hough lines found), the filter runs on prediction only.
- **`int()` wrapping** ensures coordinates are compatible with `cv2.line`.
- The window name is an empty string; press `q` to quit.

---

## 5. Data Flow Diagram

```
                        ┌─────────────┐
                        │  Video File │
                        └──────┬──────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  cv2.VideoCapture    │
                    │  .read() → frame     │
                    └──────────┬───────────┘
                               │
            ┌──────────────────┼──────────────────┐
            ▼                  ▼                   │
   ┌────────────────┐  ┌──────────────┐           │
   │ LaneTracker    │  │ LaneDetector │           │
   │ .predict(dt)   │  │ .detect(frame)│          │
   └───────┬────────┘  └──────┬───────┘          │
           │                  │                  │
           ▼                  ▼                  │
    (x1,y1,x2,y2)      [left, right]  or  None  │
           │                  │                  │
           ▼                  │                  │
    ┌──────────────┐         │                  │
    │ Overlay on   │◄────────┘                  │
    │ frame        │                            │
    └──────┬───────┘                            │
           │                                    │
           ▼                                    │
    ┌──────────────┐                            │
    │ If detected  │──── update Kalman ─────────┘
    │ lanes exist  │
    └──────┬───────┘
           ▼
    ┌──────────────┐
    │ cv2.imshow   │
    │ show frame   │
    └──────────────┘
```

---

## 6. Parameter Reference

### `LaneDetector(road_horizon, use_probabilistic_hough=True)`

| Internal attribute       | Default | Purpose                                              |
|--------------------------|---------|------------------------------------------------------|
| `road_horizon`           | —       | Y-coordinate where the road surface begins (pixels)  |
| `use_probabilistic_hough`| `True`  | Which Hough variant to use                           |
| `hough_vote_threshold`   | `50`    | Minimum votes for a Hough line                       |
| `min_line_angle`         | `0.3`   | Minimum absolute line angle from horizontal (radians) ≈ 17° |

### `LaneTracker(num_lanes, process_noise_scale, measurement_noise_scale, process_cov_parallel, process_noise_type)`

| Parameter                | Default | Purpose                                              |
|--------------------------|---------|------------------------------------------------------|
| `num_lanes`              | 2       | Number of lane lines to track                        |
| `process_noise_scale`    | 0.1     | Scales the process noise covariance `Q`              |
| `measurement_noise_scale`| 500     | Scales the measurement noise covariance `R`          |
| `process_cov_parallel`   | 0       | Cross-covariance between parallel lane states        |
| `process_noise_type`     | `'white'`| `'white'` (physically motivated) or `'identity'`     |

### `main.py` arguments

| Argument | Required | Description             |
|----------|----------|-------------------------|
| `--path` | Yes      | Path to input video     |

---

## 7. Dependencies and Requirements

| Package        | Role                                      |
|----------------|-------------------------------------------|
| `opencv-python`| Video I/O, image processing, Hough transform, Kalman filter, visualisation |
| `numpy`        | Array operations, linear algebra           |
| `scipy`        | `scipy.linalg.block_diag` for process noise construction |

```bash
pip install opencv-python numpy scipy
python main.py --path assets/car_lane_detection_simulation.mp4
```

Press `q` in the video window to quit.
