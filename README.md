# Highway Traffic Monitoring with Arduino UNO Q

An edge AI prototype for vehicle detection, multi-object tracking, speed estimation and traffic analytics using a fixed highway camera and **Arduino UNO Q**.

The project investigates how a lightweight computer vision pipeline can transform video streams into structured traffic information on resource-constrained hardware. Rather than relying on cloud inference, the system is designed to perform vehicle detection and analysis locally.

The resulting data can support traffic monitoring, speed distribution analysis, identification of recurring slowdowns and the selection of less congested periods for road maintenance.

## Overview

The system combines a pre-trained YOLO11n detector, a custom timestamp-aware multi-object tracker and a virtual-line-based traffic analysis module.

Its main capabilities are:

- Detection and classification of cars, motorcycles, buses and trucks.
- Persistent vehicle tracking across consecutive observations.
- Independent tracking of vehicles travelling on opposite carriageways.
- Vehicle counting and average speed estimation.
- Comparison of estimated speeds against configurable vehicle-class thresholds.
- Incremental aggregation of traffic statistics by class, carriageway and time window.
- Export of annotated videos, trajectories, vehicle passage events and traffic statistics in CSV and JSON formats.

The full modular pipeline has been functionally tested on a PC using recorded highway videos. The ONNX vehicle detector has also been benchmarked on Arduino UNO Q. Full-system deployment on the board and quantitative validation against ground-truth annotations remain future work.

## System Architecture

The acquisition layer is independent of the processing pipeline. Both recorded videos and live cameras provide a frame, its original identifier and a source timestamp. This common representation allows the same detection, tracking and analysis logic to be used in offline experiments and future live-camera deployment.

## 1. Vehicle Detection

### Region of Interest

The original frames have a resolution of **640 × 360 pixels**. Highway traffic usually occupies only a portion of the image, so a rectangular region of interest (ROI) is extracted before inference.

The selected model input resolution is **416 × 256 pixels**, corresponding to approximately 46.22% of the original frame area.

<p align="center">
  <img src="images/ROI.png" alt="Original highway image and cropped region of interest" width="100%">
</p>

For the current camera viewpoint, the ROI is horizontally centred and aligned with the bottom of the frame. Given the original image size $(W,H)$ and the crop size $(W_r,H_r)$, the ROI origin is:

$$
x_0=\left\lfloor\frac{W-W_r}{2}\right\rfloor,
\qquad
y_0=H-H_r.
$$

For the selected resolution:

$$
(x_0,y_0)=(112,104).
$$

The image is cropped directly, without resizing or padding. This avoids unnecessary inference over the background while preserving the original spatial resolution of vehicles within the ROI.

Detected bounding boxes are converted back to the original frame coordinates by applying the crop offset:

$$
(x_{\mathrm{frame}},y_{\mathrm{frame}})=(x_{\mathrm{ROI}}+x_0,\;y_{\mathrm{ROI}}+y_0).
$$

All subsequent tracking and traffic analysis operations therefore use a consistent original-frame coordinate system.

### YOLO11n Inference

The vehicle detector uses a pre-trained **YOLO11n Nano**, exported to ONNX in FP32 precision and executed directly through ONNX Runtime. No additional model training is required for the initial prototype.

| Parameter | Configuration |
| --- | --- |
| Model | YOLO11n |
| Model format | ONNX FP32 |
| ONNX opset | 12 |
| Input tensor | $[1,3,256,416]$ |
| Execution provider | CPUExecutionProvider |
| ONNX Runtime | 1.22.1 |
| CPU threads | 4 |
| NMS IoU threshold | 0.45 |

Only the following COCO classes are retained:

| COCO class ID | Vehicle |
| ---: | --- |
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

The post-processing stage converts predicted bounding boxes from centre-based coordinates into corner coordinates, filters detections by class and confidence, and performs class-aware non-maximum suppression (NMS).

In the tracking pipeline, a low detection-confidence threshold of 0.10 retains weaker observations for subsequent association; detections with confidence of at least 0.25 are considered high-confidence observations.

<p align="center">
  <img src="images/detections.png" alt="Vehicle detections produced by YOLO11n ONNX" width="100%">
</p>

### Arduino UNO Q Benchmark

Different model input resolutions were evaluated to balance detection quality and inference performance. The selected 416 × 256 ROI configuration achieved approximately 5 processed frames per second on the Arduino UNO Q CPU.

The following results refer to the earlier detection-only benchmark, conducted on a 640 × 360, 25 FPS, 15-second recording with 375 frames and a camera-specific ROI of the same size.

| Metric | Result |
| --- | ---: |
| Model inference latency | 182.71 ms |
| End-to-end detection pipeline latency | 197.36 ms |
| Model throughput | 5.47 FPS |
| End-to-end throughput | 5.07 FPS |
| Inference latency P50 | 172.58 ms |
| Inference latency P95 | 260.44 ms |
| Reported speedup relative to 640 × 640 | 3.58× |
| Overall latency reduction | 71.46% |

These measurements establish the detector's performance baseline, not the throughput of the final tracking and traffic analysis pipeline. The selected configuration prioritises lightweight CPU inference without requiring resizing or padding.

## 2. Carriageway-Aware Multi-Object Tracking

Vehicle detection provides independent observations for each frame. Multi-object tracking associates observations over time and assigns a persistent identifier to each vehicle, allowing trajectories, counting and individual speed estimates to be computed.

### Motivation: Tracking at Low Frame Rates

ByteTrack was evaluated as an initial tracking baseline. In an early 25 FPS test video, sampling only one frame out of five to approximate the target throughput significantly reduced the number of detection observations associated with tracks.

| Processing frequency | Processed frames | Raw detections | Tracked observations | Association rate |
| --- | ---: | ---: | ---: | ---: |
| 25 FPS | 375 | 2,633 | 1,483 | 56.32% |
| 5 FPS | 75 | 538 | 11 | 2.04% |

The association rate is the ratio of tracked observations to raw detections, not a ground-truth tracking-accuracy metric. These results motivated the development of a custom tracker specifically adapted to the sparse temporal sampling and fixed highway geometry of this project.

### Carriageway Separation

A fixed highway camera provides useful geometric information: the two carriageways correspond to physically separated regions and opposite traffic directions.

<p align="center">
  <img src="images/carriageway.png" alt="Separate polygons for opposite highway carriageways" width="100%">
</p>

Each carriageway is represented by a polygon in original image coordinates. A detection is assigned to a region using the bottom-centre point of its bounding box:

$$
\mathbf{p}_k=
\begin{bmatrix}
(x_1+x_2)/2\\
y_2
\end{bmatrix}.
$$

The bottom-centre point provides an approximate reference position near the vehicle's contact with the road surface.

Each region maintains its own independent tracker. Observations outside all configured regions, or belonging to multiple regions, are excluded from tracking. This prevents associations between vehicles travelling on opposite carriageways and allows direction-specific motion constraints to be applied.

For the current viewpoint, carriageway A travels toward decreasing image-coordinate $y$, whereas carriageway B travels toward increasing $y$. Local track IDs are converted into globally unique IDs within each monitoring session.

### Timestamp-Aware Motion Model

Each track is represented by a four-dimensional constant-velocity state in image space:

$$
\mathbf{x}_k=
\begin{bmatrix}
x_k & y_k & v_{x,k} & v_{y,k}
\end{bmatrix}^{T}.
$$

A Kalman filter predicts the next state using the actual elapsed time between observations, rather than assuming a fixed processing frequency:

$$
\Delta t_k=t_k-t_{k-1},
\qquad
\mathbf{x}_{k|k-1}=\mathbf{F}(\Delta t_k)\mathbf{x}_{k-1|k-1},
$$

$$
\mathbf{F}(\Delta t)=
\begin{bmatrix}
1&0&\Delta t&0\\
0&1&0&\Delta t\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}.
$$

The covariance prediction accounts for uncertain acceleration:

$$
\mathbf{P}_{k|k-1}
=\mathbf{F}\mathbf{P}_{k-1|k-1}\mathbf{F}^{T}
+\mathbf{Q}.
$$

The bottom-centre position of an associated detection is used as the Kalman measurement, correcting the predicted state. The velocity components are expressed in pixels per second and support tracking; they are **not directly interpreted as physical vehicle speed**.

### Detection-to-Track Association

Detection observations are associated with predicted tracks using a combination of spatial distance, bounding-box overlap, class consistency and motion consistency.

Let $\hat{\mathbf{p}}_i$ be the predicted position of track $i$ and $\mathbf{p}_j$ the observed position of detection $j$. Their normalised distance is:

$$
d_{ij}=\frac{\lVert\mathbf{p}_j-\hat{\mathbf{p}}_i\rVert_2}
{\max(12,(\ell_i+\ell_j)/2)},
$$

where $\ell_i$ and $\ell_j$ are the respective bounding-box diagonal lengths in pixels. Bounding-box overlap is measured using Intersection over Union:

$$
\operatorname{IoU}(B_i,B_j)=
\frac{|B_i\cap B_j|}{|B_i\cup B_j|}.
$$

For compatible candidates, the association cost is:

$$
C_{ij}=0.75\,d_{ij}
+0.25\bigl(1-\operatorname{IoU}(B_i,B_j)\bigr)
+0.15\,\mathbb{1}[c_i\ne c_j]
+C_{\mathrm{direction}}.
$$

The direction term is based on the consistency between predicted and observed motion. Spatial distance, Mahalanobis distance, expected carriageway direction and lateral-motion gates reject incompatible candidates before assignment.

The Mahalanobis gate accounts for the estimated uncertainty of the Kalman prediction:

$$
D_M^2=(\mathbf{p}_j-\hat{\mathbf{p}}_i)^T
\mathbf{S}_i^{-1}
(\mathbf{p}_j-\hat{\mathbf{p}}_i),
$$

where $\mathbf{S}_i$ is the innovation covariance.

The Hungarian algorithm is then used to find the minimum-cost one-to-one assignment for the admissible candidates.

Association is performed in three stages:

1. Match confirmed tracks to high-confidence detections.
2. Match tentative tracks to remaining high-confidence detections.
3. Recover unmatched confirmed tracks using low-confidence detections.

Tracks require at least two associated observations for confirmation and may remain temporarily lost for up to 0.6 seconds. Vehicle trajectories store the actual observed bottom-centre positions and source timestamps.

## 3. Virtual-Line-Based Speed Estimation

Instead of reconstructing the entire road plane using a homography, the system estimates average speed over a known physical road segment.

Two finite virtual measurement lines are configured independently for each carriageway:

- **L1:** starts the measurement.
- **L2:** ends the measurement.

<p align="center">
  <img src="images/line.png" alt="Orange upstream and green downstream virtual measurement lines for each carriageway" width="100%">
</p>

The configured distance between the two cross-sections is **35 metres** for each carriageway in the test viewpoint. This distance is specific to the selected geometry and must be adapted when the camera or line positions change.

### Line Crossing and Timestamp Interpolation

For recorded constant-frame-rate video, the source timestamp is obtained from the original frame index $k$:

$$
t_k=\frac{k}{f_{\mathrm{video}}}.
$$

At 25 FPS with a stride of five, the usual interval between processed observations is 0.2 seconds. For a live source, the acquisition layer provides a monotonic acquisition timestamp. Inference latency is never used as the vehicle travel time.

Let a measurement line be defined by image points $\mathbf{a}=(a_x,a_y)$ and $\mathbf{b}=(b_x,b_y)$. The travel-oriented signed distance of an observed vehicle point $\mathbf{p}=(p_x,p_y)$ from the line is:

$$
s(\mathbf{p})=\delta_y
\frac{
(b_x-a_x)(p_y-a_y)-(b_y-a_y)(p_x-a_x)
}{
\lVert\mathbf{b}-\mathbf{a}\rVert_2
},
$$

where $\delta_y$ is the expected carriageway direction, either $-1$ or $+1$.

A valid directed crossing occurs when the signed distance changes from negative to non-negative between consecutive observations, and the intersection lies within the finite line segment.

To improve temporal resolution, the crossing timestamp is interpolated between observations. Assuming locally linear image-space motion:

$$
\alpha=\frac{-s(\mathbf{p}_{k-1})}
{s(\mathbf{p}_k)-s(\mathbf{p}_{k-1})},
$$

$$
t_{\mathrm{cross}}=
t_{k-1}+\alpha(t_k-t_{k-1}).
$$

Crossings in the opposite direction, outside the finite segment or across observation gaps exceeding 0.6 seconds are rejected.

### Average Vehicle Speed

Once the same vehicle has crossed both lines in the expected order, its travel time and estimated average speed are calculated as:

$$
\Delta t=t_{L2}-t_{L1},
$$

$$
v_{\mathrm{km/h}}=3.6\frac{D}{\Delta t},
$$

where $D=35\,\mathrm{m}$ is the configured separation for the current viewpoint.

For example, a vehicle completing the measurement segment in 1.2 seconds has an estimated average speed of 105 km/h.

The estimated speed is retained only when the travel time is positive and the measurement passes the configured plausibility bounds (1–250 km/h). These bounds are not accuracy guarantees. Perspective, imperfect road geometry, bounding-box localisation, sparse sampling and tracking errors can all affect the result.

## 4. Vehicle Counting and Traffic Analytics

### Counting and Classification

A vehicle is counted when its tracked bottom-centre point crosses the downstream line (L2) in the expected direction. Counting is independent of speed estimation: a vehicle first observed between L1 and L2 can still be counted, but it does not contribute to speed statistics without a valid entry crossing.

Each global tracking ID is counted only once within its session. The vehicle's final class is selected using a confidence-weighted vote over its observed history:

$$
c^*=\arg\max_c\sum_k w_k\,\mathbb{1}[c_k=c],
$$

where $w_k$ is the detection confidence at observation $k$.

### Speed Threshold Analysis

The system compares valid speed estimates against configurable thresholds by vehicle class and carriageway.

| Vehicle class | Initial demonstration threshold |
| --- | ---: |
| Car | 130 km/h |
| Motorcycle | 130 km/h |
| Bus | 100 km/h |
| Truck | 80 km/h |

These are configurable experimental thresholds, not a determination of the legal limits applicable to individual vehicles or road sections.

For a set $\mathcal{V}$ of valid speed measurements, the mean speed is:

$$
\bar{v}=\frac{1}{|\mathcal{V}|}\sum_{i\in\mathcal{V}}v_i.
$$

The threshold exceedance rate is calculated only for measurements with both a valid speed and an applicable configured threshold:

$$
r_{\mathrm{exceed}}=
100\frac{\sum_{i\in\mathcal{A}}\mathbb{1}[v_i>L_i]}
{|\mathcal{A}|},
$$

where $\mathcal{A}$ denotes the assessed measurements and $L_i$ is the configured threshold for vehicle $i$.

### Incremental Traffic Statistics

The system aggregates statistics cumulatively and over non-overlapping time windows (10 seconds by default).

| Category | Extracted information |
| --- | --- |
| Vehicle counts | Total, per class, per carriageway and per class within each carriageway |
| Speed statistics | Mean, median, 85th percentile and valid measurement coverage |
| Threshold analysis | Number and percentage of assessed vehicles above their configured threshold |
| Traffic flow | Equivalent vehicles per hour, calculated from the observed interval |
| Headway | Mean interval between successive vehicle passages on the same carriageway |
| Temporal analysis | Vehicle volume, estimated speeds and threshold exceedances over time |

For $N$ counted vehicles during an observation period of duration $T$ in seconds, the equivalent hourly flow is:

$$
q=3600\frac{N}{T}
\qquad [\mathrm{vehicles/hour}].
$$

For consecutive downstream passages on the same carriageway, the headway is:

$$
h_i=t_{L2,i}-t_{L2,i-1}.
$$

This represents inter-passage time across the observed carriageway, not a lane-specific following gap.

To support resource-constrained deployment, the incremental analytics module keeps aggregate counters and a speed histogram (1 km/h resolution by default) rather than retaining every speed measurement in memory. Mean speed uses the original estimates, while median and P85 are approximated from the histogram. A short event-time buffer accommodates out-of-order interpolated crossings before statistics windows are finalized.

## 5. Demonstration Dashboard and Traffic Applications

The planned dashboard will be a working demonstration of how the extracted traffic information could be visualised and used. It will consume CSV data, including a synthetic multi-day dataset that represents plausible traffic patterns. The synthetic dataset will be explicitly identified as simulated and will not be presented as real monitoring results.

The proposed views include:

- **Traffic overview:** total volume, mean estimated speed, threshold exceedances and measurement coverage.
- **Vehicle and traffic flow:** vehicle-class composition, directional flow and hourly or daily patterns.
- **Speed analysis:** speed distributions and comparisons by class and carriageway.
- **Traffic conditions and anomalies:** persistent reductions in speed and unusual changes in observed traffic flow.
- **Roadwork planning:** identification of recurring low-volume periods that could support scheduling maintenance activities.

A possible slowdown indicator compares the current mean speed with a reference speed for the same location and direction:

$$
R_{\mathrm{slowdown}}=
100\left(1-\frac{\bar{v}_{\mathrm{current}}}{v_{\mathrm{reference}}}\right).
$$

This indicator, combined with traffic volume, measurement coverage and persistence across multiple windows, can help highlight potential traffic slowdowns. It is not a direct measurement of queue length, road occupancy or the cause of an incident.

### Example Applications

- Identify recurring peak traffic periods.
- Compare traffic patterns across opposite carriageways.
- Monitor the proportion and behaviour of heavy vehicles.
- Investigate unusual changes in speed and traffic volume.
- Illustrate how historical traffic patterns could inform the scheduling of roadworks during less busy periods.

Such decisions would require validated, representative real-world data; the dashboard is a prototype intended to illustrate the analytical workflow.

## 6. Running the Prototype

Install the runtime dependencies:

```bash
pip install -r requirements.txt
```

Configure the YOLO11n ONNX model, the camera geometry and the measurement lines using the YAML configuration files. Set the test video path and processing options directly in `test_video.py`, then run:

```bash
python test_video.py
```

The test generates the annotated video, vehicle trajectories, individual line-crossing events, vehicle passage records, cumulative traffic statistics, time-window statistics and frame-level performance metrics. Visualization can be disabled when benchmarking the processing pipeline.

## 7. Limitations and Future Work

- **Quantitative validation:** evaluate detection, tracking, vehicle counting and speed estimation using annotated highway videos. Speed accuracy has not yet been established against ground truth.
- **Camera calibration:** the ROI, carriageway polygons, measurement lines and physical line separation must be configured for each camera viewpoint.
- **Partial coverage:** the ROI and tracking polygons exclude parts of the scene; counts represent the observed road region, not necessarily every vehicle travelling on the highway.
- **Tracking uncertainty:** occlusions, missed detections and ID switches can cause missed or duplicated passages. Low-FPS sampling can reduce crossing and speed measurement coverage.
- **Slow or stationary traffic:** the method requires a downstream crossing to count a passage and both crossings to estimate speed; stationary vehicles and complete standstills may not be reflected in the speed statistics.
- **Deployment:** benchmark the final detection, tracking and analytics pipeline on Arduino UNO Q and test continuous live-camera acquisition.
- **Dashboard:** complete the CSV-driven demonstrator with simulated long-term traffic patterns and clearly distinguish simulated from measured results.

This project is an experimental computer vision and edge AI prototype, not a certified speed measurement or traffic enforcement system.

---

**Author:** Marco Di Gesare
