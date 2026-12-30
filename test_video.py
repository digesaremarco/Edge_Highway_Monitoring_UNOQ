"""
Integration test of the highway monitoring pipeline on a recorded video.

The script runs the configured ONNX detector, carriageway-aware tracker and
optional traffic analysis. It exports an annotated video, trajectories,
frame-level performance metrics, crossing events, completed vehicle
passages and aggregated traffic statistics.

Source timestamps are preserved when sampling the video. All test options
are editable below; no command-line arguments are required.

Run from the project directory:
    python test_video.py
"""

import csv
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.frame_source import VideoSource
from src.pipeline import HighwayMonitoringPipeline


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = PROJECT_ROOT / "config"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "video_tests"

# Test configuration.
VIDEO_PATH = PROJECT_ROOT / "test_set" / "video.mp4"
FRAME_STRIDE = 5
WARMUP_ITERATIONS = 3

ENABLE_TRAFFIC_ANALYSIS = True

SAVE_VIDEO = True
SHOW_CARRIAGEWAYS = True
SHOW_MEASUREMENT_LINES = True
SHOW_SPEED = True
SHOW_COUNTS = True


CROSSING_COLUMNS = [
    "track_id", "carriageway", "line", "timestamp_s", "x_px", "y_px"
]

PASSAGE_COLUMNS = [
    "track_id", "carriageway", "class_id", "class_name",
    "entry_time_s", "exit_time_s", "travel_time_s", "distance_m",
    "distance_verified", "speed_kmh", "measurement_status",
    "speed_limit_kmh", "exceeds_limit"
]

STATISTICS_COLUMNS = [
    "scope", "carriageway", "class_name",
    "start_time_s", "end_time_s", "duration_s", "is_partial",
    "vehicles", "valid_speed_estimates", "verified_distance_estimates",
    "speed_coverage_pct", "mean_speed_kmh", "median_speed_kmh",
    "p85_speed_kmh", "threshold_assessed", "threshold_exceedances",
    "exceedance_pct", "equivalent_flow_veh_h", "mean_headway_s",
    "vehicle_share_pct"
]


def open_csv_writer(
    stack: ExitStack,
    output_path: Path,
    columns
) -> csv.DictWriter:
    """
    Open a CSV file and initialize its header.

    Args:
        stack (ExitStack): Resource manager for the output file.
        output_path (Path): Destination CSV path.
        columns (Sequence[str]): Output column names.

    Returns:
        csv.DictWriter: Writer for the initialized CSV file.
    """

    file = stack.enter_context(
        output_path.open("w", newline="", encoding="utf-8")
    )

    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()

    return writer


def statistics_rows(snapshot: dict):
    """
    Flatten a grouped traffic statistics snapshot into CSV records.

    Args:
        snapshot (dict): Overall and grouped traffic statistics snapshot.

    Yields:
        dict: One record per overall, class, carriageway or combined group.
    """

    period = {
        "start_time_s": snapshot["start_time_s"],
        "end_time_s": snapshot["end_time_s"],
        "duration_s": snapshot["duration_s"],
        "is_partial": snapshot.get("is_partial")
    }

    yield {
        **period, "scope": "overall", **snapshot["overall"]
    }

    for name, statistics in snapshot["by_class"].items():

        yield {
            **period,
            "scope": "class", "class_name": name,
            **statistics
        }

    for carriageway, statistics in snapshot["by_carriageway"].items():

        yield {
            **period,
            "scope": "carriageway", "carriageway": carriageway,
            **statistics
        }

    for carriageway, classes in snapshot["by_carriageway_and_class"].items():

        for name, statistics in classes.items():

            yield {
                **period,
                "scope": "carriageway_and_class",
                "carriageway": carriageway, "class_name": name,
                **statistics
            }


def format_metric(value, precision: int = 2) -> str:
    """
    Format a possibly unavailable numeric statistic for terminal display.

    Args:
        value (Optional[float]): Metric value or None.
        precision (int): Number of decimal places.

    Returns:
        str: Formatted number or N/A.
    """

    return f"{value:.{precision}f}" if value is not None else "N/A"


def print_traffic_summary(snapshot: dict) -> None:
    """
    Print a compact summary of the traffic analysis.

    Args:
        snapshot (dict): Final cumulative traffic statistics.

    Returns:
        None.
    """

    overall = snapshot["overall"]

    print("\n========== TRAFFIC ANALYSIS ==========")
    print(f"Observed duration:          {snapshot['duration_s']:.2f} s")
    print(f"Counted vehicles:           {overall['vehicles']}")
    print(f"Valid speed estimates:      {overall['valid_speed_estimates']}")
    print(f"Speed coverage:             {format_metric(overall['speed_coverage_pct'])} %")
    print(f"Mean estimated speed:       {format_metric(overall['mean_speed_kmh'])} km/h")
    print(f"Median estimated speed:     {format_metric(overall['median_speed_kmh'])} km/h")
    print(f"P85 estimated speed:        {format_metric(overall['p85_speed_kmh'])} km/h")
    print(f"Threshold exceedances:      {overall['threshold_exceedances']}/{overall['threshold_assessed']}")
    print(f"Exceedance rate:            {format_metric(overall['exceedance_pct'])} %")
    print(f"Equivalent traffic flow:    {format_metric(overall['equivalent_flow_veh_h'])} vehicles/h")

    print("\nBy class:")

    for name, data in snapshot["by_class"].items():

        print(
            f"  {name:12s} | Vehicles: {data['vehicles']:4d} | "
            f"Mean speed: {format_metric(data['mean_speed_kmh']):>7s} km/h | "
            f"Above threshold: {data['threshold_exceedances']}/{data['threshold_assessed']}"
        )

    print("\nBy carriageway:")

    for name, data in snapshot["by_carriageway"].items():

        print(
            f"  {name:12s} | Vehicles: {data['vehicles']:4d} | "
            f"Mean speed: {format_metric(data['mean_speed_kmh']):>7s} km/h | "
            f"Mean headway: {format_metric(data['mean_headway_s'])} s"
        )

    print("\nSpeed estimates and threshold comparisons are not validated enforcement evidence.")
    print("Equivalent hourly flow extrapolates only the observed video interval.")


def run_test(
    video_path: Path,
    stride: int = 5,
    save_video: bool = True,
    show_carriageways: bool = True,
    warmup_iterations: int = 3,
    enable_traffic_analysis: bool = True,
    show_measurement_lines: bool = True,
    show_speed: bool = True,
    show_counts: bool = True
) -> Path:
    """
    Run the pipeline on a recorded video and export the test results.

    Args:
        video_path (Path): Path to the recorded test video.
        stride (int): Process one frame every N source frames.
        save_video (bool): Save an annotated MP4. Disable for a benchmark
            without visualization and video encoding.
        show_carriageways (bool): Draw carriageway polygon outlines.
        warmup_iterations (int): Number of dummy model inferences.
        enable_traffic_analysis (bool): Enable counting, speed estimation
            and traffic statistics.
        show_measurement_lines (bool): Draw entry and exit lines.
        show_speed (bool): Display completed speed estimates.
        show_counts (bool): Display cumulative vehicle counts.

    Returns:
        Path: Directory containing the generated test outputs.
    """

    video_path = Path(video_path).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if stride < 1:
        raise ValueError("stride must be at least 1.")

    run_name = f"{video_path.stem}_stride_{stride}"

    if enable_traffic_analysis:
        run_name += "_traffic"

    if not save_video:
        run_name += "_benchmark"

    output_dir = OUTPUT_ROOT / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading highway monitoring pipeline...")

    pipeline = HighwayMonitoringPipeline.from_config(
        config_dir=CONFIG_DIR,
        project_root=PROJECT_ROOT,
        enable_visualization=save_video,
        enable_traffic_analysis=enable_traffic_analysis
    )

    pipeline.warmup(iterations=warmup_iterations)

    total_frames = 0
    total_detections = 0
    total_tracked = 0
    unique_track_ids = set()

    latencies = {
        "detection": [],
        "tracking": [],
        "trajectory": []
    }

    if enable_traffic_analysis:
        latencies["analytics"] = []

    latencies["visualization"] = []
    latencies["total"] = []

    frame_columns = [
        "frame_id", "timestamp_s", "detections", "tracked_detections",
        "unique_track_ids_so_far"
    ]

    if enable_traffic_analysis:

        frame_columns.extend([
            "new_crossings",
            "new_passages",
            "counted_vehicles_so_far"
        ])

    frame_columns.extend(f"{key}_ms" for key in latencies)

    writer = None
    final_statistics = None

    with VideoSource(video_path, frame_stride=stride) as source:

        resolution = (source.width, source.height)

        if resolution != pipeline.expected_resolution:
            raise ValueError(
                f"Video resolution {resolution} does not match the camera "
                f"configuration {pipeline.expected_resolution}. "
                "Update camera_config.yaml for this camera before testing."
            )

        sampled_fps = source.fps / stride

        print(f"Video:             {video_path.name}")
        print(f"Resolution:        {source.width} x {source.height}")
        print(f"Original FPS:      {source.fps:.2f}")
        print(f"Frame stride:      {stride}")
        print(f"Sampling FPS:      {sampled_fps:.2f}")
        print(f"Source frames:     {source.frame_count}")
        print(f"Traffic analysis:  {enable_traffic_analysis}")
        print()

        try:

            if save_video:

                video_output = output_dir / "annotated.mp4"

                # Preserve the source video playback rate after subsampling.
                writer = cv2.VideoWriter(
                    str(video_output),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    sampled_fps,
                    resolution
                )

                if not writer.isOpened():
                    raise RuntimeError(
                        f"Unable to create the output video: {video_output}"
                    )

            with ExitStack() as stack:

                metrics_writer = open_csv_writer(
                    stack, output_dir / "frame_metrics.csv", frame_columns
                )

                if enable_traffic_analysis:

                    crossing_writer = open_csv_writer(
                        stack, output_dir / "line_crossings.csv", CROSSING_COLUMNS
                    )

                    passage_writer = open_csv_writer(
                        stack, output_dir / "vehicle_passages.csv", PASSAGE_COLUMNS
                    )

                    window_writer = open_csv_writer(
                        stack, output_dir / "traffic_windows.csv", STATISTICS_COLUMNS
                    )

                start = perf_counter()

                for result in pipeline.run(
                    source,
                    visualize=save_video,
                    show_carriageways=save_video and show_carriageways,
                    show_measurement_lines=show_measurement_lines,
                    show_speed=show_speed,
                    show_counts=show_counts
                ):

                    n_detections = len(result.detections)
                    n_tracked = len(result.tracked_detections)

                    total_frames += 1
                    total_detections += n_detections
                    total_tracked += n_tracked

                    if result.tracked_detections.tracker_id is not None:

                        unique_track_ids.update(
                            result.tracked_detections.tracker_id.tolist()
                        )

                    for key in latencies:
                        latencies[key].append(result.timings_ms[key])

                    if writer is not None:
                        writer.write(result.annotated_frame)

                    frame_metrics = {
                        "frame_id": result.packet.frame_id,
                        "timestamp_s": result.packet.timestamp,
                        "detections": n_detections,
                        "tracked_detections": n_tracked,
                        "unique_track_ids_so_far": len(unique_track_ids),
                        **{
                            f"{key}_ms": value
                            for key, value in result.timings_ms.items()
                        }
                    }

                    count_label = ""

                    if enable_traffic_analysis:

                        traffic = result.traffic_update

                        if traffic is None:
                            raise RuntimeError("Traffic analysis did not produce an update.")

                        # Persist newly generated events before their tracks
                        # are retired. Full passage history stays out of
                        # the analyzer's memory.
                        crossing_writer.writerows(
                            event.to_record() for event in traffic.crossings
                        )

                        passage_writer.writerows(
                            passage.to_record() for passage in traffic.passages
                        )

                        for window in traffic.completed_windows:
                            window_writer.writerows(statistics_rows(window))

                        frame_metrics.update({
                            "new_crossings": len(traffic.crossings),
                            "new_passages": len(traffic.passages),
                            "counted_vehicles_so_far": traffic.total_count
                        })

                        count_label = f" | Count: {traffic.total_count}"

                    metrics_writer.writerow(frame_metrics)

                    if total_frames % 10 == 0:

                        print(
                            f"Processed: {total_frames:4d} | "
                            f"Video time: {result.packet.timestamp:7.2f} s | "
                            f"Detections: {n_detections:2d} | "
                            f"Tracked: {n_tracked:2d} | "
                            f"Pipeline: {result.timings_ms['total']:.1f} ms"
                            f"{count_label}",
                            flush=True
                        )

                elapsed = perf_counter() - start

                if total_frames == 0:
                    raise RuntimeError("No video frames were processed.")

                if enable_traffic_analysis:

                    # Drain the event-time buffer and final partial window.
                    for window in pipeline.finalize_traffic():
                        window_writer.writerows(statistics_rows(window))

                    final_statistics = pipeline.get_traffic_statistics()

                    summary_writer = open_csv_writer(
                        stack, output_dir / "traffic_summary.csv", STATISTICS_COLUMNS
                    )

                    summary_writer.writerows(statistics_rows(final_statistics))

                    with (output_dir / "traffic_summary.json").open(
                        "w", encoding="utf-8"
                    ) as file:

                        json.dump(final_statistics, file, indent=2, allow_nan=False)

        finally:

            if writer is not None:
                writer.release()

    pipeline.export_trajectories(output_dir / "trajectories.csv")

    association_rate = (
        100.0 * total_tracked / total_detections
        if total_detections > 0 else None
    )

    average_pipeline_ms = float(np.mean(latencies["total"]))

    if final_statistics is not None:

        if final_statistics["overall"]["vehicles"] != pipeline.get_traffic_counts()["total"]:
            raise RuntimeError("Traffic counts and finalized statistics disagree.")

        print_traffic_summary(final_statistics)

    print("\n========== TEST RESULTS ==========")
    print(f"Processed frames:      {total_frames}")
    print(f"Total detections:      {total_detections}")
    print(f"Tracked observations:  {total_tracked}")
    print(f"Unique track IDs:      {len(unique_track_ids)}")
    print(f"Association rate:      {format_metric(association_rate)} %")

    print("\nAverage stage latencies:")

    for key, values in latencies.items():
        print(f"  {key:15s} {np.mean(values):8.2f} ms")

    print(f"Pipeline P50:          {np.percentile(latencies['total'], 50):.2f} ms")
    print(f"Pipeline P95:          {np.percentile(latencies['total'], 95):.2f} ms")
    print(f"Pipeline FPS:          {1000.0 / average_pipeline_ms:.2f}")
    print(f"End-to-end FPS:        {total_frames / elapsed:.2f}")
    print(f"Elapsed time:          {elapsed:.2f} s")
    print(f"Results directory:     {output_dir}")

    return output_dir


def main() -> None:
    """
    Start the recorded-video test using the configuration above.

    Args:
        None. Uses the module-level test settings.

    Returns:
        None.
    """

    run_test(
        video_path=VIDEO_PATH,
        stride=FRAME_STRIDE,
        save_video=SAVE_VIDEO,
        show_carriageways=SHOW_CARRIAGEWAYS,
        warmup_iterations=WARMUP_ITERATIONS,
        enable_traffic_analysis=ENABLE_TRAFFIC_ANALYSIS,
        show_measurement_lines=SHOW_MEASUREMENT_LINES,
        show_speed=SHOW_SPEED,
        show_counts=SHOW_COUNTS
    )


if __name__ == "__main__":
    main()
