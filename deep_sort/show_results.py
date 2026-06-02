# vim: expandtab:ts=4:sw=4
"""
Visualize Deep SORT tracking results on a MOTChallenge sequence.

This script overlays the tracked bounding boxes (and, optionally, the raw
detections and false alarms) on top of the original image sequence and plays
them back in an OpenCV window. It can also write the visualization to a video
file.

Example
-------
    python show_results.py \
        --sequence_dir=./MOT16/test/MOT16-06 \
        --result_file=./results/MOT16-06.txt \
        --update_ms=40 \
        --output_file=./MOT16-06.avi

Key bindings (inside the playback window):
    SPACE : pause / resume
    s     : step one frame forward
    ESC   : quit
"""
import argparse

import cv2
import numpy as np

import deep_sort_app
from deep_sort.iou_matching import iou
from application_util import visualization


# Fallback playback speed (milliseconds between frames) used only when the
# sequence does not declare a frame rate in its seqinfo.ini file.
DEFAULT_UPDATE_MS = 40

# A detection counts as a false alarm when its best overlap (IoU) with any
# ground-truth box is below this threshold.
MIN_IOU_OVERLAP = 0.5


def run(sequence_dir, result_file, show_false_alarms=False,
        detection_file=None, update_ms=None, video_filename=None):
    """Run tracking result visualization.

    Parameters
    ----------
    sequence_dir : str
        Path to the MOTChallenge sequence directory.
    result_file : str
        Path to the tracking output file in MOTChallenge format.
    show_false_alarms : Optional[bool]
        If True, false alarms are highlighted as red boxes.
    detection_file : Optional[str]
        Path to the detection file.
    update_ms : Optional[int]
        Number of milliseconds between consecutive frames. Defaults to the
        frame rate specified in seqinfo.ini, or DEFAULT_UPDATE_MS if that is
        not available.
    video_filename : Optional[str]
        If not None, a video of the tracking results is written to this file.

    """
    # Load sequence metadata (image paths, image size, frame rate, ...) and the
    # tracking results to display.
    seq_info = deep_sort_app.gather_sequence_info(sequence_dir, detection_file)
    results = np.loadtxt(result_file, delimiter=',')

    if show_false_alarms and seq_info["groundtruth"] is None:
        raise ValueError("No groundtruth available. Cannot show false alarms.")

    def frame_callback(vis, frame_idx):
        # Read the current frame from disk. Skip gracefully if the image is
        # missing or unreadable so playback never crashes mid-sequence.
        image_path = seq_info["image_filenames"].get(frame_idx)
        image = cv2.imread(image_path, cv2.IMREAD_COLOR) if image_path else None
        if image is None:
            print("Skipping frame %d (image not found)" % frame_idx)
            return
        vis.set_image(image)

        # Optionally overlay the raw detections (drawn in red by the viewer).
        if seq_info["detections"] is not None:
            detections = deep_sort_app.create_detections(
                seq_info["detections"], frame_idx)
            vis.draw_detections(detections)

        # Draw the tracked boxes for this frame, colored per track id.
        mask = results[:, 0].astype(int) == frame_idx
        track_ids = results[mask, 1].astype(int)
        boxes = results[mask, 2:6]
        vis.draw_groundtruth(track_ids, boxes)

        # Highlight tracked boxes that don't match any ground-truth box.
        if show_false_alarms:
            groundtruth = seq_info["groundtruth"]
            gt_mask = groundtruth[:, 0].astype(int) == frame_idx
            gt_boxes = groundtruth[gt_mask, 2:6]
            for box in boxes:
                # NOTE: This is an approximation; we don't solve the
                # assignment problem to match tracks to ground truth here.
                if gt_boxes.size == 0 or iou(box, gt_boxes).max() < MIN_IOU_OVERLAP:
                    vis.viewer.color = 0, 0, 255  # red (BGR)
                    vis.viewer.thickness = 4
                    vis.viewer.rectangle(*box.astype(int))

    # Resolve the playback speed: explicit value > sequence frame rate > default.
    if update_ms is None:
        update_ms = seq_info["update_ms"]
    if update_ms is None:
        update_ms = DEFAULT_UPDATE_MS

    visualizer = visualization.Visualization(seq_info, int(update_ms))
    if video_filename is not None:
        visualizer.viewer.enable_videowriter(video_filename)
    visualizer.run(frame_callback)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Visualize Deep SORT tracking results.")
    parser.add_argument(
        "--sequence_dir", required=True,
        help="Path to the MOTChallenge sequence directory.")
    parser.add_argument(
        "--result_file", required=True,
        help="Tracking output in MOTChallenge file format.")
    parser.add_argument(
        "--detection_file", default=None,
        help="Path to custom detections (optional).")
    parser.add_argument(
        "--update_ms", type=int, default=None,
        help="Milliseconds between consecutive frames. Defaults to the frame "
             "rate specified in seqinfo.ini, if available.")
    parser.add_argument(
        "--output_file", default=None,
        help="Filename of the (optional) output video.")
    parser.add_argument(
        "--show_false_alarms", action="store_true",
        help="Show false alarms as red bounding boxes.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        args.sequence_dir, args.result_file, args.show_false_alarms,
        args.detection_file, args.update_ms, args.output_file)
