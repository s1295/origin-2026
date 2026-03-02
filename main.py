import argparse
from collections import deque
from datetime import datetime
from typing import Deque, List

import cv2

from alert import send_email
from behaviour import BehaviourAnalyzer
from config import config
from detection import ObjectDetector
from number_plate import NumberPlateRecognizer
from tracking import ObjectTracker
from utils import IncidentRecorder, ensure_dir


def parse_args() -> argparse.Namespace:
    """CLI options for selecting video source and enabling display."""
    parser = argparse.ArgumentParser(
        description="SafeWatch AI – Real-Time CCTV Crime Detection and Alert System"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=config.video.source,
        help='Video source: "0" for webcam, RTSP/HTTP URL, or path to a video file',
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show an annotated video window with detections and incidents",
    )
    return parser.parse_args()


def open_video_capture(source: str) -> cv2.VideoCapture:
    """Create and validate an OpenCV capture from the configured source."""
    if source == "0":
        cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def draw_annotations(frame, tracks, incidents: List[dict], danger_triggered: bool) -> None:
    """Overlay tracked objects, recent incidents, and a DANGER banner onto the frame."""
    # Draw bounding boxes and labels for all active tracks.
    for obj in tracks:
        x1, y1, x2, y2 = map(int, obj["bbox"])
        label = f"{obj['label_type']}#{obj['track_id']}"

        color = (0, 255, 0)
        if obj["label_type"] == "vehicle":
            color = (0, 255, 255)
        elif obj["label_type"] == "person":
            color = (255, 0, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    # Show a few of the most recent incidents in the top-left corner.
    y = 20
    for incident in incidents[-3:]:
        txt = f"{incident['type']} at frame {incident['frame_idx']}"
        cv2.putText(
            frame,
            txt,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        y += 20

    # Persistent DANGER banner as soon as any incident has occurred.
    if danger_triggered:
        cv2.putText(
            frame,
            "DANGER",
            (50, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (0, 0, 255),
            4,
            cv2.LINE_AA,
        )


def main() -> None:
    args = parse_args()

    # Make sure evidence and model folders exist.
    ensure_dir(config.paths.evidence_dir)
    ensure_dir(config.paths.models_dir)

    # Core components.
    detector = ObjectDetector()
    tracker = ObjectTracker()
    ocr = NumberPlateRecognizer()

    recorder = IncidentRecorder(
        config.paths.evidence_dir,
        clip_seconds=5,
        fps=config.video.fps,
    )

    cap = open_video_capture(args.source)

    # Prime the capture to determine frame size for behaviour analysis.
    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Could not read first frame from video source")

    frame_height, frame_width = first_frame.shape[:2]
    behaviour = BehaviourAnalyzer(
        fps=config.video.fps,
        frame_size=(frame_width, frame_height),
    )

    recent_frames: Deque = deque(maxlen=config.video.fps * 10)
    recent_frames.append(first_frame.copy())

    frame_idx = 1
    danger_triggered = False

    try:
        current_frame = first_frame

        while True:
            frame = current_frame

            # Run detection + tracking.
            detections = detector.detect(frame)
            tracks = tracker.update(frame, detections)
            incidents = behaviour.analyze(tracks, frame_idx)

            if incidents:
                danger_triggered = True

            # Persist evidence and send alerts for each incident.
            for incident in incidents:
                img_path = recorder.save_incident_image(frame)
                clip_path = recorder.save_incident_clip(
                    list(recent_frames),
                    (frame_width, frame_height),
                )

                plate_text = None
                vehicle_id = incident.get("vehicle_id")
                if vehicle_id is not None:
                    vehicle_track = next(
                        (t for t in tracks if t["track_id"] == vehicle_id),
                        None,
                    )
                    if vehicle_track:
                        plate_text = ocr.extract_plate_text(
                            frame,
                            vehicle_track["bbox"],
                        )

                timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                description = (
                    f"{incident['description']} "
                    f"(image: {img_path}, clip: {clip_path})"
                )

                send_email(
                    incident_type=incident["type"],
                    description=description,
                    timestamp_str=timestamp_str,
                    image_path=img_path,
                    plate_text=plate_text,
                )

            # Visualisation, if requested.
            if args.display:
                draw_annotations(frame, tracks, incidents, danger_triggered)
                cv2.imshow("SafeWatch AI", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

            # Grab the next frame; stop when the stream ends.
            ok, next_frame = cap.read()
            if not ok:
                break

            current_frame = next_frame
            recent_frames.append(current_frame.copy())
            frame_idx += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

