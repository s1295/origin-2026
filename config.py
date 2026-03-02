import os
from dataclasses import dataclass


@dataclass
class VideoConfig:
    source: str = "0"  # "0" for default webcam, or RTSP/HTTP/file path
    frame_width: int = 1280
    frame_height: int = 720
    fps: int = 25


@dataclass
class ModelConfig:
    # Path to YOLOv8 model; if not found locally, ultralytics will try to download
    yolo_model_path: str = os.path.join("models", "yolov8n.pt")
    device: str = "cuda" if os.environ.get("SAFEWATCH_DEVICE", "cpu") == "cuda" else "cpu"
    conf_threshold: float = 0.2
    iou_threshold: float = 0.45


@dataclass
class TrackingConfig:
    max_age: int = 30
    n_init: int = 3
    max_cosine_distance: float = 0.4
    nn_budget: int = 100


@dataclass
class BehaviourConfig:
    # distances in pixels (assuming 720p)
    harassment_distance: float = 120.0
    chase_min_speed: float = 3.0
    dragging_min_duration_sec: float = 2.0
    kidnapping_proximity: float = 150.0
    kidnapping_disappear_frames: int = 40
    kidnapping_vehicle_move_distance: float = 80.0
    incident_min_frames_between: int = 60


@dataclass
class OCRConfig:
    lang_list: tuple = ("en",)
    gpu: bool = False


@dataclass
class AlertConfig:
    # Fill these with your actual email account details
    smtp_server: str = "smtp.gmail.com"  # e.g. Gmail SMTP server
    smtp_port: int = 587                 # TLS port for most providers
    smtp_user: str = "sab**********@gmail.com"       # your email / SMTP login
    smtp_password: str = "" # app-specific password or SMTP password
    from_email: str = "sab********@gmail.com"      # sender address
    to_email: str = "sab*******@gmail.com"     # where alerts should be sent


@dataclass
class PathsConfig:
    evidence_dir: str = os.path.join("evidence")
    models_dir: str = os.path.join("models")


@dataclass
class AppConfig:
    video: VideoConfig = VideoConfig()
    model: ModelConfig = ModelConfig()
    tracking: TrackingConfig = TrackingConfig()
    behaviour: BehaviourConfig = BehaviourConfig()
    ocr: OCRConfig = OCRConfig()
    alert: AlertConfig = AlertConfig()
    paths: PathsConfig = PathsConfig()


config = AppConfig()

