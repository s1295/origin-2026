

## SAFEWATCH – AI-Based Public Safety Monitoring System

SafeWatch is an AI-powered video surveillance system that detects suspicious or dangerous behavior in real time.
It integrates object detection, tracking, behavior analysis, number plate recognition, and automated email alerts with evidence capture.

---

1. PROJECT STRUCTURE

---

Key files:

main.py
Entry point of the application. Handles the video loop and connects detection, tracking, behaviour analysis, OCR, and alert systems.

config.py
Central configuration file for video settings, model parameters, tracking settings, behaviour thresholds, OCR, SMTP, and file paths.

detection.py
Implements YOLOv8-based object detection (ObjectDetector class).

tracking.py
Implements Deep SORT tracking (ObjectTracker class).

behaviour.py
Contains heuristic-based behaviour analysis logic (BehaviourAnalyzer class).

number_plate.py
Performs number plate recognition using EasyOCR.

alert.py
Sends email alerts (SMTP) with incident details and attached screenshots.

utils.py
Helper functions including:

* Distance calculation
* Speed estimation
* Timestamp formatting
* IncidentRecorder for saving images and clips

requirements.txt
Lists all required Python dependencies.

Folders:

models/
Stores YOLO model weights (example: yolov8n.pt).

evidence/
Automatically created folder that stores:

* Incident images (JPEG)
* Short video clips (MP4)

---

2. SMTP EMAIL CONFIGURATION

---

Set the following environment variables to enable email alerts:

$env:SAFEWATCH_SMTP_SERVER   = "smtp.gmail.com"
$env:SAFEWATCH_SMTP_PORT     = "587"
$env:SAFEWATCH_SMTP_USER     = "[your_email@gmail.com](mailto:your_email@gmail.com)"
$env:SAFEWATCH_SMTP_PASSWORD = "your_16_char_app_password"
$env:SAFEWATCH_FROM_EMAIL    = "[your_email@gmail.com](mailto:your_email@gmail.com)"
$env:SAFEWATCH_TO_EMAIL      = "[recipient@example.com](mailto:recipient@example.com)"

Important: Use a Gmail App Password, not your normal Gmail password.

---

3. WHAT HAPPENS ON EACH FRAME

---

Step 1: Frame Capture
The system reads a frame from the webcam or video file.

Step 2: Object Detection (YOLOv8)
ObjectDetector.detect() detects objects and returns:

* Bounding boxes
* Class labels
* Confidence scores

Objects are categorized as:

* person
* vehicle
* other

Step 3: Object Tracking (Deep SORT)
ObjectTracker.update() assigns a stable track_id and returns:

* Bounding box
* Centroid
* Label type
* Confidence score

Step 4: Behaviour Analysis
BehaviourAnalyzer.analyze() tracks motion history per object ID and detects:

Harassment / Chasing

* Two persons very close
* High average speed

Dragging

* Prolonged fast movement
* Large displacement

Possible Kidnapping

* Person close to a vehicle
* Person disappears
* Vehicle moves away

Thresholds are defined in config.behaviour.

The analyzer returns:

* Incident type
* Description
* Frame index
* Optional vehicle ID

Step 5: Evidence Recording
IncidentRecorder saves:

* A JPEG image of the incident
* A short MP4 video clip (configurable length)

Step 6: Number Plate Recognition (Optional)
If a vehicle is involved:

* The vehicle area is cropped
* EasyOCR extracts the plate text

Step 7: Email Alert
send_alert_email() creates an email containing:

* Incident type
* Timestamp
* Description
* Optional plate number

The incident image is attached and sent via SMTP.

Step 8: Display Mode (--display)
When enabled, the system shows:

* Bounding boxes and labels
* Recent incident summaries
* A persistent “DANGER” banner after any incident occurs

---

4. CONFIGURATION

---

All tuning is done in config.py.

VideoConfig

* source
* frame_width
* frame_height
* fps

ModelConfig

* yolo_model_path (example: models/yolov8n.pt)
* device (cpu or cuda via SAFEWATCH_DEVICE)
* conf_threshold
* iou_threshold

TrackingConfig
Deep SORT parameters:

* max_age
* max_distance
* nn_budget

BehaviourConfig
Thresholds for:

* Harassment detection
* Chasing detection
* Dragging detection
* Kidnapping detection

OCRConfig

* Languages
* GPU toggle for EasyOCR

AlertConfig

* SMTP settings (from environment variables)

PathsConfig

* evidence_dir
* models_dir

---

5. FUTURE IMPROVEMENTS

---

* Better normalization of behaviour thresholds based on frame resolution
* Fine-tuning YOLO on CCTV-specific harassment/kidnapping datasets
* Web dashboard for live monitoring and reviewing incidents
* User interface or config-based setup for camera sources, SMTP, and behaviour thresholds

