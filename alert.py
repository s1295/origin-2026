import smtplib
import os
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from typing import Optional

from config import config


def send_email(
    incident_type: str,
    description: str,
    timestamp_str: str,
    image_path: str,
    plate_text: Optional[str] = None,
) -> None:
    if not (config.alert.smtp_server and config.alert.smtp_user and config.alert.to_email):
        print("[SafeWatch] Email NOT sent: SMTP not configured. Set SAFEWATCH_SMTP_SERVER, SAFEWATCH_SMTP_USER, SAFEWATCH_TO_EMAIL (and password).")
        return

    sub = "ALERT: Suspicious Activity Detected"

    body_lines = [
        f"Incident type: {incident_type}",
        f"Time: {timestamp_str}",
        "",
        f"Details: {description}",
    ]

    if plate_text:
        body_lines.append("")
        body_lines.append(f"Detected vehicle number plate: {plate_text}")

    body = "\n".join(body_lines)

    msg = MIMEMultipart()
    msg["From"] = config.alert.from_email or config.alert.smtp_user
    msg["To"] = config.alert.to_email
    msg["Subject"] = sub

    msg.attach(MIMEText(body, "plain"))

    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(f.read())
        encoders.encode_base64(part)
        filename = os.path.basename(image_path)
        part.add_header("Content-Disposition", f'attachment; filename="{filename}"')
        msg.attach(part)

        try:
            server = smtplib.SMTP(config.alert.smtp_server, config.alert.smtp_port)
            server.starttls()
            server.login(config.alert.smtp_user, config.alert.smtp_password)
            server.send_message(msg)
            server.quit()
            print("[SafeWatch] Alert email sent to", config.alert.to_email)
        except Exception as e:
            print("[SafeWatch] Failed to send alert email:", e)


def send_alert_email(
    incident_type: str,
    description: str,
    timestamp_str: str,
    image_path: str,
    plate_text: Optional[str] = None,
) -> None:
    send_email(incident_type, description, timestamp_str, image_path, plate_text)