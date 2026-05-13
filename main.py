"""
Parking lot vehicle monitor for Raspberry Pi.

Captures frames from a USB webcam, detects vehicles, tracks them
using centroid matching, and publishes +1 (entry) or -1 (exit)
events over MQTT when vehicles enter configured trigger zones.

Usage:
    Mock mode (one vehicle enters):     python main.py --mock
    Mock test (continuous crossings):   python main.py --mock-test
    Mock test with preview:             python main.py --mock-test --preview
    Live mode (camera + YOLOv8):        python main.py
    Live mode with preview:             python main.py --preview
"""

import os
import sys
import time
import argparse
import signal
from dotenv import load_dotenv

from detector import MockDetector, CyclingMockDetector, YOLODetector, detection_center
from tracker import CentroidTracker, load_zones
from camera import Camera
from mqtt_client import ParkingMQTTClient

#Load environment variables from .env
load_dotenv()


#Configuration
#Pi information
LOT_ID = os.getenv("LOT_ID")
PI_ID = os.getenv("PI_ID")

#MQTT information
MQTT_BROKER = os.getenv("MQTT_BROKER")
MQTT_PORT = int(os.getenv("MQTT_PORT", "8883"))
MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")

#Model
MODEL_PATH = os.getenv("MODEL_PATH", "yolov8n.pt")
CONFIDENCE = float(os.getenv("CONFIDENCE", "0.5"))

#Camera information
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "640"))
FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", "480"))

#Tracker settings
LOT_CONFIG = os.getenv("LOT_CONFIG", "lot_config.json")
MAX_TRACK_DISTANCE = float(os.getenv("MAX_TRACK_DISTANCE", "70.0"))
MAX_MISSING_FRAMES = int(os.getenv("MAX_MISSING_FRAMES", "10"))

#Seconds between heartbeat messages
HEARTBEAT_INTERVAL = int(os.getenv("HEARTBEAT_INTERVAL", "60"))

#Delay between frames in mock mode (seconds)
MOCK_DELAY = float(os.getenv("MOCK_DELAY", "0.1"))


#Globals for clean shutdown

running = True


def signal_handler(sig, frame):
    """Handle Ctrl+C for clean shutdown."""
    global running
    print("\n[Main] Shutting down...")
    running = False


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def validate_config():
    """Make sure all required env variables are set."""
    missing = []
    if not MQTT_BROKER:
        missing.append("MQTT_BROKER")
    if not MQTT_USERNAME:
        missing.append("MQTT_USERNAME")
    if not MQTT_PASSWORD:
        missing.append("MQTT_PASSWORD")
    if not LOT_ID:
        missing.append("LOT_ID")
    if not PI_ID:
        missing.append("PI_ID")

    if missing:
        print(f"[Main] ERROR: Missing environment variables: {', '.join(missing)}")
        print("[Main] Make sure your .env file is set up. See template.env")
        sys.exit(1)


def draw_preview(frame, detections, tracked, tracker, use_mock, mock_test):
    """Draw detection overlay with trigger zones on the preview frame."""
    import cv2
    import numpy as np

    display = frame.copy()

    #Draw entry zone (green overlay)
    if tracker.entry_zone:
        pts = np.array(tracker.entry_zone, dtype=np.int32)
        overlay = display.copy()
        cv2.fillPoly(overlay, [pts], (0, 180, 0))
        display = cv2.addWeighted(overlay, 0.3, display, 0.7, 0)
        cv2.polylines(display, [pts], True, (0, 255, 0), 2)
        cx = sum(p[0] for p in tracker.entry_zone) // len(tracker.entry_zone)
        cy = sum(p[1] for p in tracker.entry_zone) // len(tracker.entry_zone)
        cv2.putText(display, "ENTRY", (cx - 30, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    #Draw exit zone (red overlay)
    if tracker.exit_zone:
        pts = np.array(tracker.exit_zone, dtype=np.int32)
        overlay = display.copy()
        cv2.fillPoly(overlay, [pts], (0, 0, 180))
        display = cv2.addWeighted(overlay, 0.3, display, 0.7, 0)
        cv2.polylines(display, [pts], True, (0, 0, 255), 2)
        cx = sum(p[0] for p in tracker.exit_zone) // len(tracker.exit_zone)
        cy = sum(p[1] for p in tracker.exit_zone) // len(tracker.exit_zone)
        cv2.putText(display, "EXIT", (cx - 25, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    #Draw detection bounding boxes
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(display, (x1, y1), (x2, y2), (255, 0, 0), 2)

    #Draw track IDs at center points
    for track_id, center in tracked.items():
        cv2.circle(display, center, 5, (0, 255, 255), -1)
        cv2.putText(display, f"T{track_id}", (center[0] + 8, center[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    #Draw HUD
    if mock_test:
        mode = "MOCK TEST"
    elif use_mock:
        mode = "MOCK"
    else:
        mode = "LIVE"

    cv2.rectangle(display, (10, 10), (300, 100), (0, 0, 0), -1)
    cv2.putText(display, f"Mode: {mode}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display, f"Entries: {tracker.entry_count}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(display, f"Exits: {tracker.exit_count}", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(display, f"Tracks: {len(tracked)}", (170, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return display


def run(use_mock=False, mock_test=False, show_preview=False):
    """Main detection, tracking, and publishing loop."""
    global running

    validate_config()

    #Set up camera so it is always active
    camera = Camera(device_index=CAMERA_INDEX, width=FRAME_WIDTH, height=FRAME_HEIGHT)

    #Set up detector for the correct mode
    if mock_test:
        print(f"[Main] Running in MOCK TEST mode (PI_ID: {PI_ID}, LOT_ID: {LOT_ID})")
        detector = CyclingMockDetector(frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)
    elif use_mock:
        print(f"[Main] Running in MOCK mode (PI_ID: {PI_ID}, LOT_ID: {LOT_ID})")
        detector = MockDetector(frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)
    else:
        print(f"[Main] Running in LIVE mode (PI_ID: {PI_ID}, LOT_ID: {LOT_ID})")
        detector = YOLODetector(model_path=MODEL_PATH, confidence=CONFIDENCE)

    #Load zone config and set up tracker
    entry_zone, exit_zone = load_zones(LOT_CONFIG)
    if entry_zone:
        print(f"[Main] Entry zone: {len(entry_zone)} points")
    if exit_zone:
        print(f"[Main] Exit zone: {len(exit_zone)} points")

    tracker = CentroidTracker(
        entry_zone=entry_zone,
        exit_zone=exit_zone,
        max_distance=MAX_TRACK_DISTANCE,
        max_missing=MAX_MISSING_FRAMES,
    )

    if show_preview:
        import cv2
        print("[Main] Preview window enabled (press 'q' to quit)")

    #Set up MQTT — pi_id added so payload matches aggregator format
    mqtt = ParkingMQTTClient(
        broker=MQTT_BROKER,
        port=MQTT_PORT,
        username=MQTT_USERNAME,
        password=MQTT_PASSWORD,
        lot_id=LOT_ID,
        pi_id=PI_ID,
    )

    #Wait briefly for MQTT connection
    time.sleep(2)

    last_heartbeat = time.time()

    print(f"[Main] Monitoring started")
    print("-" * 50)

    try:
        while running:
            #Get frame
            frame = camera.read()
            if frame is None:
                continue

            #Run detection
            detections = detector.detect(frame)

            #Update tracker and get zone entry events
            events, tracked = tracker.update(detections)

            #Publish each event individually as +1 or -1
            for event in events:
                mqtt.publish_event(event)

            #Show preview window if flag is set
            if show_preview:
                import cv2
                display = draw_preview(frame, detections, tracked, tracker, use_mock, mock_test)
                cv2.imshow("Parking Monitor", display)

                #Press q to quit
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[Main] Quit key pressed")
                    running = False
                    break

            #Periodic heartbeat to signal activity
            now = time.time()
            if now - last_heartbeat >= HEARTBEAT_INTERVAL:
                mqtt.publish_heartbeat()
                last_heartbeat = now

            #In mock mode slow down the loop
            if use_mock or mock_test:
                time.sleep(MOCK_DELAY)

    finally:
        print("[Main] Cleaning up...")
        print(f"[Main] Final counts - Entries: {tracker.entry_count}, Exits: {tracker.exit_count}")
        camera.release()
        if show_preview:
            import cv2
            cv2.destroyAllWindows()
        mqtt.disconnect()
        print("[Main] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parking Lot Vehicle Monitor")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with mock detector (single vehicle enters zone once)",
    )
    parser.add_argument(
        "--mock-test",
        action="store_true",
        help="Run with cycling mock detector to test entry and exit zones",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show a live camera preview window with tracking overlay",
    )
    args = parser.parse_args()

    run(use_mock=args.mock, mock_test=args.mock_test, show_preview=args.preview)