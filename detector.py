"""
Vehicle detection module.
Returns bounding box detections for use with centroid tracking.
Provides MockDetector, CyclingMockDetector, and YOLODetector.
"""

from dataclasses import dataclass

#YOLOv8 class IDs for vehicles
VEHICLE_CLASSES = [2, 3, 5, 7]  #car, motorcycle, bus, truck


@dataclass
class VehicleDetection:
    """A single detected vehicle with bounding box info."""
    bbox: list       #[x1, y1, x2, y2]
    confidence: float
    class_id: int


def detection_center(detection):
    """Get the center point of a detection's bounding box."""
    x1, y1, x2, y2 = detection.bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


class VehicleDetector:
    """Base class for vehicle detection."""

    def detect(self, frame=None):
        """
        Run detection on a frame.

        Args:
            frame: Image frame from OpenCV (numpy array), or None for mock.

        Returns:
            list[VehicleDetection]: List of detected vehicles.
        """
        return []


class MockDetector(VehicleDetector):
    """
    Mock detector that simulates a single vehicle entering once.
    The vehicle moves from top to bottom, crosses the count line,
    then exits the frame. One +1 publish, then silence.
    """

    def __init__(self, frame_height=480):
        self.frame_count = 0
        self.vehicle_y = 50
        self.vehicle_speed = 30
        self.frame_height = frame_height
        self.active = True

    def detect(self, frame=None):
        if not self.active:
            return []

        self.frame_count += 1

        #Move vehicle downward
        self.vehicle_y += self.vehicle_speed

        #Vehicle has left the frame
        if self.vehicle_y > self.frame_height:
            self.active = False
            return []

        #Return a detection at the current position
        cx, cy = 320, self.vehicle_y
        w, h = 80, 60
        return [VehicleDetection(
            bbox=[cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2],
            confidence=0.95,
            class_id=2,
        )]


class CyclingMockDetector(VehicleDetector):
    """
    Mock detector that continuously spawns vehicles moving in both
    directions to test entry and exit line-crossing detection.
    Spawns an entering vehicle, then an exiting vehicle, and repeats.
    """

    def __init__(self, frame_width=640, frame_height=480, spawn_interval=20):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.spawn_interval = spawn_interval
        self.frame_count = 0
        self.next_spawn = 5
        self.spawn_index = 0
        self.vehicles = []

    def detect(self, frame=None):
        self.frame_count += 1

        #Spawn new vehicles periodically
        if self.frame_count >= self.next_spawn:
            if self.spawn_index % 2 == 0:
                #Entry: top to bottom
                self.vehicles.append({
                    "cx": 250, "cy": 50,
                    "w": 80, "h": 60,
                    "dy": 30,
                })
            else:
                #Exit: bottom to top
                self.vehicles.append({
                    "cx": 400, "cy": self.frame_height - 50,
                    "w": 80, "h": 60,
                    "dy": -30,
                })
            self.spawn_index += 1
            self.next_spawn = self.frame_count + self.spawn_interval

        #Move vehicles and build detections
        detections = []
        alive = []
        for v in self.vehicles:
            v["cy"] += v["dy"]

            #Keep if still in frame
            if 0 <= v["cy"] <= self.frame_height:
                alive.append(v)
                cx, cy = v["cx"], v["cy"]
                w, h = v["w"], v["h"]
                detections.append(VehicleDetection(
                    bbox=[cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2],
                    confidence=0.95,
                    class_id=2,
                ))

        self.vehicles = alive
        return detections


class YOLODetector(VehicleDetector):
    """
    Real detector using YOLOv8 Nano.
    Loads the model once on init, then reuses it for every detect() call.
    Returns a list of VehicleDetection objects.
    """

    def __init__(self, model_path="yolov8n.pt", confidence=0.5):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.confidence = confidence
        print(f"[Detector] YOLOv8 model loaded from {model_path}")

    def detect(self, frame=None):
        if frame is None:
            return []

        results = self.model.predict(frame, conf=self.confidence, verbose=False)[0]

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls)
            if cls_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(VehicleDetection(
                bbox=[int(x1), int(y1), int(x2), int(y2)],
                confidence=float(box.conf),
                class_id=cls_id,
            ))

        return detections