"""
Centroid-based vehicle tracker with count line crossing detection.
Tracks individual vehicles frame-to-frame and detects when they
cross a configured count line, producing +1 (entry) or -1 (exit) events.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from detector import VehicleDetection, detection_center


@dataclass
class CountLine:
    """A line across the camera view that detects vehicle crossings."""
    start: list       #[x, y]
    end: list         #[x, y]
    deadband: float   #Pixels of dead zone around the line to prevent flickering


@dataclass
class TrackState:
    """Internal state for a tracked vehicle."""
    track_id: int
    center: tuple
    bbox: list
    missing_frames: int = 0
    line_side: str = ""    #"positive", "negative", or "" if not yet determined


def load_count_line(config_path):
    """Load count line from a lot config JSON file."""
    path = Path(config_path)
    if not path.exists():
        print(f"[Tracker] Config not found: {config_path}, using default center line")
        return CountLine(start=[0, 240], end=[640, 240], deadband=20.0)

    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)

    line_data = config.get("count_line", {})
    return CountLine(
        start=line_data.get("start", [0, 240]),
        end=line_data.get("end", [640, 240]),
        deadband=float(line_data.get("deadband", 20.0)),
    )


def signed_distance(point, line):
    """
    Compute signed distance from a point to the count line.
    Positive = one side, negative = the other side.
    """
    x1, y1 = line.start
    x2, y2 = line.end
    px, py = point
    numerator = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
    denominator = math.hypot(x2 - x1, y2 - y1) or 1.0
    return numerator / denominator


def classify_side(distance, deadband):
    """Determine which side of the line a point is on, with deadband."""
    if distance > deadband:
        return "positive"
    if distance < -deadband:
        return "negative"
    return "middle"


class CentroidTracker:
    """
    Tracks vehicles by matching detections to existing tracks using
    closest centroid distance. Detects when tracked vehicles cross
    the count line and returns +1 (entry) or -1 (exit) events.
    """

    def __init__(self, count_line, max_distance=70.0, max_missing=10):
        self.count_line = count_line
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.next_track_id = 1
        self.tracks = {}       #track_id -> TrackState
        self.entry_count = 0
        self.exit_count = 0

    def update(self, detections):
        """
        Process a new set of detections.

        Args:
            detections: list[VehicleDetection] from the detector.

        Returns:
            events: list[int] — each element is +1 (entry) or -1 (exit)
            tracked: dict[int, tuple] — current track_id -> center point
        """
        events = []
        unmatched_track_ids = set(self.tracks.keys())
        matched_track_ids = set()

        for detection in detections:
            center = detection_center(detection)

            #Find closest existing track
            track_id = self._find_closest_track(center, unmatched_track_ids)

            if track_id is None:
                #New vehicle, create a track
                track_id = self.next_track_id
                self.next_track_id += 1

                #Determine which side of the line it started on
                dist = signed_distance(center, self.count_line)
                side = classify_side(dist, self.count_line.deadband)

                self.tracks[track_id] = TrackState(
                    track_id=track_id,
                    center=center,
                    bbox=detection.bbox,
                    line_side=side,
                )
            else:
                #Update existing track
                unmatched_track_ids.discard(track_id)
                track = self.tracks[track_id]
                track.center = center
                track.bbox = detection.bbox
                track.missing_frames = 0

                #Check for line crossing
                event = self._check_crossing(track, center)
                if event != 0:
                    events.append(event)

            matched_track_ids.add(track_id)

        #Remove tracks that have been missing too long
        for track_id in list(self.tracks.keys()):
            if track_id in matched_track_ids:
                continue
            self.tracks[track_id].missing_frames += 1
            if self.tracks[track_id].missing_frames > self.max_missing:
                del self.tracks[track_id]

        tracked = {tid: t.center for tid, t in self.tracks.items()}
        return events, tracked

    def _find_closest_track(self, center, candidates):
        """Find the closest existing track within max_distance."""
        best_id = None
        best_dist = self.max_distance

        for track_id in candidates:
            track = self.tracks[track_id]
            dist = math.dist(center, track.center)
            if dist < best_dist:
                best_dist = dist
                best_id = track_id

        return best_id

    def _check_crossing(self, track, center):
        """
        Check if a track has crossed the count line.
        Returns +1 for entry, -1 for exit, 0 for no crossing.
        """
        dist = signed_distance(center, self.count_line)
        current_side = classify_side(dist, self.count_line.deadband)

        #Skip if in the deadband zone
        if current_side == "middle":
            return 0

        previous_side = track.line_side

        #First time seeing this track on a definite side
        if previous_side == "" or previous_side == "middle":
            track.line_side = current_side
            return 0

        #No change
        if current_side == previous_side:
            return 0

        #Crossing detected
        track.line_side = current_side

        if previous_side == "negative" and current_side == "positive":
            self.entry_count += 1
            return 1    #+1 entry
        elif previous_side == "positive" and current_side == "negative":
            self.exit_count += 1
            return -1   #-1 exit

        return 0