"""
Centroid-based vehicle tracker with trigger zone detection.
Tracks individual vehicles frame-to-frame and detects when they
enter configured entry/exit zones, producing +1 or -1 events.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from detector import VehicleDetection, detection_center


@dataclass
class TrackState:
    """Internal state for a tracked vehicle."""
    track_id: int
    center: tuple
    bbox: list
    missing_frames: int = 0
    in_entry_zone: bool = False
    in_exit_zone: bool = False
    counted_entry: bool = False   #Has this track already triggered an entry
    counted_exit: bool = False    #Has this track already triggered an exit


def point_in_polygon(point, polygon):
    """Check if a point is inside a polygon using OpenCV."""
    contour = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def load_zones(config_path):
    """
    Load entry and exit zone polygons from a lot config JSON file.

    Returns:
        entry_zone: list of [x, y] points, or empty list if not defined
        exit_zone: list of [x, y] points, or empty list if not defined
    """
    path = Path(config_path)
    if not path.exists():
        print(f"[Tracker] Config not found: {config_path}, using empty zones")
        return [], []

    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)

    entry_zone = config.get("entry_zone", [])
    exit_zone = config.get("exit_zone", [])

    if not entry_zone:
        print("[Tracker] WARNING: No entry_zone defined in config")
    if not exit_zone:
        print("[Tracker] WARNING: No exit_zone defined in config")

    return entry_zone, exit_zone


class CentroidTracker:
    """
    Tracks vehicles by matching detections to existing tracks using
    closest centroid distance. Detects when tracked vehicles enter
    the entry or exit trigger zones and returns +1 or -1 events.
    """

    def __init__(self, entry_zone, exit_zone, max_distance=70.0, max_missing=10):
        self.entry_zone = entry_zone
        self.exit_zone = exit_zone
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

                #Check if it spawned inside a zone already
                in_entry = self.entry_zone and point_in_polygon(center, self.entry_zone)
                in_exit = self.exit_zone and point_in_polygon(center, self.exit_zone)

                self.tracks[track_id] = TrackState(
                    track_id=track_id,
                    center=center,
                    bbox=detection.bbox,
                    in_entry_zone=in_entry,
                    in_exit_zone=in_exit,
                    #If it spawned inside a zone, mark it as already counted
                    #so it doesn't trigger on first appearance
                    counted_entry=in_entry,
                    counted_exit=in_exit,
                )
            else:
                #Update existing track
                unmatched_track_ids.discard(track_id)
                track = self.tracks[track_id]
                track.center = center
                track.bbox = detection.bbox
                track.missing_frames = 0

                #Check for zone transitions
                event = self._check_zones(track, center)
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

    def _check_zones(self, track, center):
        """
        Check if a track has entered a trigger zone.
        Returns +1 for entry, -1 for exit, 0 for no event.
        A track can only trigger each zone once to prevent double counting.
        If a track leaves a zone, it can trigger again on re-entry.
        """
        #Check entry zone
        if self.entry_zone:
            was_in_entry = track.in_entry_zone
            now_in_entry = point_in_polygon(center, self.entry_zone)
            track.in_entry_zone = now_in_entry

            #Transitioned from outside to inside
            if now_in_entry and not was_in_entry and not track.counted_entry:
                track.counted_entry = True
                self.entry_count += 1
                return 1    #+1 entry

            #Left the zone, allow future re-entry
            if not now_in_entry and was_in_entry:
                track.counted_entry = False

        #Check exit zone
        if self.exit_zone:
            was_in_exit = track.in_exit_zone
            now_in_exit = point_in_polygon(center, self.exit_zone)
            track.in_exit_zone = now_in_exit

            #Transitioned from outside to inside
            if now_in_exit and not was_in_exit and not track.counted_exit:
                track.counted_exit = True
                self.exit_count += 1
                return -1   #-1 exit

            #Left the zone, allow future re-entry
            if not now_in_exit and was_in_exit:
                track.counted_exit = False

        return 0