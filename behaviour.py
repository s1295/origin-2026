from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from config import config
from utils import compute_speed, euclidean_distance


@dataclass
class TrackState:
    """Simple container for the history of a single tracked object."""

    label_type: str
    history: List[Tuple[int, Tuple[float, float], float]] = field(default_factory=list)
    last_seen_frame: int = 0


@dataclass
class PotentialKidnapping:
    """Book-keeping for a person–vehicle pair that might indicate kidnapping."""

    person_id: int
    vehicle_id: int
    start_frame: int
    last_person_seen_frame: int
    initial_vehicle_pos: Tuple[float, float]
    triggered: bool = False


class BehaviourAnalyzer:
    """
    Heuristic incident detection on top of object tracks.

    It looks for:
    - people that get unusually close (harassment / chasing),
    - individuals being dragged over a distance,
    - people disappearing near a vehicle that then drives away (kidnapping).
    """

    def __init__(self, fps: int, frame_size: Tuple[int, int]) -> None:
        self.fps = fps
        self.frame_size = frame_size

        # Map track_id -> TrackState
        self.tracks: Dict[int, TrackState] = {}

        # Candidate person–vehicle pairs for potential kidnapping
        self.kidnapping_pairs: List[PotentialKidnapping] = []

        # Used to avoid spamming incidents every frame
        self.last_incident_frame: int = -10_000

        # Thresholds in pixels / frames read directly from config
        self.harassment_distance_px = config.behaviour.harassment_distance
        self.kidnapping_proximity_px = config.behaviour.kidnapping_proximity
        self.kidnapping_move_px = config.behaviour.kidnapping_vehicle_move_distance

    # ---- internal helpers -------------------------------------------------

    def _update_tracks(self, tracked_objects: List[Dict[str, Any]], frame_idx: int) -> None:
        """
        Refresh per-track history with the latest centroids and estimated speeds.
        """
        for obj in tracked_objects:
            track_id = int(obj["track_id"])
            centroid = obj["centroid"]
            label_type = obj["label_type"]

            if track_id not in self.tracks:
                self.tracks[track_id] = TrackState(label_type=label_type)

            state = self.tracks[track_id]
            state.label_type = label_type
            state.last_seen_frame = frame_idx
            state.history.append((frame_idx, centroid, 0.0))

            # Estimate speed based on the last two positions.
            if len(state.history) >= 2:
                (f1, p1, _), (f2, p2, _) = state.history[-2], state.history[-1]
                dt = (f2 - f1) / float(self.fps)
                speed = compute_speed(p1, p2, dt)
                state.history[-1] = (f2, p2, speed)

            # Keep a sliding window of history to avoid unbounded growth.
            max_history = self.fps * 10
            if len(state.history) > max_history:
                state.history = state.history[-max_history:]

    def _detect_harassment_or_chase(self, frame_idx: int) -> List[Dict[str, Any]]:
        incidents: List[Dict[str, Any]] = []

        person_ids = [tid for tid, st in self.tracks.items() if st.label_type == "person"]

        for i in range(len(person_ids)):
            for j in range(i + 1, len(person_ids)):
                id_a, id_b = person_ids[i], person_ids[j]
                state_a, state_b = self.tracks[id_a], self.tracks[id_b]
                if not state_a.history or not state_b.history:
                    continue

                _, pos_a, speed_a = state_a.history[-1]
                _, pos_b, speed_b = state_b.history[-1]

                distance = euclidean_distance(pos_a, pos_b)
                if distance >= self.harassment_distance_px:
                    continue

                avg_speed = (speed_a + speed_b) / 2.0
                if avg_speed > config.behaviour.chase_min_speed:
                    incidents.append(
                        {
                            "type": "chasing",
                            "description": f"Potential chasing detected between persons {id_a} and {id_b}",
                            "frame_idx": frame_idx,
                            "tracks": [id_a, id_b],
                        }
                    )
                else:
                    incidents.append(
                        {
                            "type": "harassment",
                            "description": f"Potential harassment detected between persons {id_a} and {id_b}",
                            "frame_idx": frame_idx,
                            "tracks": [id_a, id_b],
                        }
                    )

        return incidents

    def _detect_dragging(self, frame_idx: int) -> List[Dict[str, Any]]:
        incidents: List[Dict[str, Any]] = []

        for track_id, state in self.tracks.items():
            if state.label_type != "person" or len(state.history) < 5:
                continue

            # Look at the last N seconds of motion for this person.
            window_frames = int(self.fps * config.behaviour.dragging_min_duration_sec)
            sub_history = state.history[-window_frames:]
            if len(sub_history) < 2:
                continue

            total_distance = 0.0
            for idx in range(1, len(sub_history)):
                _, prev_pos, _ = sub_history[idx - 1]
                _, curr_pos, _ = sub_history[idx]
                total_distance += euclidean_distance(prev_pos, curr_pos)

            speeds = [entry[2] for entry in sub_history]
            avg_speed = sum(speeds) / len(speeds)

            if avg_speed > config.behaviour.chase_min_speed and total_distance > self.harassment_distance_px:
                incidents.append(
                    {
                        "type": "dragging",
                        "description": f"Potential dragging detected involving person {track_id}",
                        "frame_idx": frame_idx,
                        "tracks": [track_id],
                    }
                )

        return incidents

    def _update_kidnapping_pairs(self, frame_idx: int) -> List[Dict[str, Any]]:
        incidents: List[Dict[str, Any]] = []

        persons = {tid: st for tid, st in self.tracks.items() if st.label_type == "person"}
        vehicles = {tid: st for tid, st in self.tracks.items() if st.label_type == "vehicle"}

        # 1) Refresh / create candidate pairs that are currently close.
        for person_id, person_state in persons.items():
            if not person_state.history:
                continue

            _, person_pos, _ = person_state.history[-1]

            for vehicle_id, vehicle_state in vehicles.items():
                if not vehicle_state.history:
                    continue

                _, vehicle_pos, _ = vehicle_state.history[-1]
                distance = euclidean_distance(person_pos, vehicle_pos)
                if distance >= self.kidnapping_proximity_px:
                    continue

                existing = next(
                    (
                        pair
                        for pair in self.kidnapping_pairs
                        if pair.person_id == person_id and pair.vehicle_id == vehicle_id
                    ),
                    None,
                )
                if existing is None:
                    self.kidnapping_pairs.append(
                        PotentialKidnapping(
                            person_id=person_id,
                            vehicle_id=vehicle_id,
                            start_frame=frame_idx,
                            last_person_seen_frame=frame_idx,
                            initial_vehicle_pos=vehicle_pos,
                        )
                    )
                else:
                    existing.last_person_seen_frame = frame_idx

        # 2) Evaluate existing pairs for disappearance + vehicle movement.
        to_remove: List[PotentialKidnapping] = []
        for pair in self.kidnapping_pairs:
            person_state = self.tracks.get(pair.person_id)
            vehicle_state = self.tracks.get(pair.vehicle_id)

            person_gone = (
                person_state is None
                or frame_idx - person_state.last_seen_frame >= config.behaviour.kidnapping_disappear_frames
            )
            vehicle_present = vehicle_state is not None and bool(vehicle_state.history)

            if not vehicle_present:
                to_remove.append(pair)
                continue

            _, current_vehicle_pos, _ = vehicle_state.history[-1]
            moved_distance = euclidean_distance(pair.initial_vehicle_pos, current_vehicle_pos)

            if person_gone and moved_distance > self.kidnapping_move_px and not pair.triggered:
                pair.triggered = True
                incidents.append(
                    {
                        "type": "kidnapping",
                        "description": (
                            f"Possible kidnapping: person {pair.person_id} disappeared near "
                            f"vehicle {pair.vehicle_id}, which then drove away."
                        ),
                        "frame_idx": frame_idx,
                        "tracks": [pair.person_id, pair.vehicle_id],
                        "vehicle_id": pair.vehicle_id,
                    }
                )

            # Drop stale pairs that have been around too long without triggering.
            max_pair_lifetime_frames = int(self.fps * 20)
            if frame_idx - pair.start_frame > max_pair_lifetime_frames:
                to_remove.append(pair)

        for pair in to_remove:
            if pair in self.kidnapping_pairs:
                self.kidnapping_pairs.remove(pair)

        return incidents

    # ---- public API --------------------------------------------------------

    def analyze(self, tracked_objects: List[Dict[str, Any]], frame_idx: int) -> List[Dict[str, Any]]:
        """
        Entry point per frame.

        Returns a (possibly empty) list of incident dictionaries with at least:
        - type: string label for the incident
        - description: human-readable explanation
        - frame_idx: index of the frame where it was detected
        - tracks: list of involved track IDs
        Optionally:
        - vehicle_id for kidnapping incidents
        """
        self._update_tracks(tracked_objects, frame_idx)

        harassment_chase = self._detect_harassment_or_chase(frame_idx)
        dragging = self._detect_dragging(frame_idx)
        kidnapping = self._update_kidnapping_pairs(frame_idx)

        incidents = harassment_chase + dragging + kidnapping

        # Simple debouncing so we don't report incidents every single frame.
        filtered: List[Dict[str, Any]] = []
        for incident in incidents:
            if frame_idx - self.last_incident_frame < config.behaviour.incident_min_frames_between:
                continue
            filtered.append(incident)
            self.last_incident_frame = frame_idx

        return filtered

