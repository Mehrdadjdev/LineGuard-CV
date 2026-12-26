"""Virtual trigger line: exactly one inspection per part."""

from collections.abc import Sequence

from lineguard.tracking.tracker import Track, TrackState


class Trigger:
    """Fires when a confirmed track crosses ``line_x`` from left to right.

    If the detector missed the part or its corners in the crossing frame, the trigger waits
    for the next frame that has them, because the crop needs the measured corners. A track first
    seen beyond the line never fires: that part has no result and the PLC rejects it.
    """

    def __init__(self, line_x: float) -> None:
        self._line_x = line_x
        self._fired: set[int] = set()
        self._approaching: set[int] = set()
        self.lost_count = 0  # confirmed tracks that ended without firing
        self._next_part_id = 0

    def update(self, tracks: Sequence[Track]) -> list[tuple[int, Track]]:
        """Return ``(part_id, track)`` for every part triggered in this frame."""
        crossing = [
            t
            for t in tracks
            if t.state is TrackState.CONFIRMED
            and t.track_id not in self._fired
            and t.first_cx < self._line_x <= t.centre[0]
            and t.detection is not None
            and t.detection.quad is not None
        ]
        fired = []
        for track in sorted(crossing, key=lambda t: -t.centre[0]):  # leading part first
            self._fired.add(track.track_id)
            fired.append((self._next_part_id, track))
            self._next_part_id += 1
        alive = {t.track_id for t in tracks}
        self._fired &= alive
        self.lost_count += len(self._approaching - alive - {t.track_id for _, t in fired})
        self._approaching = {
            t.track_id
            for t in tracks
            if t.state is not TrackState.TENTATIVE and t.track_id not in self._fired
        }
        return fired
