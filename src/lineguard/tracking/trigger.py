"""Virtual trigger line: exactly one inspection per part."""

from collections.abc import Sequence

from lineguard.tracking.tracker import Track, TrackState


class Trigger:
    """Fires when a confirmed track crosses ``line_x`` from left to right.

    If the detector missed the part in the crossing frame, the trigger waits for the next
    frame with a detection, because the crop needs the measured corners. A track first
    seen beyond the line never fires: that part has no result and the PLC rejects it.
    """

    def __init__(self, line_x: float) -> None:
        self._line_x = line_x
        self._fired: set[int] = set()
        self._next_part_id = 0

    def update(self, tracks: Sequence[Track]) -> list[tuple[int, Track]]:
        """Return ``(part_id, track)`` for every part triggered in this frame."""
        crossing = [
            t
            for t in tracks
            if t.state is TrackState.CONFIRMED
            and t.track_id not in self._fired
            and t.first_cx < self._line_x <= t.centre[0]
        ]
        fired = []
        for track in sorted(crossing, key=lambda t: -t.centre[0]):  # leading part first
            self._fired.add(track.track_id)
            fired.append((self._next_part_id, track))
            self._next_part_id += 1
        self._fired &= {t.track_id for t in tracks}
        return fired
