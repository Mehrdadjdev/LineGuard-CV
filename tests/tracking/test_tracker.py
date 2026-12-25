import pytest

from lineguard.config import TrackerConfig
from lineguard.detection import Detection
from lineguard.tracking import Tracker, TrackState

DT = 1 / 30


def box(cx: float, cy: float = 360.0, size: float = 288.0) -> Detection:
    half = size / 2
    return Detection((cx - half, cy - half, cx + half, cy + half), 1.0)


def test_track_is_confirmed_after_min_hits() -> None:
    tracker = Tracker(TrackerConfig(min_hits=3))
    states = [tracker.update([box(200 + 16 * i)], i * DT)[0].state for i in range(4)]
    assert states == [TrackState.TENTATIVE] * 2 + [TrackState.CONFIRMED] * 2


def test_identity_survives_a_gap_and_position_is_predicted() -> None:
    tracker = Tracker(TrackerConfig(max_age=5))
    for i in range(10):
        (track,) = tracker.update([box(200 + 16 * i)], i * DT)
    first_id = track.track_id
    for i in range(10, 13):
        (track,) = tracker.update([], i * DT)
        assert track.state is TrackState.LOST
        assert track.detection is None
    assert track.centre[0] == pytest.approx(200 + 16 * 12, abs=3.0)
    (track,) = tracker.update([box(200 + 16 * 13)], 13 * DT)
    assert (track.track_id, track.state) == (first_id, TrackState.CONFIRMED)


def test_track_is_dropped_after_max_age() -> None:
    tracker = Tracker(TrackerConfig(max_age=2))
    for i in range(5):
        tracker.update([box(200 + 16 * i)], i * DT)
    assert len(tracker.update([], 5 * DT)) == 1
    assert len(tracker.update([], 6 * DT)) == 1
    assert tracker.update([], 7 * DT) == []
    assert tracker.lost_count == 1


def test_a_missed_tentative_track_is_dropped_at_once() -> None:
    tracker = Tracker(TrackerConfig(min_hits=3))
    tracker.update([box(200)], 0.0)
    assert tracker.update([], DT) == []
    assert tracker.lost_count == 0


def test_two_parts_keep_their_identity_whatever_the_detection_order() -> None:
    tracker = Tracker(TrackerConfig())
    history: dict[int, list[float]] = {}
    for i in range(20):
        pair = [box(200 + 16 * i), box(680 + 16 * i)]
        for track in tracker.update(pair if i % 2 else pair[::-1], i * DT):
            history.setdefault(track.track_id, []).append(track.centre[0])
    assert len(history) == 2
    for centres in history.values():
        assert len(centres) == 20
        assert centres == sorted(centres)


def test_distant_detection_starts_a_new_track() -> None:
    tracker = Tracker(TrackerConfig())
    for i in range(5):
        tracker.update([box(200 + 16 * i)], i * DT)
    tracks = tracker.update([box(900)], 5 * DT)
    assert len(tracks) == 2
    assert {t.state for t in tracks} == {TrackState.LOST, TrackState.TENTATIVE}


def test_time_must_advance() -> None:
    tracker = Tracker(TrackerConfig())
    tracker.update([], 1.0)
    with pytest.raises(ValueError, match="advance"):
        tracker.update([], 1.0)
