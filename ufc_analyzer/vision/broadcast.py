"""Filter recorded broadcasts before updating fighter identities."""


def live_shot(t, live, image, people) -> bool:
    """Use reviewed round intervals in video seconds and RTMO detections."""
    # shortcut: replays must be outside live intervals, add clock continuity for unreviewed feeds.
    if not any(start <= t < end for start, end in live):
        return False

    height, width = image.shape[:2]
    for (_, _, w, h), joints, _ in people:
        # A cropped upper body can fill the shot even with spectators in the background.
        if h >= 0.85 * height and w >= 0.35 * width and not (joints[13:17, 2] > 0.3).any():
            return False
    # Two cropped fighters can each occupy less than half the screen.
    return any((joints[13:17, 2] > 0.3).any() for _, joints, _ in people)
