import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="score bug tests need OpenCV (pip install -e '.[vision]')")

from ufc_analyzer.vision import broadcast as bc
from ufc_analyzer.vision.broadcast import live_shot


def test_broadcast_skips_breaks_and_closeups():
    image = np.zeros((360, 640, 3), np.uint8)
    live = [(10, 310), (370, 670)]
    wide = [((90, 40, 120, 300), np.ones((17, 3)), 0.9)]
    assert live_shot(10, live, image, wide)
    assert not live_shot(310, live, image, wide)
    assert not live_shot(350, live, image, wide)
    assert live_shot(370, live, image, wide)
    assert not live_shot(670, live, image, wide)
    assert not live_shot(400, live, image, [])
    joints = np.ones((17, 3))
    joints[13:, 2] = 0.1
    close = ((130, 0, 390, 360), joints, 0.95)
    assert not live_shot(400, live, image, [close, *wide])
    joints[13, 2] = 0.9
    assert live_shot(400, live, image, [close, *wide])
    cropped = ((90, 0, 160, 320), np.zeros((17, 3)), 0.9)
    assert not live_shot(400, live, image, [cropped, cropped])


# --- score bug reader, on synthetic frames drawn with OpenCV fonts (no broadcast footage) ---

FONT = cv2.FONT_HERSHEY_DUPLEX


def _text(img, s, x, y, scale):
    cv2.putText(img, s, (x, y), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _glyph_templates():
    """Digit, round and letter templates cut from the same synthetic drawing the frames use."""
    out = {}
    for ch in "0123456789":
        img = np.zeros((40, 40, 3), np.uint8)
        _text(img, ch, 5, 30, 1.0)
        ((_, v),) = bc.segment(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 150, 13, 26)
        out["c" + ch + "_0"] = v
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        img = np.zeros((30, 30, 3), np.uint8)
        _text(img, ch, 4, 20, 0.5)
        found = bc.segment(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 150, 8, 15)
        if len(found) == 1:
            out["n" + ch + "_0"] = found[0][1]
    logo = np.full((24, 58), 30, np.uint8)
    cv2.putText(logo, "UFC", (2, 19), cv2.FONT_HERSHEY_TRIPLEX, 0.8, 255, 2, cv2.LINE_AA)
    out["logo_ufc"] = logo
    # Other layouts need templates too; unmatchable noise keeps them from firing.
    rng = np.random.default_rng(0)
    out["logo_300"] = rng.integers(0, 255, (34, 44), dtype=np.uint8)
    out["logo_ufcp"] = rng.integers(0, 255, (23, 61), dtype=np.uint8)
    return out


def _frame(templates, clock="3:27", left="EDWARDS", right="PRATES", bug=True):
    rng = np.random.default_rng(1)
    img = rng.integers(90, 130, (720, 1280, 3), dtype=np.uint8)
    if not bug:
        return img
    lx, ly = 540, 632
    img[ly - 6 : ly + 30, lx - 20 : lx + 220] = 12  # dark centre panel
    img[ly - 6 : ly + 30, lx - 215 : lx - 22] = 70  # name bars
    img[ly - 6 : ly + 30, lx + 212 : lx + 440] = 70
    img[ly : ly + 24, lx : lx + 58] = templates["logo_ufc"][:, :, None]
    for i, ch in enumerate(clock):
        _text(img, ch, lx + 74 + 15 * i, ly + 21, 1.0)
    _text(img, left, lx - 200, ly + 18, 0.5)
    _text(img, right, lx + 230, ly + 18, 0.5)
    return img


def test_bug_not_seen_without_the_graphic():
    templates = _glyph_templates()
    assert not bc.read_bug(_frame(templates, bug=False), templates=templates).seen


def test_bug_clock_is_read_from_glyph_templates():
    templates = _glyph_templates()
    got = bc.read_bug(_frame(templates, clock="3:27"), templates=templates)
    assert got.seen and got.clock_left == 207.0
    assert bc.read_bug(_frame(templates, clock="0:05"), templates=templates).clock_left == 5.0
    # an unreadable clock box is "not read", never a guess
    assert bc.read_bug(_frame(templates, clock="::"), templates=templates).clock_left is None


def test_names_match_this_fight_only_in_either_order():
    templates = _glyph_templates()
    img = _frame(templates)
    fighters = ("Leon Edwards", "Carlos Prates")
    assert bc.read_bug(img, fighters, templates).names == fighters
    assert bc.read_bug(img, fighters[::-1], templates).names == fighters  # report left, right
    assert bc.read_bug(img, ("Alex Pereira", "Sean Strickland"), templates).names == (None, None)
    assert bc.read_bug(img, (), templates).names == (None, None)


def test_audio_comes_from_track_metadata(tmp_path):
    silent = tmp_path / "silent.mp4"
    out = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(5):
        out.write(np.zeros((48, 64, 3), np.uint8))
    out.release()
    assert bc.audio_present(silent) is False
    with_audio = tmp_path / "a.mp4"  # minimal moov holding a sound handler box
    hdlr = b"hdlr" + bytes(4) + b"\0\0\0\0soun"
    moov = (len(hdlr) + 8).to_bytes(4, "big") + b"moov" + hdlr
    with_audio.write_bytes((16).to_bytes(4, "big") + b"ftypisom" + bytes(4) + moov)
    assert bc.audio_present(with_audio) is True
    assert bc.audio_present(tmp_path / "missing.mp4") is None


def test_file_bug_reads_one_frame(tmp_path):
    templates = _glyph_templates()
    path = tmp_path / "bug.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (1280, 720))
    for _ in range(3):
        out.write(_frame(templates))
    out.release()
    assert bc.read_file_bug(path, 0.2).seen is False  # shipped templates do not match a synthetic logo
    assert bc.read_file_bug(path, 99) is None


def test_names_never_reach_a_feature_list():
    from pathlib import Path

    from ufc_analyzer.features import FEATURES
    from ufc_analyzer.vision import contact_features as cf

    columns = [*FEATURES, *cf.SHARED, *cf.FIGHTER]
    assert not any("name" in c.lower() or "bug" in c.lower() for c in columns)
    assert set(bc.Bug.__dataclass_fields__) == {"seen", "round", "clock_left", "names"}
    vision = Path(bc.__file__).parent
    for module in ("contact_features.py", "position_model.py", "stages.py", "danger.py", "fight_state.py"):
        source = (vision / module).read_text()
        assert "broadcast" not in source, module


def test_missing_templates_read_as_no_bug(monkeypatch, tmp_path):
    monkeypatch.setattr(bc, "TEMPLATES", tmp_path / "none.npz")
    bc._templates.cache_clear()
    try:
        assert bc.read_bug(np.zeros((720, 1280, 3), np.uint8)).seen is False
    finally:
        bc._templates.cache_clear()
