import sys
from types import SimpleNamespace

import pytest

from scripts import ufc_feedback as feedback
from scripts import ufc_monitor


@pytest.mark.parametrize("stale", [False, True])
def test_monitor_undo_targets_its_last_saved_revision(tmp_path, monkeypatch, capsys, stale):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    clip = tmp_path / "clip.mp4"
    clip.touch()
    keys = iter("pauq")
    remaining = []

    def wait_key(_delay):
        key = next(keys)
        if key == "u":
            (saved,) = feedback.marks("fight", clip.name)
            assert saved["fighter"] == "A"
            if stale:
                feedback.mark("fight", clip.name, 0, "b", target=saved["id"])
                remaining.extend(feedback.marks("fight", clip.name))
            remaining.append(feedback.mark("fight", clip.name, 1, "s"))
        return ord(key)

    cap = SimpleNamespace(
        get=lambda _: 30,
        isOpened=lambda: True,
        read=lambda: (True, SimpleNamespace(shape=(10, 20))),
        release=lambda: None,
    )
    cv2 = SimpleNamespace(
        CAP_PROP_FPS=0,
        WND_PROP_VISIBLE=0,
        VideoCapture=lambda _: cap,
        imshow=lambda *_: None,
        waitKey=wait_key,
        getWindowProperty=lambda *_: 1,
        destroyAllWindows=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setattr(ufc_monitor, "track", lambda *_: iter([{"boxes": [None, None]}] * 4))
    monkeypatch.setattr(ufc_monitor, "overlay", lambda *_: None)

    assert ufc_monitor.monitor(str(clip), boxes=[0, 0, 8, 8, 9, 0, 8, 8], fight="fight") == 4
    assert feedback.marks("fight", clip.name) == remaining
    assert capsys.readouterr().err == ("That mark was changed since; undo refused\n" if stale else "")
