import json

from scripts import ufc_ringside
from ufc_analyzer.vision import dataset, pipeline


def test_pose_lookup_hashes_videos_missing_from_the_raw_index(tmp_path, monkeypatch):
    video = tmp_path / "fight.mp4"
    video.write_bytes(b"not really a video")
    index = tmp_path / "index.json"
    index.write_text(json.dumps([{"path": "fight.mp4", "boxes": [[0, 0, 1, 1]], "live": [[10, 20]]}]))
    monkeypatch.setattr(dataset, "INDEX", index)
    seen = []

    def cache(sha, *args, **kwargs):
        seen.append(sha)
        return tmp_path / "missing.npz", None, None

    monkeypatch.setattr(pipeline, "_cache", cache)
    ufc_ringside._video_hash.cache_clear()
    assert ufc_ringside.pose_for("fight.mp4") is None  # no cache file, but the lookup itself must not fail
    assert seen == [dataset.file_hash(video)]
