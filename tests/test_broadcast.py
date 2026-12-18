import numpy as np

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
