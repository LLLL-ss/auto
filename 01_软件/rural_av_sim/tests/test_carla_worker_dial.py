"""Verify the CARLA worker's independently delivered wheel dial and text pixels."""

from types import SimpleNamespace



import numpy as np

import pytest

from PIL import Image, ImageDraw



from ruralav import pipeline  # noqa: F401  Load the model libraries before Qt on Windows.

from ruralav.config import load_config

from ruralav.gui.worker import PlaybackWorker, to_qimage

from ruralav.types import FrameResult, RoadGeometry, SteeringOutput

from ruralav.viz.render import Renderer

from ruralav.viz.text import TextPainter





def test_identical_carla_dials_share_pixels_without_reusing_analysis_or_mutable_images():

    worker = PlaybackWorker({'vehicle': {'carla_navigation': True}}, 'live:unused')

    worker.preview_active = True

    worker.src = SimpleNamespace(fps=30.)

    worker.rend = Renderer(load_config())

    packets = []

    worker.frame_ready.connect(packets.append)



    def emit(idx, angle, speed, age=0.):

        result = FrameResult(idx, idx / 10, RoadGeometry(), SteeringOutput())

        worker.last = (np.zeros((48, 64, 3), np.uint8), result, 1.)

        worker._emit(dict(usable=True, reply_age_s=age,

                          last_reply=f'STA CARLA=1 NAV=1 WH={angle} V={speed} FRAME={idx}'))

        packet = packets[-1]

        assert packet['result'] is result

        display = packet['display_result']

        assert packet['bev'] == to_qimage(worker.rend.draw_bev(display, (300, 300)))

        return packet['bev']



    left = emit(0, -1.5, 0.)

    again = emit(1, -1.5, 7.2)

    assert packets[1]['display_result'].vehicle_turn.speed_mps != 2.

    assert left.cacheKey() == again.cacheKey()

    left.fill(0)

    assert left != again == emit(2, -1.5, 10.8)

    right = emit(3, 1.5, 10.8)

    unknown = emit(4, 1.5, 10.8, age=60.)

    assert again == right == unknown

    assert emit(5, 1.5, 10.8) == right





@pytest.mark.parametrize('alpha', [0., .55, .65, .7, .72, .75, 1.])

def test_panel_preserves_bgr_and_text_without_a_float_blending_buffer(alpha):

    class CameraPixels(np.ndarray):

        def astype(self, dtype, *args, **kwargs):

            assert not np.issubdtype(dtype, np.floating), 'Panel allocated a float plane'

            return super().astype(dtype, *args, **kwargs)



    painter = TextPainter(load_config()['render']['fonts'])

    pixels = np.random.default_rng(33).integers(0, 256, (64, 320, 3), dtype=np.uint8)[:, ::-1]

    pixels[-1, 5:261] = np.arange(256, dtype=np.uint8)[:, None]

    expected = pixels.copy()

    bg = (55, 66, 77)

    # The original float32 mix truncates to uint8 before drawing the text.

    values = expected[18:, 5:305].astype(np.float32)

    expected[18:, 5:305] = values * (1 - alpha) + np.asarray(bg, np.float32) * alpha

    label = Image.fromarray(expected[18:, 5:305, ::-1])

    ImageDraw.Draw(label).text((6, 3), 'CARLA +5.20', font=painter.font(15), fill=(200, 101, 3))

    expected[18:, 5:305] = np.asarray(label)[:, :, ::-1]

    painter.panel(pixels.view(CameraPixels), (5, 18, 305, 65), [(11, 21, 'CARLA +5.20', 15, (3, 101, 200))],

                  bg=bg, alpha=alpha)

    np.testing.assert_array_equal(pixels, expected)

