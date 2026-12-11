"""Opening a recording must not fail in the seek-offset probe when its first frames cannot all be decoded."""
import numpy as np

from ruralav.video import VideoSource


class Capture:
    """Decodes `readable` frames in sequence; a seek to any position succeeds, as OpenCV does on a keyframe."""

    def __init__(self, readable):
        self.readable, self.position, self.reads = readable, 0, 0

    def read(self):
        self.reads += 1
        if self.position >= self.readable:
            return False, None
        frame = np.full((54, 96, 3), self.position % 251, np.uint8)
        self.position += 1
        return True, frame

    def set(self, _property, value):
        self.position = 0 if value == 0 else min(int(value), self.readable - 1)
        return True


def probed(readable, frame_count=200):
    source = VideoSource.__new__(VideoSource)
    source.path, source.cap, source.frame_count, source.next_idx = "damaged.mp4", Capture(readable), frame_count, 0
    return source, source._probe_seek_offset()


def test_a_recording_whose_first_frames_stop_decoding_is_opened_without_a_seek_correction():
    source, offset = probed(readable=10)             # the header promises 200 frames; the 11th cannot be decoded
    assert offset == 0 and source.next_idx == 0 and source.cap.position == 0
    assert source.read()[0] == 0                     # reading starts at the first frame again


def test_the_seek_offset_is_still_measured_on_a_sound_recording():
    source, offset = probed(readable=200)
    assert offset == 0 and source.cap.position == 0  # this stand-in lands exactly where it is told to
    short, offset = probed(readable=20, frame_count=20)
    assert offset == 0 and short.cap.reads == 0      # too short to probe: nothing is read
