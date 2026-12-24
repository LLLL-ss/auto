"""Checks shared by the parked and driving camera probes."""
from dataclasses import fields
import math


def camera_display(result, display):
    """Only the speed label may differ. Never compare arrays by value."""
    return (type(display) is type(result)
            and math.isnan(result.carla_speed_kmh)
            and all(getattr(display, f.name) is getattr(result, f.name)
                    for f in fields(result) if f.name != 'carla_speed_kmh'))


def parked_measurement(result, speed):
    """Check the worker's actual sample before the next exposure can replace it."""
    frame = speed.observation_key_at(result.t_s)
    value, source = speed.observed_at(result.t_s)
    return (type(frame) is int and frame >= 0
            and source == result.prediction.speed_source == 'carla_telemetry'
            and 0 <= value < .1 / 3.6 and value == result.prediction.raw_speed_mps)
