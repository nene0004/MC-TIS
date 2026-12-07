"""Five stimulus periods with 10 ms before onset and 40 ms after offset."""
import numpy as np

DT = 2.5e-6


def layout(beat):
    if beat not in (10, 25, 50):
        raise ValueError("Supported difference frequencies are 10, 25 and 50 Hz")
    on = round(.010 / DT)
    off = on + 5*round(1 / (beat*DT))
    return on, off, off + round(.040 / DT)


def carrier_waves(beat):
    on, off, steps = layout(beat)
    waves = np.zeros((4, steps))
    elapsed = np.arange(off-on) * DT
    angles = 2*np.pi*np.array([2000., 2000.+beat])[:, None] * elapsed
    waves[:, on:off] = np.concatenate((np.sin(angles), np.cos(angles)))
    return waves


def distal_sites(positions, anchors=None):
    if len(positions) < 84:
        raise ValueError("The full path must accommodate the two distal recording sites")
    physical = positions[[40, -41]] if anchors is None else np.asarray(anchors, float)
    if physical.shape != (2,) or not np.isfinite(physical).all():
        raise ValueError("Expected two physical recording sites in metres")
    sites = [int(np.argmin(np.abs(positions-x))) for x in physical]
    if sites[0] >= sites[1] or sites[0] < 20 or sites[1] >= len(positions)-20 or np.any(abs(positions[sites]-physical) > .002):
        raise ValueError("Recording sites cannot be mapped to this fiber")
    return sites, physical
