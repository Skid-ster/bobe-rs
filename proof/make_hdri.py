"""Write the HDRI proof environment map: proof/hdri_sky.hdr.

A synthetic equirectangular Radiance RGBE map (row 0 at the zenith, column 0
at azimuth 0) - a sunset gradient with a bright sun disk - so the HDRI proof
needs no third-party asset. Run from the repository root:

  python proof/make_hdri.py            # writes proof/hdri_sky.hdr
"""

import math
import struct
from pathlib import Path

WIDTH, HEIGHT = 256, 128
SUN_AZIMUTH = math.radians(35.0)   # where the sun sits, around +Z from +X
SUN_ELEVATION = math.radians(18.0)  # just above the horizon
SUN_RADIUS = math.radians(3.0)
SUN_RADIANCE = 40.0


def to_rgbe(rgb):
    """The Radiance shared-exponent encoding of a linear RGB triple."""
    r, g, b = (max(0.0, c) for c in rgb)
    peak = max(r, g, b)
    if peak < 1e-32:
        return (0, 0, 0, 0)
    mantissa, exponent = math.frexp(peak)  # peak = mantissa * 2**exponent
    scale = mantissa * 256.0 / peak
    return (
        min(255, int(r * scale)),
        min(255, int(g * scale)),
        min(255, int(b * scale)),
        min(255, exponent + 128),
    )


def sky(direction_x, direction_y, direction_z):
    """Linear radiance for a unit direction (Z up)."""
    azimuth = math.atan2(direction_y, direction_x)
    elevation = math.asin(max(-1.0, min(1.0, direction_z)))
    # Sunset gradient: warm at the horizon, deep blue up, dark ground below.
    if elevation >= 0.0:
        up = elevation / (math.pi / 2)
        low = (0.95, 0.45, 0.16)
        high = (0.10, 0.20, 0.52)
        mix = up ** 0.45
        color = [low[i] * (1 - mix) + high[i] * mix for i in range(3)]
    else:
        down = -elevation / (math.pi / 2)
        color = [0.12 * (1 - down) + 0.03 * down] * 3
    # The sun: a disk with a soft edge, bright enough to light the scene.
    delta_az = math.atan2(math.sin(azimuth - SUN_AZIMUTH), math.cos(azimuth - SUN_AZIMUTH))
    delta_el = elevation - SUN_ELEVATION
    angle = math.hypot(delta_az * math.cos(elevation), delta_el)
    if angle < SUN_RADIUS:
        falloff = 1.0 - (angle / SUN_RADIUS) ** 2
        glow = SUN_RADIANCE * falloff
        color = [c + glow for c in color]
    elif angle < SUN_RADIUS * 6:
        glow = SUN_RADIANCE * 0.08 * (SUN_RADIUS * 6 - angle) / (SUN_RADIUS * 5)
        color = [c + glow for c in color]
    return color


def rle_channel(values):
    """Radiance new-style run-length encoding of one channel of one row."""
    out = bytearray()
    i = 0
    n = len(values)
    while i < n:
        run = 1
        while i + run < n and values[i + run] == values[i] and run < 127:
            run += 1
        if run >= 4:
            out += bytes((128 + run, values[i]))
            i += run
        else:
            start = i
            i += run
            while i < n:
                run = 1
                while i + run < n and values[i + run] == values[i] and run < 127:
                    run += 1
                if run >= 4 or i - start >= 128 - run:
                    break
                i += run
            chunk = values[start:i]
            out.append(len(chunk))
            out += bytes(chunk)
    return out


def write_hdr(path):
    rows = []
    for y in range(HEIGHT):
        # Row 0 is the zenith: elevation +90 deg down to -90 deg.
        elevation = math.pi / 2 - math.pi * (y + 0.5) / HEIGHT
        row = []
        for x in range(WIDTH):
            azimuth = 2 * math.pi * (x + 0.5) / WIDTH - math.pi
            cos_el = math.cos(elevation)
            direction = (
                cos_el * math.cos(azimuth),
                cos_el * math.sin(azimuth),
                math.sin(elevation),
            )
            row.append(to_rgbe(sky(*direction)))
        rows.append(row)
    data = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
    data += f"-Y {HEIGHT} +X {WIDTH}\n".encode()
    for row in rows:
        data += bytes((2, 2, WIDTH >> 8, WIDTH & 0xFF))
        for channel in range(4):
            data += rle_channel([texel[channel] for texel in row])
    Path(path).write_bytes(bytes(data))
    print(f"wrote {path} ({len(data)} bytes, {WIDTH}x{HEIGHT})")


if __name__ == "__main__":
    write_hdr(Path(__file__).with_name("hdri_sky.hdr"))
