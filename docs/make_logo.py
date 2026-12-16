"""Draw the logo: the game of quoits, with defocused stars for rings.

    python docs/make_logo.py

Writes logo.svg and logo_small.svg (one ring, for browser tabs) in docs/_static/.
docs/images/logo.png is logo.svg drawn 512 pixels wide, for the README; redraw it by
hand if this changes.

The rings are simulated images of one defocused star. Each is binned into detector
pixels, and the pixels above a threshold are drawn on a tilted plane round the peg.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

NAVY = "#14213d"                        # this and the oranges match transitprimer's logo
COLOURS = [(0.0, NAVY), (0.18, "#6d3a36"), (0.38, "#c8602c"), (0.6, "#f08a35"),
           (0.8, "#fbb04f"), (1.0, "#ffe09a")]
ELEVATION = 30                          # degrees above the ground we look from


def defocused_star(size, radius, waves=5.0, coma=0.12):
    """Image of a defocused star in size x size pixels, its edge `radius` pixels out."""
    n, half_width = 1024, 4             # grid, and its half-width in mirror radii
    y, x = (np.mgrid[:n, :n] - n / 2 + 0.5) / (n / 2) * half_width
    r, angle = np.hypot(x, y), np.arctan2(y, x)
    mirror = ((r < 1) & (r > 0.42)).astype(float)         # the secondary blocks the middle
    image = 0
    for wavelength in np.linspace(0.88, 1.12, 9):         # average over a filter
        path = waves / wavelength * r**2 + coma * (3 * r**3 - 2 * r) * np.cos(angle - 0.8)
        field = np.fft.fftshift(np.fft.fft2(mirror * np.exp(2j * np.pi * path)))
        image = image + np.abs(field) ** 2
    edge = 4 * waves * half_width       # where light from the mirror's edge lands
    image = gaussian_filter(image, 0.07 * edge)           # seeing
    fine = 6
    g = ((np.arange(size * fine) + 0.5) / fine - size / 2) * edge / radius + n / 2
    image = map_coordinates(image, np.meshgrid(g, g, indexing="ij"), order=1)
    image = image.reshape(size, fine, size, fine).mean((1, 3))
    return image / np.percentile(image, 99.5)


def colour(value):
    levels = [v for v, _ in COLOURS]
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in COLOURS])
    return "#" + "".join(f"{round(np.interp(value, levels, channel)):02x}" for channel in rgb.T)


def ring(image, centre, pixel, threshold, tilt=(0, 0)):
    """The bright pixels on a plane tilted about x then y: those behind the peg, those in front."""
    a, b = np.radians(tilt)
    e = np.radians(ELEVATION)
    turn = (np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
            @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]))
    behind, in_front = [], []
    for j, i in np.argwhere(image > threshold):
        x, y = i - image.shape[1] / 2, j - image.shape[0] / 2
        corners = turn @ (np.array([[x, x + 1, x + 1, x], [y, y, y + 1, y + 1], [0] * 4]) * pixel)
        across = centre[0] + corners[0]
        down = centre[1] - corners[1] * np.sin(e) - corners[2] * np.cos(e)
        c = colour(image[j, i])
        points = " ".join(f"{p:.2f},{q:.2f}" for p, q in zip(across, down))
        # The thin outline closes the hairline gaps between neighbouring pixels.
        shape = f'<polygon points="{points}" fill="{c}" stroke="{c}"/>'
        (behind if corners[1].mean() > 0 else in_front).append(shape)
    return "\n".join(behind), "\n".join(in_front)


def peg(x, top, bottom, width):
    rx, ry = width / 2, width / 2 * np.sin(np.radians(ELEVATION))
    return (f'<path d="M{x - rx} {top}V{bottom}A{rx} {ry:.2f} 0 0 0 {x + rx} {bottom}V{top}Z" fill="url(#peg)"/>\n'
            f'<ellipse cx="{x}" cy="{top}" rx="{rx}" ry="{ry:.2f}" fill="#fff"/>')


def svg(*layers):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" role="img" aria-label="quoits">
<defs><linearGradient id="peg"><stop offset="0" stop-color="#f4f7fd"/><stop offset=".45" stop-color="#dbe3f1"/><stop offset="1" stop-color="#93a3c2"/></linearGradient></defs>
<circle cx="64" cy="64" r="60" fill="{NAVY}"/>
<g stroke-width=".2">
{chr(10).join(layers)}
</g>
</svg>
'''


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "_static"

    star = defocused_star(23, 9.3)
    landed = ring(star, (64, 87), 4.8, 0.36)
    falling = ring(star, (64, 43), 3.9, 0.36, tilt=(4, 20))
    (out / "logo.svg").write_text(
        svg(landed[0], falling[0], peg(64, 19, 87, 9), landed[1], falling[1]))

    star = defocused_star(15, 6)
    landed = ring(star, (64, 82), 8.2, 0.35)
    (out / "logo_small.svg").write_text(svg(landed[0], peg(64, 20, 82, 15), landed[1]))
    print(out)
