"""Minimal standard-library PNG plotting, used when matplotlib is missing.

It draws lines, markers, a 5x7 bitmap font (upper case only), simple axes
with log or linear x scales, and a legend, then writes an RGB PNG using
zlib and struct. It exists only so the toy demo can always save a figure.
"""

import math
import struct
import zlib

BLACK = (0, 0, 0)
GRAY = (150, 150, 150)
WHITE = (255, 255, 255)

# Classic 5x7 font, column-major, bit 0 is the top row.
_FONT = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00),
    "(": (0x00, 0x1C, 0x22, 0x41, 0x00),
    ")": (0x00, 0x41, 0x22, 0x1C, 0x00),
    "+": (0x08, 0x08, 0x3E, 0x08, 0x08),
    ",": (0x00, 0x50, 0x30, 0x00, 0x00),
    "-": (0x08, 0x08, 0x08, 0x08, 0x08),
    ".": (0x00, 0x60, 0x60, 0x00, 0x00),
    "/": (0x20, 0x10, 0x08, 0x04, 0x02),
    "0": (0x3E, 0x51, 0x49, 0x45, 0x3E),
    "1": (0x00, 0x42, 0x7F, 0x40, 0x00),
    "2": (0x42, 0x61, 0x51, 0x49, 0x46),
    "3": (0x21, 0x41, 0x45, 0x4B, 0x31),
    "4": (0x18, 0x14, 0x12, 0x7F, 0x10),
    "5": (0x27, 0x45, 0x45, 0x45, 0x39),
    "6": (0x3C, 0x4A, 0x49, 0x49, 0x30),
    "7": (0x01, 0x71, 0x09, 0x05, 0x03),
    "8": (0x36, 0x49, 0x49, 0x49, 0x36),
    "9": (0x06, 0x49, 0x49, 0x29, 0x1E),
    ":": (0x00, 0x36, 0x36, 0x00, 0x00),
    "=": (0x14, 0x14, 0x14, 0x14, 0x14),
    "A": (0x7E, 0x11, 0x11, 0x11, 0x7E),
    "B": (0x7F, 0x49, 0x49, 0x49, 0x36),
    "C": (0x3E, 0x41, 0x41, 0x41, 0x22),
    "D": (0x7F, 0x41, 0x41, 0x22, 0x1C),
    "E": (0x7F, 0x49, 0x49, 0x49, 0x41),
    "F": (0x7F, 0x09, 0x09, 0x01, 0x01),
    "G": (0x3E, 0x41, 0x41, 0x51, 0x32),
    "H": (0x7F, 0x08, 0x08, 0x08, 0x7F),
    "I": (0x00, 0x41, 0x7F, 0x41, 0x00),
    "J": (0x20, 0x40, 0x41, 0x3F, 0x01),
    "K": (0x7F, 0x08, 0x14, 0x22, 0x41),
    "L": (0x7F, 0x40, 0x40, 0x40, 0x40),
    "M": (0x7F, 0x02, 0x04, 0x02, 0x7F),
    "N": (0x7F, 0x04, 0x08, 0x10, 0x7F),
    "O": (0x3E, 0x41, 0x41, 0x41, 0x3E),
    "P": (0x7F, 0x09, 0x09, 0x09, 0x06),
    "Q": (0x3E, 0x41, 0x51, 0x21, 0x5E),
    "R": (0x7F, 0x09, 0x19, 0x29, 0x46),
    "S": (0x46, 0x49, 0x49, 0x49, 0x31),
    "T": (0x01, 0x01, 0x7F, 0x01, 0x01),
    "U": (0x3F, 0x40, 0x40, 0x40, 0x3F),
    "V": (0x1F, 0x20, 0x40, 0x20, 0x1F),
    "W": (0x7F, 0x20, 0x18, 0x20, 0x7F),
    "X": (0x63, 0x14, 0x08, 0x14, 0x63),
    "Y": (0x03, 0x04, 0x78, 0x04, 0x03),
    "Z": (0x61, 0x51, 0x49, 0x45, 0x43),
}

_DASHES = {"-": None, "--": (8, 5), ":": (2, 4)}


def parse_style(style):
    """Split a style like 'o-' or 's--' into (marker, linestyle)."""
    marker = style[0] if style and style[0] in "os^" else None
    ls = style[1:] if marker else style
    return marker, (ls or None)


def _marker_shape(kind, dx, dy, size):
    """Return (inside, on_edge) for a marker pixel offset."""
    if kind == "o":
        r = math.hypot(dx, dy)
        inside = r <= size + 0.4
        return inside, inside and r > size - 1.3
    if kind == "s":
        m = max(abs(dx), abs(dy))
        inside = m <= size
        return inside, inside and m >= size - 1
    if kind == "^":
        half = (dy + size) / 2.0
        inside = -size <= dy <= size and abs(dx) <= half
        return inside, inside and (dy >= size - 1 or abs(dx) >= half - 1.2)
    return False, False


class Canvas:
    """An RGB pixel buffer with a few drawing primitives."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.buf = bytearray(b"\xff" * (width * height * 3))

    def px(self, x, y, color, clip=None):
        x, y = int(round(x)), int(round(y))
        if clip is not None and not (clip[0] <= x <= clip[2] and clip[1] <= y <= clip[3]):
            return
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i:i + 3] = bytes(color)

    def dot(self, x, y, color, width, clip=None):
        r0 = -(width // 2)
        for dx in range(r0, r0 + width):
            for dy in range(r0, r0 + width):
                self.px(x + dx, y + dy, color, clip)

    def fill(self, x0, y0, x1, y1, color):
        for y in range(int(y0), int(y1) + 1):
            for x in range(int(x0), int(x1) + 1):
                self.px(x, y, color)

    def polyline(self, pts, color=BLACK, style="-", width=2, clip=None):
        if style is None or len(pts) < 2:
            return
        pattern = _DASHES.get(style)
        travelled = 0.0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            n = max(int(seg * 2), 1)
            for k in range(n + 1):
                t = k / n
                d = travelled + t * seg
                if pattern is None or d % (pattern[0] + pattern[1]) < pattern[0]:
                    self.dot(x0 + t * (x1 - x0), y0 + t * (y1 - y0), color, width, clip)
            travelled += seg

    def marker(self, x, y, kind, color=BLACK, open_face=True):
        size = 3 if kind == "s" else 4
        cx, cy = int(round(x)), int(round(y))
        for dy in range(-size - 1, size + 2):
            for dx in range(-size - 1, size + 2):
                inside, edge = _marker_shape(kind, dx, dy, size)
                if edge:
                    self.px(cx + dx, cy + dy, color)
                elif inside:
                    self.px(cx + dx, cy + dy, WHITE if open_face else color)

    def text(self, x, y, s, scale=1, color=BLACK, anchor="left", vertical=False):
        """Draw upper-case text centred vertically on y (or x if vertical)."""
        s = s.upper()
        total = len(s) * 6 * scale - scale
        off = {"center": -total / 2.0, "right": -total}.get(anchor, 0.0)
        for i, ch in enumerate(s):
            cols = _FONT.get(ch, _FONT[" "])
            for c, bits in enumerate(cols):
                for r in range(7):
                    if not (bits >> r) & 1:
                        continue
                    u = off + (i * 6 + c) * scale
                    v = r * scale - 3.5 * scale
                    for a in range(scale):
                        for b in range(scale):
                            if vertical:
                                self.px(x + v + b, y - u - a, color)
                            else:
                                self.px(x + u + a, y + v + b, color)

    def save(self, path):
        row = self.w * 3
        raw = b"".join(b"\x00" + bytes(self.buf[y * row:(y + 1) * row])
                       for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Axes:
    """One plotting panel inside a Canvas, with a log or linear x axis."""

    def __init__(self, canvas, box, xlim, ylim, xlog=True):
        self.cv, self.box, self.xlim, self.ylim, self.xlog = canvas, box, xlim, ylim, xlog
        self.points = []  # plotted pixel positions, used to place the legend

    def to_px(self, x, y):
        x0, y0, x1, y1 = self.box
        if self.xlog:
            lo, hi = math.log10(self.xlim[0]), math.log10(self.xlim[1])
            fx = (math.log10(x) - lo) / (hi - lo)
        else:
            fx = (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        fy = (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return x0 + fx * (x1 - x0), y1 - fy * (y1 - y0)

    def plot(self, xs, ys, style, open_marker=True, color=BLACK):
        marker, ls = parse_style(style)
        pts = [self.to_px(x, y) for x, y in zip(xs, ys)]
        self.cv.polyline(pts, color, ls, 2, clip=self.box)
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            for k in range(11):
                t = k / 10.0
                self.points.append((ax + t * (bx - ax), ay + t * (by - ay)))
        self.points.extend(pts)
        if marker:
            for px, py in pts:
                self.cv.marker(px, py, marker, color, open_marker)

    def axvline(self, x, color=GRAY, style="--"):
        px, _ = self.to_px(x, self.ylim[0])
        self.cv.polyline([(px, self.box[1]), (px, self.box[3])], color, style, 1,
                         clip=self.box)

    def frame(self):
        x0, y0, x1, y1 = self.box
        self.cv.polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
                         BLACK, "-", 1)

    def xticks(self, vals, labels):
        y = self.box[3]
        for v, lab in zip(vals, labels):
            px, _ = self.to_px(v, self.ylim[0])
            self.cv.polyline([(px, y), (px, y + 5)], BLACK, "-", 1)
            self.cv.text(px, y + 14, lab, anchor="center")

    def yticks(self, vals, labels):
        x = self.box[0]
        for v, lab in zip(vals, labels):
            _, py = self.to_px(self.xlim[0], v)
            self.cv.polyline([(x - 5, py), (x, py)], BLACK, "-", 1)
            self.cv.text(x - 8, py, lab, anchor="right")

    def xlabel(self, s):
        x0, _, x1, y1 = self.box
        self.cv.text((x0 + x1) / 2.0, y1 + 34, s, anchor="center")

    def ylabel(self, s):
        x0, y0, _, y1 = self.box
        self.cv.text(x0 - 50, (y0 + y1) / 2.0, s, anchor="center", vertical=True)

    def title(self, s):
        x0, y0, x1, _ = self.box
        self.cv.text((x0 + x1) / 2.0, y0 - 16, s, scale=2, anchor="center")

    def legend(self, entries):
        """entries: list of (style, open_marker, label). Placed where data is sparse."""
        lw = 46 + 6 * max(len(e[2]) for e in entries)
        lh = 16 * len(entries) + 8
        x0, y0, x1, y1 = self.box
        m = 8
        mid = (y0 + y1 - lh) / 2.0
        cands = [(x0 + m, y1 - m - lh), (x1 - m - lw, y1 - m - lh),
                 (x0 + m, y0 + m), (x1 - m - lw, y0 + m),
                 (x1 - m - lw, mid), (x0 + m, mid)]

        def hits(c):
            return sum(1 for px, py in self.points
                       if c[0] - 6 <= px <= c[0] + lw + 6 and c[1] - 6 <= py <= c[1] + lh + 6)

        lx, ly = min(cands, key=hits)
        self.cv.fill(lx, ly, lx + lw, ly + lh, WHITE)
        self.cv.polyline([(lx, ly), (lx + lw, ly), (lx + lw, ly + lh), (lx, ly + lh),
                          (lx, ly)], GRAY, "-", 1)
        for i, (style, open_m, label) in enumerate(entries):
            cy = ly + 12 + 16 * i
            marker, ls = parse_style(style)
            self.cv.polyline([(lx + 6, cy), (lx + 34, cy)], BLACK, ls, 2)
            if marker:
                self.cv.marker(lx + 20, cy, marker, BLACK, open_m)
            self.cv.text(lx + 40, cy, label)
