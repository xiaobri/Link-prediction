"""Regenerate the paper's vector diagrams at the LNCS text width (ReportLab)."""
from pathlib import Path
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
INK, GRAY, PALE = "#182e41", "#4c6071", "#ced8dd"
TEAL, BLUE, ORANGE = "#00685f", "#244e86", "#a74416"
W = 345.8
for family, face in (("R", "Regular"), ("B", "Bold")):
    font = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Liberation Sans:style=" + face], text=True)
    pdfmetrics.registerFont(TTFont(family, font))


def canvas(name: str, height: float) -> Canvas:
    c = Canvas(str(ROOT / (name + ".pdf")), pagesize=(W, height),
               initialFontName="R", invariant=1)
    c.setAuthor("")
    c.setTitle(name)
    return c


def label(c: Canvas, x: float, y: float, text: str, size: float = 8.6,
          color: str = INK, bold: bool = False, align: str = "center") -> None:
    c.setFillColor(HexColor(color))
    c.setFont("B" if bold else "R", size)
    draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
    draw[align](x, y, text)


def line(c: Canvas, x: float, y: float, x2: float, y2: float,
         color: str = GRAY, width: float = .75) -> None:
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, y, x2, y2)


def arrow(c: Canvas, x: float, y: float, end: float) -> None:
    line(c, x, y, end-1, y)
    line(c, end-4, y+2, end, y)
    line(c, end-4, y-2, end, y)


def box(c: Canvas, x: float, y: float, w: float, h: float, color: str) -> None:
    c.setFillColor(HexColor(color))
    c.roundRect(x, y, w, h, 3, stroke=0, fill=1)


def pipeline() -> None:
    c = canvas("pipeline", 146)
    for x, title in ((0, "1   Freeze history"), (92, "2   Read each candidate"),
                     (221, "3   Combine and score")):
        label(c, x, 137, title, 9.3, INK, True, "left")
    box(c, 0, 26, 75, 103, "#eff2f5")
    label(c, 37.5, 115, "Query (u, t)", 9.2, INK, True)
    for y, text in ((96, "Past events"), (84, "with time < t"),
                    (59, "One state for"), (47, "all candidates")):
        label(c, 37.5, y, text, 8.5, GRAY)
    line(c, 9, 74, 66, 74, PALE)
    for y in (106, 55):
        arrow(c, 75, y, 90)
        arrow(c, 203, y, 219)
    box(c, 92, 85, 111, 44, "#e7eef8")
    box(c, 92, 26, 111, 53, "#e2f3ef")
    label(c, 147.5, 116, "Base  ·  128 fields", 9, BLUE, True)
    label(c, 147.5, 103, "Pairs, clocks, structure")
    label(c, 147.5, 91, "Mix scales using u")
    label(c, 147.5, 66, "Path records  ·  16 B", 9, TEAL, True)
    label(c, 147.5, 54, "Scan 16 recent targets")
    label(c, 147.5, 42, "Keep 4 or 8 supported")
    label(c, 147.5, 31, "intermediaries for v")
    box(c, 221, 85, 124.5, 44, "#e7eef8")
    label(c, 283.25, 116, "Score each destination", 8.9, BLUE, True)
    label(c, 283.25, 103, "Base alone or concatenate")
    label(c, 283.25, 91, "the record vector, then MLP")
    box(c, 221, 26, 124.5, 50, "#e2f3ef")
    for i, (name, op) in enumerate((("Pooled", "sum → encode"), ("Paths", "encode → sum"),
                                    ("Wide", "as Paths, 8 slots"), ("Rank", "weight messages"))):
        label(c, 227, 65-i*11, name, 8.4, TEAL, True, "left")
        label(c, 265, 65-i*11, op, 8.3, INK, False, "left")
    line(c, 283, 76, 283, 84)
    line(c, 281, 81, 283, 84)
    line(c, 285, 81, 283, 84)
    line(c, 0, 19, W, 19, PALE)
    label(c, W/2, 6, "Rank the list. After all queries at t, insert the entire timestamp in file order.",
          8.6, GRAY, True)
    c.save()


def composition() -> None:
    c = canvas("composition", 96)
    start, end = 59, 300
    label(c, 0, 87, "First contacts", 9.0, INK, True, "left")
    for x, text, color in ((84, "Share of events", BLUE), (197, "Share of net MRR gain", TEAL)):
        line(c, x, 90, x+13, 90, color, 4)
        label(c, x+18, 87, text, 8.7, color, True, "left")
    for tick in (0, 25, 50, 75, 100):
        x = start + (end-start)*tick/100
        line(c, x, 13, x, 80, PALE, .6)
        label(c, x, 2, f"{tick}%", 8.1, GRAY)
    for y, name, share, gain in ((70, "Review", 99.83, 99.72), (47, "Coin", 12.14, 71.42),
                                 (24, "Flight", 2.42, 71.88)):
        label(c, 0, y-3, name, 8.9, INK, True, "left")
        for dy, val, color in ((5, share, BLUE), (-5, gain, TEAL)):
            x = start + (end-start)*val/100
            line(c, start, y+dy, x, y+dy, color, 5)
            label(c, x+4, y+dy-2.7, f"{val:.1f}%", 8.3, color, True, "left")
    c.save()


def transfer() -> None:
    c = canvas("transfer", 91)
    x0, factor = 163, 505
    for tick in (-.2, -.1, 0, .1):
        x = x0 + factor*tick
        line(c, x, 13, x, 75, GRAY if tick == 0 else PALE)
        label(c, x, 2, f"{tick:+.1f}".replace("-", "−") if tick else "0", 8.2, GRAY)
    label(c, 55, 82, "Change in MRR when the target is held out", 8.6, INK, True, "left")
    # Per-target paired intervals from round11.report transfer.
    values = (
        ("Review", (-.190221, -.212294, -.172324), (.083470, .064740, .105532)),
        ("Coin", (-.093041, -.111052, -.077382), (-.132824, -.161178, -.109322)),
        ("Flight", (.136149, .120205, .151196), (-.127604, -.152643, -.102150)),
    )
    for j, (title, color) in enumerate((("First", TEAL), ("Repeat", ORANGE))):
        x = 275+47*j
        label(c, x, 82, title, 8.6, color, True)
        c.setFillColor(HexColor(color))
        if j == 0:
            c.circle(x-15, 85, 2.4, stroke=0, fill=1)
        else:
            c.rect(x-22, 82.7, 4.6, 4.6, stroke=0, fill=1)
    for i, (name, first, repeat) in enumerate(values):
        y = 66-22*i
        label(c, 0, y-3, name, 8.8, INK, True, "left")
        for j, ((mean, lo, hi), color) in enumerate(((first, TEAL), (repeat, ORANGE))):
            row = y+4-8*j
            left, mid, right = (x0+factor*v for v in (lo, mean, hi))
            line(c, left, row, right, row, color, 1.2)
            for edge in (left, right):
                line(c, edge, row-2, edge, row+2, color)
            c.setFillColor(HexColor(color))
            if j == 0:
                c.circle(mid, row, 2.5, stroke=0, fill=1)
            else:
                c.rect(mid-2.4, row-2.4, 4.8, 4.8, stroke=0, fill=1)
            label(c, 275+47*j, y-3, f"{mean:+.4f}".replace("-", "−"), 8.7, color, True)
    c.save()


if __name__ == "__main__":
    pipeline()
    composition()
    transfer()
