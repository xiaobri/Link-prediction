"""Draw vector figures at their printed sizes. Requires ReportLab and Liberation Sans."""
from pathlib import Path
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
INK, TEAL, BLUE, FAINT = "#172b3b", "#006557", "#304b82", "#b9c9d0"
for key, face in (("R", "Regular"), ("B", "Bold")):
    font = subprocess.check_output(["fc-match", "-f", "%{file}", "Liberation Sans:style=" + face],
                                   text=True)
    pdfmetrics.registerFont(TTFont(key, font))


def sheet(name, width, height):
    global c
    c = Canvas(str(ROOT / (name + ".pdf")), pagesize=(width, height), initialFontName="R",
               invariant=1)
    c.setTitle(name)
    c.setAuthor("")
    c.setLineCap(0)


def label(x, y, text, size=9.5, bold=False, color=INK, align="left"):
    c.setFont("B" if bold else "R", size)
    c.setFillColor(HexColor(color))
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](
        x, y, text)


def rule(x1, y1, x2, y2, color=INK, width=0.65):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)


def bar(x, y, width, height, color, solid=True):
    c.setLineWidth(0.85)
    c.setStrokeColor(HexColor(color))
    c.setFillColor(HexColor(color))
    c.rect(x, y, width, height, stroke=not solid, fill=solid)


def share():
    sheet("share", 236, 122)
    bar(1, 113, 10, 6, BLUE, False)
    label(16, 112, "Share of events", bold=True, color=BLUE)
    bar(116, 113, 10, 6, TEAL)
    label(131, 112, "Share of MRR gain", bold=True, color=TEAL)
    scale = 1.35
    for tick in (0, 25, 50, 75, 100):
        x = 51 + tick * scale
        rule(x, 16, x, 104, FAINT, .55)
        label(x, 2, str(tick) + "%", align="center")
    for y, graph, freq, gain in [(94, "Review", 99.8333, 99.72),
                                  (64, "Coin", 12.1387, 71.42),
                                  (34, "Flight", 2.4209, 71.88)]:
        label(0, y - 5, graph, 10, True)
        for v, color, solid, dy in ((freq, BLUE, False, 1), (gain, TEAL, True, -10)):
            bar(51, y + dy, scale * v, 7, color, solid)
            label(233, y + dy, f"{v:.1f}%", bold=solid, color=color, align="right")
    c.save()


def arrow(x, y, to):
    rule(x, y, to, y)
    rule(to - 4, y + 2, to, y)
    rule(to - 4, y - 2, to, y)


def separation():
    sheet("separation", 503, 134)
    for x, title in [(1, "A   Past events"), (159, "B   Two supported targets"),
                     (328, "C   Aggregation order")]:
        label(x, 123, title, 10.5, True)
    rule(145, 2, 145, 132, FAINT)
    rule(313, 2, 313, 132, FAINT)
    label(1, 104, "Time", bold=True)
    for i in range(6):
        label(46 + 17*i, 104, str(i+1), align="center")
    for y, name, source, color in [(82,"H1","a",TEAL), (44,"H2","b",BLUE)]:
        label(2, y-4, name, 10, True, color)
        for j, (src, dst) in enumerate(zip(["u","u","u",source,"a","b"], "abdv" + "vv")):
            x=46+17*j
            col=color if j == 3 else INK
            label(x, y+3, src, 10, j==3, col, "center")
            rule(x, y+1, x, y-7, col, .75)
            rule(x-2, y-5, x, y-8, col, .75)
            rule(x+2, y-5, x, y-8, col, .75)
            label(x, y-18, dst, 10, False, INK, "center")
    label(1, 4, "Query at time 7", bold=True)
    label(91, 4, "u", 10, True)
    arrow(100, 7, 116)
    label(121, 4, "v", 10, True)
    for x,t in [(169,"Via"), (210,"Rank"), (252,"Count"), (292,"Sum")]:
        label(x,104,t,bold=True,align="center")
    for y, values, col in [(84,[(13,8),(17,13)],TEAL),(46,[(13,13),(17,8)],BLUE)]:
        for offset,(r,k) in enumerate(values):
            yy=y-14*offset
            for x,t in [(169,"ba"[offset]),(210,str(r)),(252,str(k)),(292,str(r+k))]:
                label(x,yy,t,10,x in [252,292], col if x in [252,292] else INK,"center")
    rule(159,61,301,61,FAINT)
    label(159,4,"Both column totals",bold=True)
    label(300,4,"30, 21",align="right")
    label(328,104,"Pool before encoding",10,True)
    label(329,88,"H1",bold=True,color=TEAL)
    label(329,74,"H2",bold=True,color=BLUE)
    for y in (88,74):
        label(358,y,"SiLU(51 / 24)")
        arrow(423,y+3,439)
        label(450,y,"1.8983",bold=True)
    rule(328,61,501,61,FAINT)
    label(328,46,"Encode before pooling",10,True)
    for y,name,a,b,f,col in [(28,"H1",21,30,1.58919,TEAL),(10,"H2",26,25,1.57935,BLUE)]:
        label(329,y,name,bold=True,color=col)
        label(358,y,f"g({a}) + g({b})")
        arrow(423,y+3,439)
        label(450,y,f"{f:.4f}",bold=True,color=col)
    c.save()


def subgroups():
    sheet("subgroups", 503, 131)
    rows = [
        ("Review", (2.546,2.378,2.721), (0.007,-.053,.067)),
        ("Coin", (15.209,14.660,15.764), (.100,-.030,.226)),
        ("Flight", (7.790,7.272,8.300), (2.221,2.002,2.438)),
        ("    Neither direction", (9.934,9.308,10.544), (2.449,2.185,2.712)),
        ("    Reverse seen", (1.679,.995,2.371), (1.571,1.229,1.919))]
    label(0,120,"First contacts",10,True)
    for lo, hi, left, name, ticks, color, idx in [
        (0,16,105,"Paths minus Base",[0,4,8,12,16],TEAL,1),
        (-.25,3,313,"Paths minus Pooled",[0,1,2,3],BLUE,2)]:
        def loc(v):
            return left + (v-lo)/(hi-lo) * 139
        label(left,120,name,10,True,color)
        for tick in ticks:
            rule(loc(tick),15,loc(tick),110,INK if tick == 0 else FAINT,.6)
            label(loc(tick),3,str(tick),align="center")
        for j, row in enumerate(rows):
            y=101-19*j
            if idx==1:
                label(.5,y-3,row[0],9.5,j<3)
            v,a,b = row[idx]
            rule(loc(a),y,loc(b),y,color,1.3)
            for t in (a,b):
                rule(loc(t),y-3,loc(t),y+3,color,1.2)
            c.setFillColor(HexColor(color))
            if j<3:
                c.circle(loc(v),y,2.8,fill=1,stroke=0)
            else:
                bar(loc(v)-2.6,y-2.6,5.2,5.2,color)
            label(left+180,y-3,f"{v:.3f}",9.5,True,color,"right")
    c.save()


def transfer() -> None:
    """Seed-matched Rank contrasts from round10.shift, including multiplicity."""
    sheet("transfer", 238, 143)
    rows = [
        ("Review", (-.185326, -.199614, -.176961), (.090559, .073985, .110515)),
        ("Coin", (-.076254, -.086130, -.066530), (-.154145, -.195902, -.120482)),
        ("Flight", (.162620, .147762, .173432), (-.128427, -.150341, -.101223))]

    def loc(value: float) -> float:
        return 117 + 333 * value

    label(2, 133, "Held out minus joint MRR", 10, bold=True)
    for x, title, color, circle in [(6, "First contact", TEAL, True), (112, "Repeat", BLUE, False)]:
        c.setFillColor(HexColor(color))
        if circle:
            c.circle(x, 120, 2.8, stroke=0, fill=1)
        else:
            bar(x-2.8, 117.2, 5.6, 5.6, color)
        label(x+8, 117, title, color=color, bold=True)
    for tick in [-.2, -.1, 0., .1, .2]:
        rule(loc(tick), 15, loc(tick), 110, INK if tick == 0 else FAINT)
        label(loc(tick), 3, f"{tick:g}", align="center")
    for j, (name, first, repeat) in enumerate(rows):
        y = 95 - 32*j
        label(1, y-3, name, 9.5, True)
        for center, (mean, lo, hi), color in [(y+6, first, TEAL), (y-6, repeat, BLUE)]:
            rule(loc(lo), center, loc(hi), center, color, 1.4)
            for bound in (lo, hi):
                rule(loc(bound), center-3, loc(bound), center+3, color, 1.2)
            c.setFillColor(HexColor(color))
            if center > y:
                c.circle(loc(mean), center, 2.8, stroke=0, fill=1)
            else:
                bar(loc(mean)-2.7, center-2.7, 5.4, 5.4, color)
            label(237, center-3, f"{mean:+.3f}", 9.4, True, color, "right")
    c.save()


if __name__ == "__main__":
    share()
    separation()
    subgroups()
    transfer()
