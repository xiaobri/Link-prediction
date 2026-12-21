"""Render a standalone, offline comparison of paired MRR effects."""
import html
import json

from round15.flow import OUT

VIEWS = (
    ("flow-calibration", "邻居贡献的增量", "在分数、分差和端点新旧程度相同的校准模型上，加入六项邻居贡献信息。"),
    ("flow_counts-counts", "控制历史计数后", "两边都加入历史入度、出度和路径记录数及交互项。此项为追加检查。"),
    ("flow-fixed", "对比固定混合", "比较含邻居贡献的校准模型与验证集上选出的最佳固定比例。差值包含校准本身的收益。"),
    ("protected_switch-equal", "直接切换", "通过稳定性判定时只用 PPR，其余查询等权混合。对照始终等权混合。"),
)


def label(name: str) -> str:
    return "tgbl-" + name if name in {"coin", "review", "flight"} else name


def value(x: float) -> str:
    return f"{x * 1000:+.3f}".replace("-", "−")


def panel(first: dict, extra: dict, index: int) -> str:
    key, title, description = VIEWS[index]
    lines = []
    for data, header in ((first, "全量测试"), (extra, "抽样测试")):
        lines.append((header, None, True))
        for name, graph in data["graphs"].items():
            lines.append((label(name), graph["contrasts"][key], False))
        lines.append(("图等权", data["macro"]["contrasts"][key], True))
    lines.append(("去掉 Taobao", extra["without_taobao"]["contrasts"][key], True))
    low = min(0., min(row["interval"][0] for _, row, _ in lines if row))
    high = max(0., max(row["interval"][1] for _, row, _ in lines if row))
    low = min(low, -(high-low)*.06)
    high = max(high, (high-low)*.06)

    def position(x: float) -> float:
        return 150 + 429*(x-low)/(high-low)

    svg = [f'<svg viewBox="0 0 900 {len(lines)*32+45}" role="img" aria-label="{title}">',
           '<text x="150" y="20">← 对照更好</text><text x="580" text-anchor="end" y="20">方法更好 →</text>',
           '<text x="674" text-anchor="end" y="20">差值</text><text x="881" text-anchor="end" y="20">配对 95% 区间</text>']
    for i, (name, row, bold) in enumerate(lines):
        y = 50+i*32
        if row is None:
            svg.append(f'<rect x="0" y="{y-20}" width="900" height="30" fill="#173749"/>'
                       f'<text x="13" y="{y}" fill="white" font-weight="bold">{name}</text>')
            continue
        mean = row["mean"]
        a, b = row["interval"]
        color = "#0b726b" if a > 0 else "#b54727" if b < 0 else "#556478"
        weight = 700 if bold else 400
        bg = "#e9eff1" if bold else "#f7f9f8" if i%2 else "#fff"
        svg.append(f'<g font-weight="{weight}"><title>{html.escape(name)} · {mean:+.7f} MRR</title>'
                   f'<rect width="900" height="32" y="{y-21}" fill="{bg}"/>'
                   f'<text x="13" y="{y}">{name}</text>'
                   f'<path d="M{position(0)} {y-21}v32" stroke="#8d989d" stroke-dasharray="4 2"/>'
                   f'<path d="M{position(a)} {y-5}H{position(b)}" stroke="{color}" stroke-linecap="round" stroke-width="3"/>'
                   f'<circle cx="{position(mean)}" cy="{y-5}" r="5" stroke="white" fill="{color}"/>'
                   f'<text x="674" y="{y}" text-anchor="end" fill="{color}" font-weight="700">{value(mean)}</text>'
                   f'<text x="881" y="{y}" text-anchor="end">[{value(a)}, {value(b)}]</text></g>')
    return (f'<section id="s{index}"><h2>{title}</h2><p>{description}</p>'
            '<div class="plot">' + "".join(svg) + '</svg></div></section>')


def render(first: dict, extra: dict) -> str:
    head = """<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>时序链路预测 · 末跳贡献</title>
<style>
body{font-family:system-ui,"Noto Sans CJK SC",sans-serif;color:#173749;background:#eef3f3;margin:0}
main{box-sizing:border-box;max-width:1030px;margin:auto;background:white;padding:24px 5%;min-height:100vh}
h1{font-size:clamp(21px,3.6vw,32px);margin:8px 0}h2{font-size:20px;margin:16px 0 0}
small{font-weight:700;color:#0b726b;letter-spacing:2px}p,footer{font-size:14px;line-height:1.7;margin:7px 0 16px}
svg{width:100%;min-width:740px;font-size:15px;font-variant-numeric:tabular-nums;fill:#173749}
.plot{overflow-x:auto}label{display:inline-block;margin:2px 5px 2px 0;padding:8px 13px;background:#ebf2f2;font-size:14px;cursor:pointer;border-radius:4px}
input{position:absolute;opacity:0}input:focus-visible+label{outline:2px solid #b54727}
input:checked+label{background:#08685f;color:white}
section{display:none}footer{border-top:1px solid #ccd8da;padding-top:14px;color:#45596a}
"""
    head += "".join(f"#v{i}:checked~#s{i}{{display:block}}\n" for i in range(len(VIEWS)))
    head += """@media print{main{padding:0}section{display:block;break-inside:avoid}label{display:none}}
</style><main><small>ROUND 15　/　时序链路预测</small>
<h1>知道 PPR 分数来自哪些邻居，能改善排名吗？</h1>
<p>切换下方对照查看 14 张图的结果。单位为千分之一 MRR，图中 +1.000 代表 MRR 提升 0.001。
绿色和橙色表示区间分别位于零的右侧和左侧，灰色表示区间覆盖零。</p>"""
    buttons = "".join(f'<input id="v{i}" type="radio" name="view" {"checked" if not i else ""}>'
                      f'<label for="v{i}">{v[1]}</label>' for i, v in enumerate(VIEWS))
    charts = "".join(panel(first, extra, i) for i in range(len(VIEWS)))
    end = """<footer>前三图包含全部 886,090 条官方测试列表。其余每图抽取 4,096 条，
其中 Wikipedia、Reddit、LastFM、UCI 和 Flights 在本地构造候选。两组单独汇总。
区间来自五个训练种子与时间块的 10,000 次配对重采样，固定图集合与抽样结果。
Taobao 的 4,094 条记录集中在一个时间块，因此增加去除该图的敏感性分析。
所有比较均使用验证集拟合的参数，直接切换规则除外。</footer></main></html>"""
    return head + buttons + charts + end


if __name__ == "__main__":
    panels = [json.loads((OUT / f"{name}.json").read_text()) for name in ("main", "extension")]
    (OUT / "effects.html").write_text(render(*panels), encoding="utf-8")
