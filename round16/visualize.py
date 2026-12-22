"""Build a standalone, offline comparison from the audited Round 16 tables."""

import csv
import html
from pathlib import Path

from round16.effects import GROUPS
from round16.ppr import label
from round16.protocol import OUT, PUBLISHED

GRAPHS = tuple(label(g) for g in PUBLISHED)
MACROS = {"previous11": "新增 11 图", "all14": "全部 14 图"}
EFFECTS = {
    "sampling": (
        "换抽样方式",
        "两边均使用严格历史。原负例换成历史目标均匀抽样，负例数量保持不变。",
    ),
    "refresh": (
        "刷新历史",
        "保留原候选，按论文频率刷新改为每个时间戳刷新。仅四张图需要改变刷新频率。",
    ),
    "width": (
        "增加负例",
        "统一抽样后将 20 个负例扩充至 100 个。只有 tgbl-coin 和 tgbl-flight 原先为 20 个负例。",
    ),
    "joint": (
        "全部改动",
        "从原候选、论文刷新频率到统一 100 个负例、严格历史。该差值包含三步改动。",
    ),
}
EXTENSIONS = {
    "flow_counts-ppr": (
        "融合相对 PPR",
        "校准、计数与末跳贡献的组合，相对于时间衰减 PPR。差值包含监督学习的收益。",
    ),
    "flow-calibration": ("加入末跳贡献", "基础校准增加保护分差与末跳贡献组成，共增加六项参数。"),
    "flow_counts-counts": ("控制计数后", "两边均使用历史计数，比较额外加入末跳贡献的增量。"),
}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def signed(x: float) -> str:
    return (f"{x:+.6f}" if x else "0.000000").replace("-", "−")


def forest(rows: list[dict], description: str) -> str:
    data = {r["graph"]: r for r in rows}
    if len(rows) != len(data) or set(data) != set(GRAPHS) | set(GROUPS):
        raise ValueError("Incomplete or duplicate graph comparison")
    order = [*MACROS, *sorted(GRAPHS, key=lambda g: -float(data[g]["delta"]))]
    lo = min(0.0, *(float(data[g]["low"]) for g in order))
    hi = max(0.0, *(float(data[g]["high"]) for g in order))
    pad = max(0.0001, (hi - lo) * 0.055)
    lo, hi = lo - pad, hi + pad

    def pos(value: float) -> float:
        return 100 * (value - lo) / (hi - lo)

    lines = [
        f"<p>{html.escape(description)}</p>",
        f'<div class="plot" style="--zero:{pos(0):.5f}%">',
        '<div class="line cap"><span>数据集</span><span>基准 MRR</span><span>变更后</span>'
        '<span class="axis"><span>' + signed(lo) + "</span> <span>" + signed(hi) + "</span></span>"
        "<span>MRR 差值</span><span>配对 95% 区间</span></div>",
    ]
    for g in order:
        d = data[g]
        a, b, delta, left, right = (
            float(d[k]) for k in ("before", "after", "delta", "low", "high")
        )
        if abs(b - a - delta) > 1e-10 or left > right:
            raise ValueError("Inconsistent effect or interval")
        name = MACROS.get(g, g)
        css = "line macro" if g in MACROS else "line"
        lines.append(
            f'<div class="{css}"><b>{name}</b><span>{a:.6f}</span><span>{b:.6f}</span>'
            '<div class="track" aria-hidden="true">'
            f'<i style="left:{pos(left):.5f}%;width:{pos(right) - pos(left):.5f}%"></i>'
            f'<em style="left:{pos(delta):.5f}%"></em></div>'
            f"<strong>{signed(delta)}</strong><span>[{signed(left)}, {signed(right)}]</span></div>"
        )
    return "".join(lines) + "</div>"


def paper(data: list[dict]) -> str:
    if tuple(r["graph"] for r in data) != GRAPHS:
        raise ValueError("Unexpected paper table")
    lines = [
        "<p>论文对照按原文刷新。tgbl-review 同时给出分区编号的论文对照与项目共享编号的复算。"
        "后两列使用共享编号，两列都按时间戳刷新。</p>",
        '<div class="scroll"><table><thead><tr><th>数据集</th><th>原负例来源</th><th>测试事件</th>'
        "<th>论文</th><th>论文对照</th><th>项目复算</th><th>严格历史</th><th>统一 100</th></tr></thead><tbody>",
    ]
    for r in data:
        origin = "发布" if r["candidates"] == "released" else "重建"
        marker = "†" if r["matches_at_4dp"] != "True" else ""
        lines.append(
            f"<tr><th>{r['graph']}</th><td>{origin}</td><td>{int(r['events']):,}</td>"
            f"<td>{float(r['paper_mrr']):.4f}</td>"
            f"<td><b>{float(r['paper_comparison_mrr']):.6f}{marker}</b></td>"
            + "".join(
                f"<td>{float(r[k]):.6f}</td>"
                for k in ("replay_mrr", "original_strict", "uniform_strict")
            )
            + "</tr>"
        )
    return (
        "".join(lines)
        + "</tbody></table></div><p>† 取四位小数后与论文有差异。重建组使用本地 CRAFT 候选。</p>"
    )


def render(root: Path) -> str:
    effects, contrasts = [read(root / f"{k}.csv") for k in ("ppr-effects", "contrasts")]
    metrics = {(r["panel"], r["graph"]): r for r in read(root / "full.csv")}
    views = [("原文与复算", paper(read(root / "ppr-comparison.csv")))]
    for step, (title, note) in EFFECTS.items():
        views.append((title, forest([r for r in effects if r["effect"] == step], note)))
    for protocol, text in (("uniform", "统一"), ("original", "原组")):
        for contrast, (title, note) in EXTENSIONS.items():
            after, before = contrast.split("-")
            rows = []
            for r in contrasts:
                if r["comparison"] == contrast and r["panel"] == protocol:
                    scores = metrics[protocol, r["graph"]]
                    rows.append(dict(r, before=scores[before], after=scores[after]))
            views.append((text + " · " + title, forest(rows, note)))
    selectors, panels, rules = [], [], []
    for i, (title, body) in enumerate(views):
        selectors.append(
            f'<input id="v{i}" type="radio" name="view" {"checked" if i == 0 else ""}>'
            f'<label for="v{i}">{title}</label>'
        )
        panels.append(f'<section id="p{i}"><h2>{title}</h2>{body}</section>')
        rules.append(f"#v{i}:checked ~ #p{i} {{display:block}}")
    return (
        Path(__file__)
        .with_name("visualize.html")
        .read_text()
        .replace("/* switch */", "\n".join(rules))
        .replace("<!-- controls -->", "\n".join(selectors))
        .replace("<!-- panels -->", "\n".join(panels))
    )


if __name__ == "__main__":
    (OUT / "comparison.html").write_text(render(OUT))
