"""Publish the paired six-dataset experiment into the flat results directory."""
import csv
import math
from collections import Counter

from run_six import MODES, RESULTS, ROOT, VARIANTS, read

METHODS = ("seg", "seg_unified")
TARGETS = (.90, .95, .99)
BEGIN = "<!-- unified-search-benchmark -->"
END = "<!-- /unified-search-benchmark -->"


def write(path, rows, fields):
    temporary = path.with_suffix(".pending")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def qps_at(rows, target):
    """Interpolate log throughput on the nondominated measured curve."""
    frontier = []
    best = 0
    pairs = [(float(r["recall_at_10"]), float(r["qps"])) for r in rows]
    for recall, qps in sorted(pairs, reverse=True):
        if qps > best:
            frontier.append((recall, qps))
            best = qps
    for recall, qps in frontier:
        if recall == target:
            return qps
    for (hi, qhi), (lo, qlo) in zip(frontier, frontier[1:]):
        if lo < target < hi:
            return math.exp(math.log(qlo) + (target-lo)/(hi-lo) * (math.log(qhi)-math.log(qlo)))
    return None


def publish():
    curve_path = RESULTS / "curve_points.csv"
    raw_path = RESULTS / "search_details.csv"
    report_path = RESULTS / "RESULTS.md"
    old = read(curve_path)
    raw = read(raw_path)
    datasets = list(dict.fromkeys(row["dataset"] for row in old))
    prior = {(r["dataset"], r["mode"]): int(r["queries"])
             for r in old if r["method"] == "seg"}
    points = []
    detail = []
    stats = []
    for name in datasets:
        for mode in MODES:
            pair = [read(ROOT / f"six_{name}_{mode}_{variant}.csv") for variant in VARIANTS]
            widths = [[int(r["efSearch"]) for r in rows] for rows in pair]
            if (not widths[0] or widths[0] != widths[1] or
                    len(set(widths[0])) != len(widths[0]) or
                    any(r["mode"] != mode or int(r["queries"]) != prior[name, mode]
                        or not 0 <= float(r["recall_at_10"]) <= 1 or float(r["qps"]) <= 0
                        for rows in pair for r in rows) or
                    {r["bounded"] for rows in pair for r in rows} not in ({"0"}, {"1"})):
                raise ValueError(f"Pair does not match the original query set: {name}/{mode}")
            for method, rows in zip(METHODS, pair):
                for row in rows:
                    tag = f"six_paired_{method}"
                    row = {**row, "dataset": name, "method": method, "source": tag,
                           "query_total_s": row["search_s"]}
                    points.append(row)
                    detail.append(row)
            peak_old, peak_new = [max(float(r["recall_at_10"]) for r in rows) for rows in pair]
            ratios = []
            for target in TARGETS:
                q_old, q_new = [qps_at(rows, target) for rows in pair]
                ratios.append(f"{q_new/q_old:.2f}×" if q_old and q_new else "—")
            stats.append((name, mode, prior[name, mode], peak_old, peak_new, ratios))

    updated = [r for r in old if r["method"] not in METHODS] + points
    keys = {(r["dataset"], r["mode"], r["method"], r["efSearch"]) for r in updated}
    if len(datasets) != 6 or len(stats) != 18 or len(keys) != len(updated):
        raise ValueError("Incomplete or duplicate comparison points")
    for name, mode, count, old_peak, new_peak, ratios in stats:
        print(name, mode, count, f"{old_peak:.4%}", f"{new_peak:.4%}", *ratios)
    write(curve_path, updated, list(old[0]))
    raw_fields = list(raw[0])
    if "source" not in raw_fields:
        raw_fields.append("source")
    write(raw_path, [r for r in raw if not r.get("source", "").startswith("six_paired_")] + detail,
          raw_fields)

    report = report_path.read_text()
    before, marker, rest = report.partition(BEGIN)
    if marker:
        report = before + rest.split(END, 1)[1].lstrip("\n")
    report = report.replace("Faiss-SegFANN 曲线复用上次实验，", "")
    report = report.replace("四种方法的曲线数据", "对比曲线数据")
    old_note = "下方 ACORN 表格中的 QPS 比值沿用历史 Faiss-SegFANN 测量。"
    if old_note not in report:
        report = report.replace("## 搜索\n\n", f"## 搜索\n\n{old_note}\n\n", 1)
    note = [
        BEGIN, "## Faiss-SegFANN 逐段搜索与统一队列复测", "",
        "两个版本使用相同的六份已建索引、相同的 NUMA 绑定和 16 线程口径、同一批全量查询和 GT。",
        "每组沿用原 efSearch 网格及 bounded 配置，非 arXiv 的 OR 补测 512 和 1024。",
        "同一 efSearch 在旧版按段生效，在新版由所有选中段共享。",
        "新版对较小的 EQUAL 标签组直接打分，搜索宽度跨过切换阈值时，曲线可能出现跳变。",
        "图里蓝色是逐段搜索，橙色是统一队列。曲线保留 Recall@10 ≥ 0.60 的实测点。",
        "QPS 比值是同召回下新版除以旧版，在非支配点之间按 log(QPS) 插值，未覆盖时用横线表示。",
        "", "| 数据集 | 逻辑 | 查询数 | 旧版最高召回 | 新版最高召回 | R=.90 | R=.95 | R=.99 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, mode, count, old_peak, new_peak, ratios in stats:
        note.append(f"| {name} | {mode.upper()} | {count} | {old_peak:.3%} | {new_peak:.3%} | "
                    + " | ".join(ratios) + " |")
    note.extend(["", "[统一队列实现](../faiss-segfann-unified/SEGMENTED_HNSW_REPORT.md)"
                 " · [逐点搜索明细](search_details.csv)", END, ""])
    report = report.replace("## 构建预算", "\n".join(note) + "\n## 构建预算", 1)
    report_path.write_text(report)
    print(f"Published {len(points)} paired measurements across {len(stats)} workload pairs")


if __name__ == "__main__":
    publish()
