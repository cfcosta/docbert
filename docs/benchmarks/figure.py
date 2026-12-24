"""Render an accessible release figure from a verified CSV on stdout."""

import argparse
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

INK, MUTED, TEAL = "#14293A", "#475F72", "#006D62"
RULE, PALE = "#CEDAE1", "#F0F5F7"
TOOLS = (("semantic_search", "Semantic"), ("search", "Hybrid"))


def label(x, y, text, size=20, color=INK, bold=False, end=False):
    print(
        f'    <text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" '
        f'text-anchor="{"end" if end else "start"}">{escape(text)}</text>'
    )


def bar(x, y, w, h, color):
    print(f'    <rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')


def header(height, category, title, description):
    print(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}" '
        f'viewBox="0 0 1280 {height}" role="img" aria-labelledby="title desc">'
    )
    print(f'  <title id="title">DocBERT · {escape(title)}</title>')
    print(f'  <desc id="desc">{escape(description)}</desc>')
    bar(0, 0, 1280, height, "white")
    print('  <g font-family="DejaVu Sans, Arial, sans-serif">')
    label(52, 55, "docbert", 30, TEAL, True)
    bar(205, 33, 2, 24, RULE)
    label(230, 54, category, 21, MUTED)
    label(
        1228,
        54,
        "GTE-ModernColBERT-v1   ·   BF16   ·   RTX 3080 Ti   ·   CUDA 13.2",
        20,
        MUTED,
        end=True,
    )
    label(50, 113, title, 42, bold=True)


def metric(row, p):
    return float(row[f"pooled_{p}_ms"])


def reports(data, name):
    result = {}
    for row in data:
        if row["report"] == f"scifact-bf16-{name}.json.gz":
            key = row["tool"], row["arm"]
            pairs = 4 if name == "original-repeat" else 8
            if key in result or int(row["pooled_samples"]) != 300 * pairs:
                raise ValueError(f"unexpected samples in {name} for {key}")
            result[key] = row
    return result


def scifact(data):
    rows = reports(data, "history")
    header(
        740,
        "MCP over stdio",
        "Search latency and recall on SciFact",
        "Warm request times in milliseconds and Recall@10 on fresh indexes. "
        "The default CUDA policy scored all chunks on this corpus. Rankings changed.",
    )
    label(
        52,
        161,
        "5,183 papers   ·   9,000 chunks   ·   300 judged queries   ·   2,400 requests per tool and build",
        21,
        MUTED,
    )
    bar(52, 188, 1176, 2, RULE)
    for x, name in [
        (52, "Tool"),
        (229, "Build"),
        (389, "Median time"),
        (978, "Recall@10"),
    ]:
        label(x, 233, name, 20, MUTED, True)
    for x, p in zip((704, 813, 934), ("p50", "p99", "p100"), strict=True):
        label(x, 233, p + " ms", 18, MUTED, True, True)
    for i, (key, tool) in enumerate(TOOLS):
        y = 251 + 133 * i
        bar(52, y, 1176, 1, RULE)
        label(52, y + 70, tool, 24, bold=True)
        for arm, name, line, color in (
            ("a", "Before", y + 47, MUTED),
            ("b", "Candidate", y + 97, TEAL),
        ):
            row = rows[key, arm]
            label(229, line, name, 22, color, True)
            bar(389, line - 17, 205, 17, PALE)
            bar(389, line - 17, round(metric(row, "p50") * 205 / 80, 2), 17, color)
            for x, p in zip((704, 813, 934), ("p50", "p99", "p100"), strict=True):
                label(x, line, f"{metric(row, p):.2f}", 22, color, p == "p50", True)
            recall = float(row["recall10"])
            bar(978, line - 17, 138, 17, PALE)
            bar(978, line - 17, round(recall * 138, 2), 17, color)
            label(1228, line, f"{recall:.2%}", 22, color, True, True)
    bar(36, 527, 1208, 183, PALE)
    label(52, 568, "Before", 20, MUTED, True)
    label(211, 568, "Each query scored a shortlist of chunks.", 20)
    label(52, 605, "Candidate", 20, TEAL, True)
    label(
        211,
        605,
        "The decoded index fit the GPU cache. Each query scored all chunks. Rankings changed.",
        20,
    )
    label(
        52,
        652,
        "Warm calls from eight alternating process pairs. Each p100 is the slowest recorded request.",
        19,
        MUTED,
    )
    label(
        52,
        683,
        "Bar scales start at zero and end at 80 ms for latency and 100% for recall.",
        19,
        MUTED,
    )


def matched(data):
    header(
        740,
        "MCP over stdio",
        "SciFact search with identical responses",
        "Both builds used the original index and shortlist. Paired speedups compare "
        "process medians. Latency columns pool warm requests per build in each run.",
    )
    label(
        52,
        161,
        "Original index and shortlist in both builds   ·   Scores, order, snippets and metadata matched",
        21,
        MUTED,
    )
    bar(52, 188, 1176, 2, RULE)
    for x, name in [(52, "Run"), (226, "Tool"), (392, "Paired speedup")]:
        label(x, 233, name, 20, MUTED, True)
    for x, p in zip((818, 1022, 1228), ("p50", "p99", "p100"), strict=True):
        label(x, 233, p + " ms", 20, MUTED, True, True)
    for i, (name, run) in enumerate(
        [("original-index", "First"), ("original-repeat", "Repeat")]
    ):
        rows = reports(data, name)
        y = 251 + 133 * i
        bar(52, y, 1176, 1, RULE)
        label(52, y + 54, run, 23, bold=True)
        n = int(rows["search", "a"]["pooled_samples"])
        label(52, y + 85, f"{n:,} calls", 19, MUTED)
        for j, (key, tool) in enumerate(TOOLS):
            a, b = rows[key, "a"], rows[key, "b"]
            if any(a[k] != b[k] for k in ("index_sha256", "response_sha256")):
                raise ValueError(f"unmatched index or replies in {name}")
            line = y + 47 + j * 50
            label(226, line, tool, 22, bold=True)
            speed = float(b["paired_p50_a_over_b"])
            bar(392, line - 17, 141, 17, PALE)
            bar(392, line - 17, round(speed * 141 / 20, 2), 17, TEAL)
            label(633, line, f"{speed:.2f}×", 21, TEAL, True, True)
            for x, p in zip((818, 1022, 1228), ("p50", "p99", "p100"), strict=True):
                label(
                    x,
                    line,
                    f"{metric(a, p):.2f} → {metric(b, p):.2f}",
                    20,
                    INK,
                    p == "p50",
                    True,
                )
    bar(36, 527, 1208, 183, PALE)
    label(
        52,
        568,
        "Before → candidate. Times pool warm calls per tool and build. Each p100 is the slowest call.",
        20,
        bold=True,
    )
    label(
        52,
        607,
        "Bars show the median of paired p50 ratios on a scale from 0× to 20×.",
        20,
        MUTED,
    )
    label(
        52,
        652,
        "First run with 8 alternating pairs   ·   Repeat with 4 pairs and CPU and GPU load checks",
        19,
        MUTED,
    )
    label(
        52,
        683,
        "300 judged queries per tool   ·   10 results per request   ·   Shared Linux desktop",
        19,
        MUTED,
    )


def section(
    rows, top, title, description, cases, metric, names, unit, *, category="Dataset"
):
    label(52, top, title, 30, bold=True)
    label(1228, top - 2, description, 19, MUTED, end=True)
    y = top + 43
    for x, col in ((52, category), (292, "Method"), (435, "Median time")):
        label(x, y, col, 18, MUTED, True)
    for x, col in zip((975, 1100, 1228), ("p50", "p99", "p100"), strict=True):
        label(x, y, col, 18, MUTED, True, True)

    def values(source, arm, count):
        row = rows[(source + ".json.gz", metric, arm)]
        if int(row["samples"]) != count:
            raise ValueError(f"unexpected sample count in {source}")
        ms = [float(row[k + "_ms"]) for k in ("p50", "p99", "p100")]
        return [n / unit for n in ms]

    largest = max(values(s, a, n)[0] for s, _, _, n in cases for a in "ab")
    scale = math.ceil(largest / 10) * 10 if unit == 1000 else math.ceil(largest * 2) / 2
    for source, dataset, detail, count in cases:
        bar(52, y + 14, 1176, 1, RULE)
        label(52, y + 49, dataset, 22, bold=True)
        label(52, y + 77, detail, 17, MUTED)
        for arm, name, line, color in zip(
            "ab", names, (y + 46, y + 78), (MUTED, TEAL), strict=True
        ):
            label(292, line, name, 20, color, True)
            times = values(source, arm, count)
            bar(435, line - 16, 415, 16, PALE)
            bar(435, line - 16, round(times[0] * 415 / scale, 2), 16, color)
            for x, t in zip((975, 1100, 1228), times, strict=True):
                label(x, line, f"{t:.3f}", 20, color, x == 975, True)
        y += 92
    return y


def embedding(data):
    rows = {(r["source"], r["measurement"], r["arm"]): r for r in data}
    header(
        1240,
        "CUDA",
        "Building indexes and embedding queries",
        "Paired p50 bars with p99 and p100 values for two BEIR datasets. "
        "The document encoder stayed the same. CUDA now transfers less data before pooling. "
        "Query replay lowers the median and has mixed tail results.",
    )
    bar(52, 142, 1176, 2, RULE)
    sync_bottom = section(
        rows,
        191,
        "Fresh indexing",
        "Seconds per sync   ·   First round 8 pairs   ·   Repeat 4 pairs",
        [
            (
                f"index/{name.lower()}-sync{suffix}",
                f"{name}   ·   run {number}",
                f"{papers:,} papers",
                pairs,
            )
            for name, papers in (("SciFact", 5183), ("SciDocs", 25657))
            for number, suffix, pairs in ((1, "", 8), (2, "-repeat", 4))
        ],
        "sync",
        ("Full copy", "Packed"),
        1000,
    )
    label(
        52,
        sync_bottom + 21,
        "Only the transfer after encoding changed. Stored vectors and PLAID files matched in every run.",
        20,
        MUTED,
    )
    bar(52, sync_bottom + 49, 1176, 2, RULE)
    query_bottom = section(
        rows,
        sync_bottom + 99,
        "Warm query embedding",
        "Milliseconds per query   ·   12 process pairs per row",
        [
            (
                f"encoder/{name.lower()}-{key}",
                f"{name}   ·   run {number}",
                f"{n:,} calls per method",
                n,
            )
            for name, n in (("SciFact", 3600), ("SciDocs", 12000))
            for number, key in enumerate(("replay", "repeat"), 1)
        ],
        "encoder warm",
        ("Standard", "Replay"),
        1,
    )
    bar(36, query_bottom + 22, 1208, 84, PALE)
    label(
        52,
        query_bottom + 56,
        "Replay is automatic for eligible queries. Vectors matched exactly. Slowest requests varied.",
        20,
        bold=True,
    )
    label(
        52,
        query_bottom + 87,
        "Bars start at zero within each section. Lower is faster. Each p100 is the largest observed time.",
        19,
        MUTED,
    )


def automatic(data):
    rows = {(r["source"], r["measurement"], r["arm"]): r for r in data}
    header(
        1130,
        "MCP + CUDA",
        "Automatic CUDA replay for warm queries",
        "Median time bars and p50, p99 and p100 in milliseconds on SciFact and SciDocs. "
        "The previous and automatic builds used their defaults on identical indexes.",
    )
    bar(52, 142, 1176, 2, RULE)
    for top, title, directory, metric, pairs in (
        (191, "Query embedding", "encoder", "warm", 24),
        (481, "MCP semantic search", "mcp", "semantic_search", 16),
        (771, "MCP hybrid search", "mcp", "search", 16),
    ):
        if top > 191:
            bar(52, top - 51, 1176, 2, RULE)
        section(
            rows,
            top,
            title,
            f"Milliseconds per call   ·   {pairs} process pairs per dataset",
            [
                (
                    f"{directory}/{name.lower()}{{,-repeat}}",
                    name,
                    f"{n * pairs:,} calls per build",
                    n * pairs,
                )
                for name, n in (("SciFact", 300), ("SciDocs", 1000))
            ],
            metric,
            ("Previous", "Automatic"),
            1,
        )
    bar(36, 1020, 1208, 84, PALE)
    label(
        52,
        1054,
        "Query vectors and complete MCP responses matched. Recording the graph costs extra on first use.",
        20,
        bold=True,
    )
    label(
        52,
        1086,
        "Each section uses its own scale starting at zero. Lower is faster. The p100 is the slowest measured call.",
        19,
        MUTED,
    )


def documents(data):
    rows = {(r["source"], r["measurement"], r["arm"]): r for r in data}
    header(
        1136,
        "CUDA",
        "Document embedding and fresh indexing",
        "Time to embed 128 generated documents at three batch settings and to build "
        "fresh SciFact and SciDocs indexes at the default setting. Values are p50, "
        "p99 and p100. Each comparison keeps the same batch boundaries.",
    )
    bar(52, 142, 1176, 2, RULE)
    section(
        rows,
        191,
        "Document embedding",
        "Milliseconds per 128 documents   ·   120 calls per build",
        [
            ("documents/encoder-64", "64", "DocBERT default", 120),
            ("documents/encoder-32", "32", "Library default", 120),
            ("documents/encoder-16", "16", "Smaller batches", 120),
        ],
        "documents",
        ("Previous", "Automatic"),
        1,
        category="Batch setting",
    )
    bar(52, 522, 1176, 2, RULE)
    section(
        rows,
        573,
        "Fresh indexing",
        "Seconds per sync   ·   Batch 64   ·   4 pairs then 8 pairs",
        [
            (
                f"documents/{name.lower()}{suffix}-sync",
                f"{name}  ·  run {number}",
                f"{papers:,} papers",
                count,
            )
            for name, papers in (("SciFact", 5183), ("SciDocs", 25657))
            for number, suffix, count in ((1, "", 4), (2, "-repeat", 8))
        ],
        "sync",
        ("Previous", "Automatic"),
        1000,
    )
    bar(36, 1007, 1208, 102, PALE)
    label(
        52,
        1039,
        "Each batch setting preserved its original vectors. Both indexes matched byte for byte.",
        20,
        bold=True,
    )
    label(
        52,
        1068,
        "Two batches use extra GPU memory. Lower times are better. Each section has its own scale.",
        19,
        MUTED,
    )
    label(
        52,
        1095,
        "The p100 is the slowest call. With four or eight fresh builds, p99 and p100 select the same run.",
        19,
        MUTED,
    )


def main():
    plots = {
        "scifact": scifact,
        "matched": matched,
        "embedding": embedding,
        "automatic": automatic,
        "documents": documents,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plot", choices=plots)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open() as stream:
        plots[args.plot](list(csv.DictReader(stream)))
    print("  </g>\n</svg>")


if __name__ == "__main__":
    main()
