#!/usr/bin/env python3
"""Generate crisp, zero-dependency, GitHub-ready dark-mode SVG charts for UsualKettle v1.0.

Outputs 4 standalone SVGs (sanitizer-safe: no <script>, no <foreignObject>, no external fonts):
  1. roofline_3host.svg   — 3-Host DDR4 TrueLine Roofline & 2020 iMac Flex-Mode Discovery
  2. cold_moe_ring.svg    — DRAM-Cold 128-Expert MoE Ring (zero L2/L3 reuse) & 28/28 GFNI+VNNI Wins
  3. gdn_43_speedups.svg  — Gated DeltaNet range and rollback summary
  4. dualbus_pareto.svg   — 93%-Overlap SSE Dual-Bus Coexistence Pareto (P7 + 4P Net-Positive on Dense 7B)

Usage:
  python3 tools/gen_charts.py --out-dir docs/charts
  python3 tools/gen_charts.py --report-json report.json --out-dir docs/charts
  python3 tools/gen_charts.py --dump-default-json docs/charts/v1_launch_data.json
"""

from __future__ import annotations

import argparse
import copy
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tomllib  # Python 3.11+
except ImportError:
    tomllib = None  # type: ignore[assignment]


FONT_SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
FONT_MONO = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,monospace"

PALETTE = {
    "bg": "#0d1117",
    "card": "#161b22",
    "subcard": "#1c2128",
    "border": "#30363d",
    "grid": "#21262d",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "blue": "#58a6ff",
    "blue_dark": "#1f6feb",
    "green": "#3fb950",
    "green_dark": "#238636",
    "amber": "#e3b341",
    "amber_dark": "#9e6a03",
    "orange": "#f0883e",
    "purple": "#bc8cff",
    "purple_dark": "#8957e5",
    "red": "#f85149",
    "red_dark": "#da3633",
}


DEFAULT_LAUNCH_DATA: Dict[str, Any] = {
    "schema_version": "usualkettle-charts-v1.0",
    "roofline_3host": [
        {
            "host": "cometlake-ddr4",
            "title": "cometlake-ddr4 · i9-10900 (10P Comet Lake)",
            "hw_note": "Aurora R11 · Dual-Ch DDR4 · RTX 3090",
            "telemetry": "22.5 MiB SRAM · 54–57°C (dell_smm pwm2=255)",
            "bars": [
                {"label": "STREAM Copy (THP +18.2%)", "gbps": 44.31, "color": "green"},
                {"label": "STREAM Triad", "gbps": 40.67, "color": "blue"},
            ],
            "ceilings": [],
        },
        {
            "host": "raptorlake-ddr4",
            "title": "raptorlake-ddr4 · i9-13900KF (8P+16E Raptor Lake)",
            "hw_note": "Dual-Ch DDR4-3200 · RTX 3090 Ti · P:E FMA 2.38×",
            "telemetry": "68.0 MiB SRAM · 41.0°C pkg · GFNI+VNNI+WAITPKG",
            "bars": [
                {"label": "STREAM NT-Triad (no RFO)", "gbps": 38.03, "color": "blue"},
                {"label": "STREAM Pure Read (Triad 37.13)", "gbps": 37.92, "color": "purple"},
            ],
            "ceilings": [
                {"label": "2×DDR4-3200 (51.2)", "gbps": 51.20, "color": "muted"},
            ],
        },
        {
            "host": "2020-imac",
            "title": "2020 iMac · i9-10910 (96 GiB Flex Mode)",
            "hw_note": "Asymmetric 32+64 GB DDR4-2667 Discovery!",
            "telemetry": "22.5 MiB SRAM · 57.7°C (unpriv AppleSMC)",
            "bars": [
                {"label": "STREAM NT-Triad (2M Superpage)", "gbps": 25.83, "color": "amber"},
                {"label": "STREAM Pure Read", "gbps": 24.96, "color": "orange"},
            ],
            "ceilings": [
                {"label": "Flex Cap 32.0", "gbps": 32.00, "color": "amber"},
                {"label": "48+48G Fix 42.67 (+33.3%)", "gbps": 42.67, "color": "green"},
            ],
        },
    ],
    "cold_moe_ring": {
        "gfni_vs_avx2_wins": "28 / 28",
        "roof_bars": [
            {
                "label": "raptorlake-ddr4 · KQ2_128S",
                "sub": "GFNI+VNNI · 161.8 MiB > 68M SRAM",
                "pct_roof": 81.60,
                "prev_pct": None,
                "callout": "81.6% roof (30.95 GB/s)",
                "color": "blue",
            },
            {
                "label": "2020 iMac · KQ4_R4",
                "sub": "Tuned AVX2 + 2M Superpage",
                "pct_roof": 90.35,
                "prev_pct": 66.38,
                "callout": "90.35% roof (+36.1%)",
                "color": "green",
            },
            {
                "label": "2020 iMac · KQ3_64",
                "sub": "5-uop CML Unpack + JCC Fix",
                "pct_roof": 87.65,
                "prev_pct": 64.35,
                "callout": "87.65% roof (+36.2%)",
                "color": "amber",
            },
        ],
        "est_tps_28l": [
            {
                "host": "raptorlake-ddr4 (i9-13900KF)",
                "detail": "KQ2_128S · 30.95 GB/s · DDR4-3200",
                "tps": 46.30,
                "color": "blue",
            },
            {
                "host": "2020 iMac (i9-10910)",
                "detail": "KQ2_128S · DDR4-2667 Flex Mode",
                "tps": 25.13,
                "color": "amber",
            },
        ],
    },
    "gdn_43": {
        "wins": 43,
        "total": 43,
        "min_speedup": 1.08,
        "max_speedup": 1.77,
        "write_free_b4_speedup": 6.91,
        "write_free_b6_speedup": 7.84,
        "size_reduction_x": 64,
        "clone_mib_range": "8.0–12.0 MiB",
        "ring_kib_range": "128–192 KiB",
    },
    "dualbus_pareto": {
        "overlap_pct": 93.0,
        "points": [
            {
                "label": "Unpinned 8P (nice 0, poll 50)",
                "gpu_delta_pct": -10.69,
                "cpu_delta_pct": 0.0,
                "net_tps": -2.50,
                "color": "red",
                "highlight": False,
            },
            {
                "label": "6P Sidecar (nice 10, poll 0)",
                "gpu_delta_pct": -7.37,
                "cpu_delta_pct": -0.90,
                "net_tps": 0.82,
                "color": "amber",
                "highlight": False,
            },
            {
                "label": "v1.0 P7 + 4P (93% SSE overlap)",
                "gpu_delta_pct": -4.68,
                "cpu_delta_pct": -1.08,
                "net_tps": 3.67,
                "color": "green",
                "highlight": True,
            },
        ],
        "hero_point": {
            "config": "P7 GPU Isolation + 4P Sidecar",
            "overlap_pct": 93.0,
            "gpu_delta_pct": -4.68,
            "cpu_delta_pct": -1.08,
            "net_tps": 3.67,
            "workload": "Dense 7B (~98% DRAM roof stress)",
            "moe_net_projection": "+30 to +41 tok/s net",
        },
    },
}


def esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def parse_flat_toml(text: str) -> Dict[str, Any]:
    """Minimal stdlib fallback parser for flat [section] key = value kettle.toml files."""
    if tomllib is not None:
        return tomllib.loads(text)
    root: Dict[str, Any] = {}
    sec: Dict[str, Any] = root
    for raw_line in text.splitlines():
        in_q = False
        clean_chars: List[str] = []
        for ch in raw_line:
            if ch == '"':
                in_q = not in_q
            if ch == "#" and not in_q:
                break
            clean_chars.append(ch)
        line = "".join(clean_chars).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sname = line[1:-1].strip()
            sec = root.setdefault(sname, {})
            continue
        if "=" not in line:
            continue
        k, v = [p.strip() for p in line.split("=", 1)]
        if v.startswith('"') and v.endswith('"'):
            sec[k] = v[1:-1]
        elif v in ("true", "false"):
            sec[k] = v == "true"
        elif v.startswith("[") and v.endswith("]"):
            inner = v[1:-1].strip()
            sec[k] = [x.strip().strip('"') for x in inner.split(",") if x.strip()] if inner else []
        else:
            try:
                sec[k] = int(v) if "." not in v else float(v)
            except ValueError:
                sec[k] = v
    return root


class SvgDoc:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.w = width
        self.h = height
        self.lines: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{esc(title)}">',
            f"  <title>{esc(title)}</title>",
            "  <defs>",
            f'    <linearGradient id="grad-blue" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0%" stop-color="{PALETTE["blue_dark"]}"/>'
            f'<stop offset="100%" stop-color="{PALETTE["blue"]}"/></linearGradient>',
            f'    <linearGradient id="grad-green" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0%" stop-color="{PALETTE["green_dark"]}"/>'
            f'<stop offset="100%" stop-color="{PALETTE["green"]}"/></linearGradient>',
            f'    <linearGradient id="grad-amber" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0%" stop-color="{PALETTE["amber_dark"]}"/>'
            f'<stop offset="100%" stop-color="{PALETTE["amber"]}"/></linearGradient>',
            f'    <linearGradient id="grad-orange" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0%" stop-color="{PALETTE["amber_dark"]}"/>'
            f'<stop offset="100%" stop-color="{PALETTE["orange"]}"/></linearGradient>',
            f'    <linearGradient id="grad-purple" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0%" stop-color="{PALETTE["purple_dark"]}"/>'
            f'<stop offset="100%" stop-color="{PALETTE["purple"]}"/></linearGradient>',
            f'    <linearGradient id="grad-red" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0%" stop-color="{PALETTE["red_dark"]}"/>'
            f'<stop offset="100%" stop-color="{PALETTE["red"]}"/></linearGradient>',
            "  </defs>",
            f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
            f'fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}" stroke-width="1.5"/>',
        ]

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        rx: float = 6,
        stroke: Optional[str] = None,
        stroke_width: float = 1.0,
        opacity: Optional[float] = None,
    ) -> None:
        st = f' stroke="{esc(stroke)}" stroke-width="{stroke_width}"' if stroke else ""
        op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
        self.lines.append(
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{max(0.0, w):.1f}" height="{max(0.0, h):.1f}" '
            f'rx="{rx:.1f}" fill="{esc(fill)}"{st}{op}/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str,
        width: float = 1.0,
        dash: Optional[str] = None,
    ) -> None:
        da = f' stroke-dasharray="{esc(dash)}"' if dash else ""
        self.lines.append(
            f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{esc(stroke)}" stroke-width="{width:.2f}"{da}/>'
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        stroke: Optional[str] = None,
        stroke_width: float = 1.5,
        opacity: Optional[float] = None,
    ) -> None:
        st = f' stroke="{esc(stroke)}" stroke-width="{stroke_width}"' if stroke else ""
        op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
        self.lines.append(
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{esc(fill)}"{st}{op}/>'
        )

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: int = 12,
        fill: str = PALETTE["text"],
        weight: str = "400",
        anchor: str = "start",
        mono: bool = False,
    ) -> None:
        ff = FONT_MONO if mono else FONT_SANS
        self.lines.append(
            f'  <text x="{x:.1f}" y="{y:.1f}" fill="{esc(fill)}" font-family="{ff}" '
            f'font-size="{size}" font-weight="{esc(weight)}" text-anchor="{esc(anchor)}">'
            f"{esc(content)}</text>"
        )

    def badge(self, x: float, y: float, w: float, h: float, label: str, color_key: str) -> None:
        fg = PALETTE[color_key]
        self.rect(x, y, w, h, PALETTE["subcard"], rx=h / 2.0, stroke=fg, stroke_width=1.2)
        self.text(x + w / 2.0, y + h * 0.67, label, size=11, fill=fg, weight="700", anchor="middle", mono=True)

    def header(self, title: str, subtitle: str, badge_text: str, badge_color: str = "green") -> None:
        self.text(26, 34, title, size=17, fill=PALETTE["text"], weight="700")
        self.text(26, 54, subtitle, size=11, fill=PALETTE["muted"])
        bw = max(145.0, len(badge_text) * 7.6 + 24.0)
        self.badge(self.w - 24 - bw, 18, bw, 26, badge_text, badge_color)

    def footer(self, left_note: str, right_note: str = "UsualKettle v1.0 · TrueLine") -> None:
        self.text(26, self.h - 14, left_note, size=10, fill=PALETTE["muted"], mono=True)
        self.text(self.w - 26, self.h - 14, right_note, size=10, fill=PALETTE["muted"], anchor="end", mono=True)

    def render(self) -> str:
        return "\n".join(self.lines + ["</svg>\n"])


def render_roofline_3host(data: Dict[str, Any]) -> str:
    hosts = data["roofline_3host"]
    row_h = 98
    card_h = 30 + len(hosts) * row_h
    total_h = 74 + card_h + 38
    svg = SvgDoc(920, total_h, "UsualKettle 3-Host DDR4 TrueLine Roofline")
    svg.header(
        "TrueLine 3-Host Consumer Intel DDR4 Roofline & Flex-Mode Discovery",
        "Measured DRAM bandwidth ceilings (buffers >= 2× total L2+L3 SRAM) across 10th–13th Gen Linux & macOS",
        "3 Verified Silicon Hosts",
        "blue",
    )
    svg.rect(24, 70, 872, card_h, PALETTE["card"], rx=10, stroke=PALETTE["border"])

    x0 = 320.0
    max_gbps = 55.0
    plot_w = 495.0

    def gx(gbps: float) -> float:
        return x0 + (min(max_gbps, max(0.0, gbps)) / max_gbps) * plot_w

    for tick in (0, 10, 20, 30, 40, 50):
        tx = gx(float(tick))
        svg.line(tx, 86, tx, 70 + card_h - 22, PALETTE["grid"], 1.0)
        svg.text(tx, 70 + card_h - 7, f"{tick} GB/s", size=10, fill=PALETTE["muted"], anchor="middle", mono=True)

    for idx, h in enumerate(hosts):
        ry = 92 + idx * row_h
        if idx > 0:
            svg.line(38, ry - 12, 880, ry - 12, PALETTE["grid"], 1.0)
        svg.text(38, ry + 10, h["title"], size=13, fill=PALETTE["text"], weight="700")
        svg.text(38, ry + 28, h["hw_note"], size=11, fill=PALETTE["muted"])
        svg.text(38, ry + 46, h["telemetry"], size=10, fill=PALETTE["blue"], mono=True)

        for b_idx, bar in enumerate(h["bars"][:2]):
            by = ry + 2 + b_idx * 28
            bw = gx(float(bar["gbps"])) - x0
            ckey = bar.get("color", "blue")
            svg.rect(x0, by, bw, 19, f"url(#grad-{ckey})", rx=4)
            svg.text(
                x0 + bw + 7,
                by + 13.5,
                f'{bar["gbps"]:.2f} GB/s · {bar["label"]}',
                size=10,
                fill=PALETTE["text"],
                weight="600",
                mono=True,
            )

        for c_idx, ceil in enumerate(h.get("ceilings", [])):
            cx = gx(float(ceil["gbps"]))
            ccol = PALETTE.get(ceil.get("color", "muted"), PALETTE["muted"])
            svg.line(cx, ry - 2, cx, ry + 54, ccol, 1.5, dash="4,3")
            label_y = ry + 68 + c_idx * 12
            svg.text(cx, label_y, ceil["label"], size=9, fill=ccol, weight="600", anchor="middle", mono=True)

    svg.footer("Anti-Cheat: STREAM arrays auto-scaled >= 2× on-die SRAM | Slot 2<->3 swap restores 42.67 GB/s (+33.3%) on iMac")
    return svg.render()


def render_cold_moe_ring(data: Dict[str, Any]) -> str:
    cfg = data["cold_moe_ring"]
    svg = SvgDoc(920, 460, "DRAM-Cold 128-Expert MoE Ring & GFNI+VNNI Shootout")
    svg.header(
        "DRAM-Cold 128-Expert MoE Ring (128 × 1856 × 2688 — Zero L2/L3 Cache Reuse)",
        "161.8–305.2 MiB ring strictly exceeds on-die SRAM (68.0 MiB 13900KF / 22.5 MiB iMac), 6 routed experts/step",
        f'GFNI+VNNI: {cfg["gfni_vs_avx2_wins"]} Wins vs AVX2',
        "green",
    )

    # Left panel: % of pure-read DRAM roofline
    svg.rect(24, 72, 540, 344, PALETTE["card"], rx=10, stroke=PALETTE["border"])
    svg.text(42, 98, "Realized % of Physical Pure-Read DRAM Roofline", size=14, fill=PALETTE["text"], weight="700")
    svg.text(42, 115, "Dashed ghost bars show pre-superpage/pre-5uop macOS baseline", size=11, fill=PALETTE["muted"])

    bx0 = 205.0
    bw_max = 310.0
    for pct in (0, 25, 50, 75, 100):
        px = bx0 + (pct / 100.0) * bw_max
        svg.line(px, 128, px, 326, PALETTE["grid"], 1.0, dash="3,3" if pct == 100 else None)
        svg.text(px, 341, f"{pct}%", size=10, fill=PALETTE["muted"], anchor="middle", mono=True)

    for idx, item in enumerate(cfg["roof_bars"]):
        by = 142 + idx * 62
        svg.text(42, by + 13, item["label"], size=12, fill=PALETTE["text"], weight="700")
        svg.text(42, by + 29, item["sub"], size=10, fill=PALETTE["muted"])

        if item.get("prev_pct"):
            pw = (float(item["prev_pct"]) / 100.0) * bw_max
            svg.rect(bx0, by + 3, pw, 24, PALETTE["subcard"], rx=4, stroke=PALETTE["red"], stroke_width=1.1)

        w = (min(105.0, float(item["pct_roof"])) / 100.0) * bw_max
        ckey = item.get("color", "blue")
        svg.rect(bx0, by + 3, w, 24, f"url(#grad-{ckey})", rx=4, opacity=0.92)
        svg.text(bx0 + 10, by + 19, item["callout"], size=11, fill="#ffffff", weight="700", mono=True)

    svg.rect(40, 354, 508, 48, PALETTE["subcard"], rx=6, stroke=PALETTE["border"])
    svg.text(52, 373, "Anti-Cheat SRAM Proof: 161.8 MiB (KQ2_128S) = 2.38× 13900KF SRAM & 7.19× iMac SRAM.", size=10, fill=PALETTE["text"], mono=True)
    svg.text(52, 390, "Sequential (s*6 + e) mod 128 rotation guarantees 0% L2/L3 weight reuse across 21 consecutive steps.", size=10, fill=PALETTE["muted"], mono=True)

    # Right panel: Est 28-layer 3B-active MoE tok/s + 28/28 shootout card
    svg.rect(580, 72, 316, 344, PALETTE["card"], rx=10, stroke=PALETTE["border"])
    svg.text(598, 98, "Est. 28-Layer MoE Decode", size=14, fill=PALETTE["text"], weight="700")
    svg.text(598, 115, "KQ2_128S (2.125 bpw, 3 Projections/L)", size=11, fill=PALETTE["muted"])

    max_tps = 55.0
    for idx, row in enumerate(cfg["est_tps_28l"]):
        ry = 136 + idx * 72
        svg.text(598, ry + 12, row["host"], size=12, fill=PALETTE["text"], weight="700")
        svg.text(598, ry + 27, row["detail"], size=10, fill=PALETTE["muted"])
        rw = (float(row["tps"]) / max_tps) * 205.0
        ckey = row.get("color", "blue")
        svg.rect(598, ry + 35, rw, 20, f"url(#grad-{ckey})", rx=4)
        svg.text(598 + rw + 8, ry + 49, f'{row["tps"]:.2f} t/s', size=12, fill=PALETTE[ckey], weight="700", mono=True)

    svg.rect(596, 286, 284, 116, PALETTE["subcard"], rx=8, stroke=PALETTE["green"], stroke_width=1.2)
    svg.text(610, 310, "Dual-ISA Non-256 Kernel Sweep", size=12, fill=PALETTE["green"], weight="700")
    svg.text(610, 331, f'• GFNI+AVX-VNNI: {cfg["gfni_vs_avx2_wins"]} wins vs AVX2', size=11, fill=PALETTE["text"], mono=True)
    svg.text(610, 350, "• Exact K=2688 & K=1856 (64-w tail)", size=11, fill=PALETTE["text"], mono=True)
    svg.text(610, 369, "• 5-uop GFNI-free Comet Lake unpack", size=11, fill=PALETTE["text"], mono=True)
    svg.text(610, 388, "• Rel-L2 error < 1e-4 across 6 quants", size=11, fill=PALETTE["muted"], mono=True)

    svg.footer("Shapes: Cascade-3 / Nemotron-H non-256 MoE (6 of 128 experts × 1856 × 2688, B=1..8)")
    return svg.render()


def _gdn_summary(gdn: Dict[str, Any]):
    """Keep v1 aggregate data separate from explicitly sourced observations."""
    def ratio(value: Any) -> float:
        if (type(value) not in (int, float) or not 0 < value <= 1e6
                or not math.isfinite(value)):
            raise ValueError("Expected a finite positive speed ratio up to 1e6")
        return float(value)

    source = gdn.get("shape_source")
    if source is not None:
        if not isinstance(source, str) or not source.strip() or len(source) > 55 or not source.isprintable():
            raise ValueError("Supply a short printable source label")
        samples = gdn.get("shape_speedups")
        if not isinstance(samples, list) or not 1 <= len(samples) <= 128:
            raise ValueError("Supply 1 to 128 sourced GDN samples")
        speeds = sorted(map(ratio, samples))
        return speeds[0], speeds[-1], sum(x > 1 for x in speeds), len(speeds), speeds

    # Old chart bundles contain a generated 43-element curve. Without provenance
    # even a plausible list of values must never turn into per-shape observations.
    low, high = ratio(gdn["min_speedup"]), ratio(gdn["max_speedup"])
    wins, total = gdn["wins"], gdn["total"]
    if (type(wins) is not int or type(total) is not int or not 0 <= wins <= total
            or total == 0 or low > high or (low > 1) != (wins == total)
            or (high > 1) != (wins > 0) or (total == 1 and low != high)):
        raise ValueError("Inconsistent GDN aggregate")
    return low, high, wins, total, []


def render_gdn_43_speedups(data: Dict[str, Any]) -> str:
    gdn = data["gdn_43"]
    low, high, wins, total, speeds = _gdn_summary(gdn)
    svg = SvgDoc(920, 450, "Gated DeltaNet speed range and speculative rollback")
    svg.header(
        "Gated DeltaNet kernel speed and speculative rollback",
        "Kernel ratios compare the recurrent operation with its reference implementation.",
        "Supplied samples" if speeds else "Archived summary",
        "purple",
    )
    svg.rect(24, 72, 550, 334, PALETTE["card"], rx=10, stroke=PALETTE["border"])
    svg.text(46, 105, "Recurrent kernel speed relative to baseline", size=16, weight="700")
    svg.text(46, 132, f"{wins} of {total} shapes exceeded 1.00×", size=13, fill=PALETTE["muted"])
    svg.text(46, 183, f"{low:.3g}× to {high:.3g}×", size=28, weight="700", mono=True)
    span = max(high, 1.0)

    def gx(value: float) -> float:
        return 52 + value / span * 490

    svg.line(52, 266, 542, 266, PALETTE["border"], width=2)
    svg.line(gx(1), 207, gx(1), 277, PALETTE["muted"], dash="4 4")
    svg.text(52, 294, "0", size=11, mono=True)
    svg.text(gx(1), 294, "1.00×", size=11, anchor="end", mono=True)
    svg.line(gx(low), 242, gx(high), 242, PALETTE["purple"], width=6)
    for edge in (low, high):
        svg.line(gx(edge), 230, gx(edge), 254, PALETTE["purple"], width=3)
    if speeds:
        for speed in speeds:
            svg.circle(gx(speed), 214, 3, PALETTE["blue"])
        hint = "Dots show supplied ratios. Equal values overlap."
        detail = "Source — " + gdn["shape_source"]
    else:
        hint = "Only the reported range and win count are available."
        detail = "Individual shape results have no source in this bundle."
    svg.text(46, 346, hint, size=13, weight="600")
    svg.text(46, 370, detail, size=12, fill=PALETTE["muted"])

    # Right panel: Write-free speculative GDN rollback
    svg.rect(590, 72, 306, 334, PALETTE["card"], rx=10, stroke=PALETTE["border"])
    svg.text(608, 98, "Archived rollback comparison", size=14, fill=PALETTE["text"], weight="700")
    svg.text(608, 115, "32 Heads × 128 × 128 Tree Verify", size=11, fill=PALETTE["muted"])

    wf_rows = [
        ("Naive Full-State Clone", 1.00, "red", "1.00× (baseline)"),
        ("Write-Free Verify (B=4)", float(gdn["write_free_b4_speedup"]), "blue", f'{gdn["write_free_b4_speedup"]:.2f}× faster'),
        ("Write-Free Verify (B=6)", float(gdn["write_free_b6_speedup"]), "purple", f'{gdn["write_free_b6_speedup"]:.2f}× faster'),
    ]
    for idx, (lbl, mult, ckey, tag) in enumerate(wf_rows):
        ry = 138 + idx * 48
        svg.text(608, ry + 11, lbl, size=11, fill=PALETTE["text"], weight="600")
        rw = (mult / 8.8) * 180.0
        svg.rect(608, ry + 17, max(16.0, rw), 18, f"url(#grad-{ckey})", rx=4)
        svg.text(608 + max(16.0, rw) + 8, ry + 30, tag, size=11, fill=PALETTE[ckey], weight="700", mono=True)

    svg.rect(606, 286, 274, 104, PALETTE["subcard"], rx=8, stroke=PALETTE["purple"], stroke_width=1.2)
    svg.text(620, 310, f'{gdn["size_reduction_x"]}× Smaller Rollback State', size=14, fill=PALETTE["purple"], weight="700", mono=True)
    svg.text(620, 332, f'Full clone:  {gdn["clone_mib_range"]} / layer', size=11, fill=PALETTE["muted"], mono=True)
    svg.text(620, 351, f'Factor ring: {gdn["ring_kib_range"]} / layer', size=11, fill=PALETTE["green"], weight="700", mono=True)
    svg.text(620, 372, "Rejected branches skip writes", size=11, fill=PALETTE["text"], mono=True)

    svg.footer("Kernel comparisons only. End-to-end throughput requires a separate test.")
    return svg.render()


def render_dualbus_pareto(data: Dict[str, Any]) -> str:
    db = data["dualbus_pareto"]
    hero = db["hero_point"]
    svg = SvgDoc(920, 450, "UsualKettle Dual-Bus Coexistence Pareto")
    svg.header(
        '"Gen While You Gen" — 93%-Overlap SSE Dual-Bus Coexistence Pareto',
        "Live RTX 3090 Ti (:18081) + i9-13900KF DDR4-3200 (:18082) under worst-case Dense 7B (~98% DRAM roof) stress",
        f'{db["overlap_pct"]:.0f}% Active SSE Overlap',
        "green",
    )

    # Left scatter/frontier plot
    svg.rect(24, 72, 562, 334, PALETTE["card"], rx=10, stroke=PALETTE["border"])
    svg.text(42, 98, "GPU Interference vs Net System Throughput Delta", size=14, fill=PALETTE["text"], weight="700")
    svg.text(42, 115, "Up & right is better (closer to 0% GPU dip, positive net combined tok/s)", size=11, fill=PALETTE["muted"])

    px0, px1 = 92.0, 558.0
    py_bot, py_top = 352.0, 132.0
    x_min, x_max = -12.0, 0.0
    y_min, y_max = -3.5, 5.0

    def gx(gpu_pct: float) -> float:
        c = min(x_max, max(x_min, gpu_pct))
        return px0 + ((c - x_min) / (x_max - x_min)) * (px1 - px0)

    def gy(net_tps: float) -> float:
        c = min(y_max, max(y_min, net_tps))
        return py_bot - ((c - y_min) / (y_max - y_min)) * (py_bot - py_top)

    y_zero = gy(0.0)
    # Shaded net-positive region
    svg.rect(px0, py_top, px1 - px0, y_zero - py_top, PALETTE["green"], rx=0, opacity=0.07)
    svg.text(px0 + 8, py_top + 16, "NET-POSITIVE DUAL-BUS ZONE (Combined > Solo GPU)", size=10, fill=PALETTE["green"], weight="700", mono=True)

    for xt in (-12, -10, -8, -6, -4, -2, 0):
        tx = gx(float(xt))
        svg.line(tx, py_top, tx, py_bot, PALETTE["grid"], 1.0)
        svg.text(tx, py_bot + 16, f"{xt}%", size=10, fill=PALETTE["muted"], anchor="middle", mono=True)

    for yt in (-2, 0, 2, 4):
        ty = gy(float(yt))
        is_z = yt == 0
        svg.line(px0, ty, px1, ty, PALETTE["green"] if is_z else PALETTE["grid"], 1.4 if is_z else 1.0, dash="5,3" if is_z else None)
        svg.text(px0 - 8, ty + 4, f"{yt:+d} t/s", size=10, fill=PALETTE["green"] if is_z else PALETTE["muted"], anchor="end", mono=True)

    svg.text((px0 + px1) / 2.0, 392, ":18081 GPU Throughput Delta vs Solo (%)", size=11, fill=PALETTE["muted"], anchor="middle")

    pts = db["points"]
    for i in range(len(pts) - 1):
        svg.line(
            gx(float(pts[i]["gpu_delta_pct"])),
            gy(float(pts[i]["net_tps"])),
            gx(float(pts[i + 1]["gpu_delta_pct"])),
            gy(float(pts[i + 1]["net_tps"])),
            PALETTE["muted"],
            1.5,
            dash="4,4",
        )

    for pt in pts:
        cx = gx(float(pt["gpu_delta_pct"]))
        cy = gy(float(pt["net_tps"]))
        col = PALETTE[pt.get("color", "blue")]
        if pt.get("highlight"):
            svg.circle(cx, cy, 13, col, opacity=0.22)
            svg.circle(cx, cy, 7.5, col, stroke="#ffffff", stroke_width=2.0)
            svg.rect(cx - 210, cy - 16, 196, 36, PALETTE["subcard"], rx=6, stroke=col, stroke_width=1.3)
            svg.text(cx - 200, cy - 1, pt["label"], size=10, fill=col, weight="700", mono=True)
            svg.text(
                cx - 200,
                cy + 13,
                f'GPU {pt["gpu_delta_pct"]:+.2f}% · CPU {pt["cpu_delta_pct"]:+.2f}% · {pt["net_tps"]:+.2f} t/s',
                size=9,
                fill=PALETTE["text"],
                mono=True,
            )
        else:
            svg.circle(cx, cy, 6.0, col, stroke="#0d1117", stroke_width=1.5)
            svg.text(cx + 11, cy + 4, f'{pt["label"]} ({pt["gpu_delta_pct"]:+.2f}% GPU)', size=10, fill=PALETTE["text"], mono=True)

    # Right telemetry scorecard
    svg.rect(602, 72, 294, 334, PALETTE["card"], rx=10, stroke=PALETTE["border"])
    svg.text(620, 98, "Verified P7 + 4P Scorecard", size=14, fill=PALETTE["text"], weight="700")
    svg.text(620, 115, hero["workload"], size=11, fill=PALETTE["muted"])

    metrics = [
        ("Matched SSE Overlap", f'{hero["overlap_pct"]:.0f}%+', "blue"),
        ("GPU (:18081) Delta", f'{hero["gpu_delta_pct"]:+.2f}%', "amber"),
        ("CPU (:18082) Delta", f'{hero["cpu_delta_pct"]:+.2f}%', "blue"),
        ("Net Gain (Dense 7B)", f'{hero["net_tps"]:+.2f} tok/s', "green"),
        ("Swap / Throttles", "0.00 GiB / 0", "green"),
    ]
    for idx, (k, v, ckey) in enumerate(metrics):
        ry = 142 + idx * 31
        svg.line(620, ry + 10, 878, ry + 10, PALETTE["grid"], 1.0)
        svg.text(620, ry + 2, k, size=11, fill=PALETTE["muted"])
        svg.text(878, ry + 2, v, size=12, fill=PALETTE[ckey], weight="700", anchor="end", mono=True)

    svg.rect(618, 298, 262, 94, PALETTE["subcard"], rx=8, stroke=PALETTE["blue"], stroke_width=1.2)
    svg.text(630, 320, "Why Dense 7B Is the Hard Test", size=11, fill=PALETTE["blue"], weight="700")
    svg.text(630, 338, "Dense 7B pulls ~98% of DDR4-3200.", size=10, fill=PALETTE["text"], mono=True)
    svg.text(630, 355, "Winning +3.67 t/s here unlocks:", size=10, fill=PALETTE["muted"], mono=True)
    svg.text(630, 376, f'3B-Active MoE: {hero["moe_net_projection"]}', size=12, fill=PALETTE["green"], weight="700", mono=True)

    svg.footer("Measured via tools/bench_dualbus.py continuous matched-window SSE streaming (:18081 + :18082)")
    return svg.render()


def merge_trueline_report(data: Dict[str, Any], report: Dict[str, Any]) -> None:
    """Merge either a full chart bundle or a single-host run_trueline_suite.py report.json."""
    if report.get("schema_version") == "usualkettle-charts-v1.0":
        for k in ("roofline_3host", "cold_moe_ring", "gdn_43", "dualbus_pareto"):
            if k in report:
                data[k] = report[k]
        return

    # Single-host report.json from tools/run_trueline_suite.py
    host_info = report.get("host") or {}
    stream = report.get("trueline_stream") or {}
    hostname = host_info.get("hostname", "local-host")
    cpu_model = host_info.get("cpu_model", "Intel CPU")
    sram_mib = float((report.get("hardware") or {}).get("total_on_die_sram_mib", 0.0))
    peak_temp = float(stream.get("peak_temp_c", -1.0))

    read_gbps = float(stream.get("peak_read_gbps", 0.0))
    nt_gbps = float(stream.get("peak_triad_nt_gbps", 0.0))
    triad_gbps = float(stream.get("peak_dram_gbps", 0.0))
    if max(read_gbps, nt_gbps, triad_gbps) > 0:
        entry = {
            "host": hostname,
            "title": f"{hostname} · {cpu_model[:34]}",
            "hw_note": (report.get("dimm_topology") or {}).get("summary", "TrueLine Live Sweep"),
            "telemetry": f"{sram_mib:.1f} MiB SRAM · {peak_temp:.1f}°C pkg",
            "bars": [
                {"label": "STREAM NT-Triad", "gbps": nt_gbps or triad_gbps, "color": "blue"},
                {"label": "STREAM Pure Read", "gbps": read_gbps or triad_gbps, "color": "green"},
            ],
            "ceilings": [],
        }
        replaced = False
        for i, existing in enumerate(data["roofline_3host"]):
            if existing.get("host") == hostname:
                data["roofline_3host"][i] = entry
                replaced = True
                break
        if not replaced:
            data["roofline_3host"].insert(0, entry)

    eng = report.get("engine_bench") or {}
    wins = eng.get("gfni_vs_avx2") or {}
    if wins.get("total", 0) > 0:
        data["cold_moe_ring"]["gfni_vs_avx2_wins"] = f'{wins["wins"]} / {wins["total"]}'

    db = report.get("dualbus_sse") or {}
    if db.get("overlap_pct"):
        data["dualbus_pareto"]["overlap_pct"] = float(db["overlap_pct"])
        data["dualbus_pareto"]["hero_point"].update(
            {
                "overlap_pct": float(db["overlap_pct"]),
                "gpu_delta_pct": float(db.get("gpu_delta_pct", 0.0)),
                "cpu_delta_pct": float(db.get("cpu_delta_pct", 0.0)),
                "net_tps": float(db.get("net_gain_tps", 0.0)),
            }
        )


def merge_kettle_toml(data: Dict[str, Any], toml_path: Path) -> None:
    cfg = parse_flat_toml(toml_path.read_text(encoding="utf-8"))
    meta = cfg.get("meta") or {}
    hw = cfg.get("hardware") or {}
    tl = cfg.get("trueline") or {}
    synthetic_report = {
        "host": {"hostname": meta.get("hostname", toml_path.stem), "cpu_model": hw.get("cpu_model", "Intel CPU")},
        "hardware": {"total_on_die_sram_mib": hw.get("total_on_die_sram_mib", 0.0)},
        "trueline_stream": {
            "peak_read_gbps": tl.get("peak_read_gbps", 0.0),
            "peak_triad_nt_gbps": tl.get("peak_triad_nt_gbps", 0.0),
            "peak_dram_gbps": tl.get("peak_dram_gbps", 0.0),
            "peak_temp_c": tl.get("peak_observed_temp_c", -1.0),
        },
    }
    merge_trueline_report(data, synthetic_report)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate zero-dep dark-mode SVG charts for UsualKettle.")
    ap.add_argument("--out-dir", default="docs/charts", help="Output directory for generated SVGs")
    ap.add_argument("--report-json", help="Optional report.json (from run_trueline_suite.py) or chart bundle JSON")
    ap.add_argument("--toml", action="append", default=[], help="Optional kettle.toml file(s) to merge into roofline")
    ap.add_argument("--dump-default-json", help="Write historical v1.0 chart inputs to path")
    args = ap.parse_args()

    data = copy.deepcopy(DEFAULT_LAUNCH_DATA)
    if args.dump_default_json:
        dump_p = Path(args.dump_default_json)
        dump_p.parent.mkdir(parents=True, exist_ok=True)
        dump_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Wrote canonical chart dataset: {dump_p}")

    for tpath in args.toml:
        merge_kettle_toml(data, Path(tpath))

    if args.report_json:
        rep = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
        merge_trueline_report(data, rep)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    charts = {
        "roofline_3host.svg": render_roofline_3host(data),
        "cold_moe_ring.svg": render_cold_moe_ring(data),
        "gdn_43_speedups.svg": render_gdn_43_speedups(data),
        "dualbus_pareto.svg": render_dualbus_pareto(data),
    }

    for filename, svg_xml in charts.items():
        dest = out_dir / filename
        dest.write_text(svg_xml, encoding="utf-8")
        print(f"[OK] Generated {dest} ({len(svg_xml):,} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
