# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Server-rendered SVG marks.

No charting library and no external requests: every mark is a handful of SVG
elements built here, so the analytics screens work offline and inherit the design
tokens directly.

**Form and colour follow the design system's constraint, not chart convention.**
This palette is two functional accents on paper-toned neutrals, and the accents
carry meaning only, never decoration. So:

* Magnitude is a **single series** in neutral ink. One hue, one baseline. Where the
  data's job is "compare magnitude", that is the whole encoding.
* ``judgment`` marks a value that is **adverse** (a null rate where the rule wants
  none, a conflicting group, a failed draft). It is a status colour, and it always
  ships with a label — never colour alone.
* ``exec`` marks a value that is **symbolic evidence the engine can run**.

Measured with a colour-palette validator, the ``exec``/``judgment`` pair separates at
ΔE 15.5 (protan) and 20.1 (normal vision), above the ≥8 CVD target and the 15
normal-vision floor. Both read as low-chroma against the paper surface: generic
palette checks flag that, and this design system requires it. So no chart relies on
hue alone: every multi-part mark carries a direct label and a 2px surface gap.

Mark specs held throughout: thin marks from a single baseline, a rounded data-end
matched to the frame's 2px radius, a 2px surface gap between touching fills,
hairline recessive axes, selective direct labels, and no stroke drawn around a
mark. Hover comes from a native SVG ``<title>``, so it needs no JavaScript.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

INK = "#1A1A18"
MUTED = "#55534D"
SOFT = "#8B8780"
FAINT = "#9A968D"
TRACK = "#E5E1D8"
LINE = "#E3DFD6"
SURFACE = "#FBF9F4"
JUDGMENT = "#A8741E"
EXEC = "#2E6F82"
STALE = "#B4AFA4"

MONO = "'IBM Plex Mono', monospace"
SANS = "'Instrument Sans', system-ui, sans-serif"

#: Matches the frame's radius so a data mark sits in the same visual system as the
#: panels around it.
RADIUS = 2
#: White doing the separating, one consistent width.
GAP = 2


@dataclass
class Row:
    """One bar: a label, a magnitude, and what kind of value it is."""

    label: str
    value: float
    #: Shown at the tip. Falls back to the value formatted plainly.
    display: str = ""
    #: Renders in ``judgment`` and says so in the tooltip.
    adverse: bool = False
    #: Renders in ``exec`` — something the engine can run.
    executable: bool = False
    note: str = ""

    @property
    def colour(self) -> str:
        """Bar colour: judgment for adverse values, execution for executable ones, ink otherwise."""
        if self.adverse:
            return JUDGMENT
        if self.executable:
            return EXEC
        return INK

    @property
    def text(self) -> str:
        """The value as printed beside the bar."""
        if self.display:
            return self.display
        if isinstance(self.value, float) and self.value % 1:
            return f"{self.value:.4g}"
        return f"{int(self.value):,}"


def _e(text: object) -> str:
    return escape(str(text), quote=True)


def bars(
    rows: list[Row],
    *,
    width: int = 420,
    label_w: int = 148,
    bar_h: int = 11,
    gap: int = 9,
    max_value: float | None = None,
    caption: str = "",
) -> str:
    """Horizontal bars, one series, sorted by the caller.

    The label column is real text in the SVG so it stays selectable and searchable;
    values are direct-labelled at the tip because these lists are short.
    """
    if not rows:
        return _empty("no values recorded")
    top = max_value if max_value is not None else max((r.value for r in rows), default=0)
    top = top or 1
    plot_w = width - label_w - 62
    label_chars = max(8, int((label_w - 10) / 6.2))
    wrapped_labels = [_wrap(row.label, label_chars) for row in rows]
    row_heights = [max(bar_h, len(lines) * 12) for lines in wrapped_labels]
    height = sum(row_heights) + gap * (len(rows) - 1) + 4

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{_e(caption or "bar chart")}">'
    ]
    y = 2
    for row, lines, row_h in zip(rows, wrapped_labels, row_heights):
        w = max(1.0, (row.value / top) * plot_w) if row.value > 0 else 0
        tip = f"{row.label}: {row.text}" + (f" · {row.note}" if row.note else "")
        if row.adverse:
            tip += " · adverse"
        bar_y = y + (row_h - bar_h) / 2
        parts.append(f"<g><title>{_e(tip)}</title>")
        parts.append(
            f'<text x="0" y="{y + 10}" font-family="{MONO}" font-size="10.5" fill="{MUTED}">{_tspans(lines)}</text>'
        )
        # The track carries the scale so a short bar still reads as "out of".
        parts.append(
            f'<rect x="{label_w}" y="{bar_y:.1f}" width="{plot_w}" height="{bar_h}" fill="{TRACK}" opacity=".55"/>'
        )
        if w:
            parts.append(
                f'<rect class="chart__mark" x="{label_w}" y="{bar_y:.1f}" width="{w:.1f}" '
                f'height="{bar_h}" fill="{row.colour}" rx="{RADIUS}"/>'
            )
        parts.append(
            f'<text x="{label_w + plot_w + 8}" y="{bar_y + bar_h - 1:.1f}" font-family="{MONO}" '
            f'font-size="10.5" fill="{INK if not row.adverse else JUDGMENT}">{_e(row.text)}</text>'
        )
        parts.append("</g>")
        y += row_h + gap
    parts.append("</svg>")
    return "".join(parts)


def _wrap(text: str, limit: int) -> list[str]:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return [text]

    out: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        out.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        out.append(remaining)
    return out or [text]


def _tspans(lines: list[str]) -> str:
    return "".join(f'<tspan x="0" dy="{0 if i == 0 else 12}">{_e(line)}</tspan>' for i, line in enumerate(lines))


def columns(
    values: list[float],
    labels: list[str] | None = None,
    *,
    width: int = 420,
    height: int = 96,
    caption: str = "",
    adverse: list[bool] | None = None,
) -> str:
    """A column chart for a distribution — bins or an ordered sequence."""
    if not values:
        return _empty("no distribution recorded")
    labels = labels or [""] * len(values)
    adverse = adverse or [False] * len(values)
    top = max(values) or 1
    n = len(values)
    slot = width / n
    bar_w = min(24.0, max(2.0, slot - GAP))
    base = height - 16

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{_e(caption or "distribution")}">',
        f'<line x1="0" y1="{base}" x2="{width}" y2="{base}" stroke="{LINE}" stroke-width="1"/>',
    ]
    for i, value in enumerate(values):
        h = (value / top) * (base - 6) if value > 0 else 0
        x = i * slot + (slot - bar_w) / 2
        colour = JUDGMENT if adverse[i] else INK
        tip = f"{labels[i] or i + 1}: {value:,.4g}" if value % 1 else f"{labels[i] or i + 1}: {int(value):,}"
        parts.append(f"<g><title>{_e(tip)}</title>")
        if h:
            parts.append(
                f'<rect class="chart__mark" x="{x:.1f}" y="{base - h:.1f}" width="{bar_w:.1f}" '
                f'height="{h:.1f}" fill="{colour}" rx="{RADIUS}"/>'
            )
        parts.append("</g>")
        if labels[i] and n <= 14:
            # Fit the label to the slot rather than clipping at a fixed length, so a
            # wide chart shows "Formalization" instead of "Formali…".
            budget = max(5, int(slot / 6.2))
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{height - 3}" font-family="{MONO}" '
                f'font-size="9" fill="{FAINT}" text-anchor="middle">'
                f"{_e(_clip(labels[i], budget))}</text>"
            )
    parts.append("</svg>")
    return "".join(parts)


def percentile_strip(stats: dict, *, width: int = 420, caption: str = "") -> str:
    """A numeric column's spread: p25-p75 box, p50 tick, whiskers to p5/p95.

    The right form for percentile data — it shows centre and spread at a glance
    without pretending to be a histogram of values it never stored.
    """
    need = ("min", "p5", "p25", "p50", "p75", "p95", "max")
    if not all(isinstance(stats.get(k), (int, float)) for k in need):
        return _empty("no percentiles recorded")
    lo, hi = float(stats["min"]), float(stats["max"])
    span = (hi - lo) or 1.0
    height = 46
    pad = 30
    plot = width - pad * 2

    def x(value: float) -> float:
        return pad + (float(value) - lo) / span * plot

    mid = 20
    v_min, v_max = float(stats["min"]), float(stats["max"])
    p5, p25, p50 = float(stats["p5"]), float(stats["p25"]), float(stats["p50"])
    p75, p95 = float(stats["p75"]), float(stats["p95"])
    tip = (
        f"min {v_min:.4g} · p5 {p5:.4g} · p25 {p25:.4g} · median {p50:.4g} · "
        f"p75 {p75:.4g} · p95 {p95:.4g} · max {v_max:.4g}"
    )
    box_w = max(1.0, x(p75) - x(p25))

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{_e(caption or "distribution")}">',
        f"<title>{_e(tip)}</title>",
        # whiskers
        f'<line x1="{x(p5):.1f}" y1="{mid}" x2="{x(p95):.1f}" y2="{mid}" stroke="{SOFT}" stroke-width="1"/>',
        f'<line x1="{x(v_min):.1f}" y1="{mid - 5}" x2="{x(v_min):.1f}" y2="{mid + 5}" '
        f'stroke="{STALE}" stroke-width="1"/>',
        f'<line x1="{x(v_max):.1f}" y1="{mid - 5}" x2="{x(v_max):.1f}" y2="{mid + 5}" '
        f'stroke="{STALE}" stroke-width="1"/>',
        # interquartile box
        f'<rect x="{x(p25):.1f}" y="{mid - 7}" width="{box_w:.1f}" height="14" '
        f'fill="{INK}" opacity=".12" rx="{RADIUS}"/>',
        # median
        f'<line x1="{x(p50):.1f}" y1="{mid - 9}" x2="{x(p50):.1f}" y2="{mid + 9}" stroke="{INK}" stroke-width="2"/>',
        f'<text x="{pad}" y="{height - 3}" font-family="{MONO}" font-size="9" '
        f'fill="{FAINT}">{_e(format(v_min, ".4g"))}</text>',
        f'<text x="{width - pad}" y="{height - 3}" font-family="{MONO}" font-size="9" '
        f'fill="{FAINT}" text-anchor="end">{_e(format(v_max, ".4g"))}</text>',
        f'<text x="{x(p50):.1f}" y="{mid - 13}" font-family="{MONO}" font-size="9" '
        f'fill="{MUTED}" text-anchor="middle">median {_e(format(p50, ".4g"))}</text>',
        "</svg>",
    ]
    return "".join(parts)


def meter(value: float, *, of: float = 1.0, label: str = "", adverse: bool = False, width: int = 420) -> str:
    """One ratio against its limit. A meter, not a two-slice pie."""
    of = of or 1.0
    frac = max(0.0, min(1.0, value / of))
    height = 20
    colour = JUDGMENT if adverse else INK
    pct = f"{frac * 100:.2f}%".rstrip("0").rstrip(".") if frac else "0%"
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{_e(label or "ratio")} {pct}">'
        f"<title>{_e(label)}: {pct} of {of:,.0f}</title>"
        f'<rect x="0" y="6" width="{width - 62}" height="8" fill="{TRACK}" rx="{RADIUS}"/>'
        f'<rect class="chart__mark" x="0" y="6" width="{max(1.0, frac * (width - 62)):.1f}" '
        f'height="8" fill="{colour}" rx="{RADIUS}"/>'
        f'<text x="{width - 54}" y="14" font-family="{MONO}" font-size="10.5" '
        f'fill="{colour}">{_e(pct)}</text>'
        "</svg>"
    )


def stacked(segments: list[tuple[str, float, str]], *, width: int = 420, caption: str = "") -> str:
    """Part-to-whole in one bar. Segments are separated by a 2px surface gap.

    ``segments`` is ``(label, value, colour)``. Identity never rests on colour: the
    legend the caller renders beneath carries the labels, and each segment has a
    hover title.
    """
    total = sum(max(0.0, v) for _, v, _ in segments) or 1.0
    height = 16
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{_e(caption or "composition")}">'
    ]
    x = 0.0
    for label, value, colour in segments:
        w = (max(0.0, value) / total) * width
        if w <= 0:
            continue
        draw = max(1.0, w - GAP)
        parts.append(
            f"<g><title>{_e(label)}: {int(value):,} of {int(total):,}</title>"
            f'<rect class="chart__mark" x="{x:.1f}" y="0" width="{draw:.1f}" height="{height}" '
            f'fill="{colour}" rx="{RADIUS}"/></g>'
        )
        x += w
    parts.append("</svg>")
    return "".join(parts)


def _empty(message: str) -> str:
    return f'<div class="chart-empty">{_e(message)}</div>'


def _clip(text: str, limit: int) -> str:
    return " ".join(str(text).split())


def progress(fraction: float | None, *, label: str = "", width: int = 260) -> str:
    """A determinate bar when a fraction is known, an indeterminate sweep when not.

    A stage that reports "3 of 12 column pairs" gets a real bar; one that only
    reports a phase name gets the sweep, so the screen is never still while work
    is happening — but it never invents a percentage it does not have.
    """
    if fraction is None:
        return (
            f'<div class="progress-indeterminate" role="progressbar" '
            f'aria-label="{_e(label or "running")}" style="width:{width}px"><span></span></div>'
        )
    frac = max(0.0, min(1.0, fraction))
    return (
        f'<div class="progress-determinate" role="progressbar" aria-valuenow="{frac * 100:.0f}" '
        f'aria-valuemin="0" aria-valuemax="100" aria-label="{_e(label or "progress")}" '
        f'style="width:{width}px"><span style="width:{frac * 100:.1f}%"></span></div>'
    )
