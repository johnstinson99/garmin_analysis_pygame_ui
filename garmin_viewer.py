#!/usr/bin/env python3
"""
Garmin Stats Viewer - interactive pygame graphs
===============================================

Reads the activities downloaded by garmin_analyser.py (data/activities.json)
and shows them as interactive charts.

    python garmin_viewer.py                     your data (run `garmin_analyser.py sync` first)
    python garmin_viewer.py --compare           everyone with data, one colour per person
    python garmin_viewer.py --compare me alice  just those people

Mouse
  hover ............ see the value / activity under the cursor
  click a point .... pin the activity's full details
  wheel ............ zoom in/out around the cursor
  drag ............. pan through time
  double-click ..... reset zoom

Keys
  Up / Down ........ previous / next sport
  Left / Right ..... previous / next chart
  1 2 3 4 5 ........ range 3M / 6M / 1Y / 2Y / All
  click legend ..... show / hide a sport (or a person in --compare mode)
  A ................ show everything again
  S ................ save a screenshot (PNG)
  Esc / Q .......... quit
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import pygame
except ImportError:
    sys.exit("pygame is not installed. Run:  pip install pygame")

import garmin_analyser as ga

# --------------------------------------------------------------------------- #
# Look and feel
# --------------------------------------------------------------------------- #
BG = (250, 251, 252)
PANEL = (255, 255, 255)
SIDEBAR = (241, 244, 248)
INK = (31, 41, 51)
MUTED = (123, 135, 148)
GRID = (228, 231, 235)
BORDER = (210, 215, 222)
BLUE = (37, 99, 235)
ORANGE = (249, 115, 22)
GREY = (148, 163, 184)
GREEN = (21, 128, 61)
RED = (185, 28, 28)
HILITE = (219, 234, 254)

SIDEBAR_W = 210
TOP_H = 118
BOTTOM_H = 86
PAD = 16
RANGES = [("3M", 91), ("6M", 182), ("1Y", 365), ("2Y", 730), ("All", None)]
EPOCH = pd.Timestamp("1970-01-01")


def to_days(ts) -> np.ndarray:
    """Timestamps -> float days since 1970 (the x unit for every chart)."""
    s = pd.to_datetime(pd.Series(ts))
    return ((s - EPOCH) / pd.Timedelta(days=1)).to_numpy(dtype=float)


def from_days(d: float) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(days=float(d))


# --------------------------------------------------------------------------- #
# Chart model
# --------------------------------------------------------------------------- #
@dataclass
class Layer:
    kind: str                      # "points" | "line" | "bars" | "band"
    x: np.ndarray
    y: np.ndarray
    color: tuple
    label: str = ""
    rows: np.ndarray | None = None  # frame row index per point (for tooltips)
    y2: np.ndarray | None = None    # upper edge for bands
    width: float = 7.0              # bar width in days
    size: int = 3
    group: str | None = None        # sport this layer belongs to (legend click shows/hides it)
    stack: np.ndarray | None = None  # stacked bars: one column per sport
    colors: list | None = None      # stacked bars: colour per column
    labels: list | None = None      # stacked bars: sport per column
    panel: int = 0                  # which stacked panel (compare mode: one per person)


@dataclass
class Chart:
    title: str
    layers: list[Layer]
    fmt: callable = lambda v: f"{v:.1f}"
    unit: str = ""
    invert: bool = False           # pace: faster (smaller) at the top
    zero_base: bool = False        # bars start at zero
    note: str = ""
    frame: pd.DataFrame | None = field(default=None, repr=False)
    multi: bool = False            # coloured by sport, with a clickable legend
    panels: list | None = None     # panel names (compare mode: one per person, same axes)


TAB_LABELS = {
    "Fitness & fatigue": "Fitness", "Fitness & fatigue by person": "Fitness", "Weekly training time - all sports": "Time / week",
    "Weekly distance - all sports": "Distance / week", "Weekly distance": "Distance / week",
    "Weekly training time": "Time / week", "Pace (faster = higher)": "Pace", "Average speed": "Speed",
    "Distance per activity": "Distance", "Aerobic efficiency (higher is better)": "Efficiency",
    "Session length": "Duration", "Average heart rate": "Heart rate",
    "Training load per activity": "Load", "Power": "Power", "VO2 max estimate": "VO2 max",
    "Weekly time by sport": "Time / week", "Weekly distance by sport": "Distance / week",
    "Duration - every activity": "Duration", "Distance - every activity": "Distance",
    "Heart rate - every activity": "Heart rate", "Training load - every activity": "Load",
    "Efficiency - every activity": "Efficiency",
}


# Colour per sport for the multi-sport charts (colour-blind-friendly, distinct hues)
_HEX = lambda h: tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))  # noqa: E731
SPORT_COLOURS = {k: _HEX(v) for k, v in ga.SPORT_COLOURS.items()}
FALLBACK_COLOURS = [(220, 38, 38), (202, 138, 4), (79, 70, 229), (5, 150, 105), (190, 24, 93), (71, 85, 105)]
OTHER = "Other"
MAX_GROUPS = 8


def sport_groups(df: pd.DataFrame) -> tuple[pd.Series, list[str], dict]:
    """Sport label per activity (small sports merged into 'Other'), ordered groups, colour map."""
    counts = df["sport"].value_counts()
    keep = list(counts.index[: MAX_GROUPS - 1]) if len(counts) > MAX_GROUPS else list(counts.index)
    group = df["sport"].where(df["sport"].isin(keep), OTHER)
    order = keep + ([OTHER] if (group == OTHER).any() else [])
    colours, spare = {}, iter(FALLBACK_COLOURS * 3)
    for g in order:
        colours[g] = GREY if g == OTHER else SPORT_COLOURS.get(g) or next(spare)
    return group, order, colours


def multi_point_chart(df, col, title, fmt, unit="", where=None, note="") -> Chart | None:
    group, order, colours = sport_groups(df)
    d = df.assign(_g=group).dropna(subset=[col])
    if where is not None:
        d = d[where(d)]
    if len(d) < 3:
        return None
    layers = []
    for g in order:  # most frequent first, so smaller sports are drawn on top
        gd = d[d["_g"] == g]
        if len(gd):
            layers.append(Layer("points", to_days(gd["date"]), gd[col].to_numpy(float), colours[g], g,
                                rows=gd.index.to_numpy(), group=g))
    return Chart(title, layers, fmt, unit, note=note or "Click a sport in the legend to show or hide it",
                 frame=df, multi=True)


def multi_weekly_chart(df, col, title, unit, fmt) -> Chart | None:
    group, order, colours = sport_groups(df)
    d = df.assign(_g=group)
    w = d.pivot_table(index="date", columns="_g", values=col, aggfunc="sum")
    w = w.resample("W-MON", label="left", closed="left").sum()
    cols = [g for g in order if g in w.columns and w[g].sum() > 0]
    if not cols:
        return None
    w = w[cols].fillna(0)
    x = to_days(w.index) + 3.5
    return Chart(title, [Layer("stack", x, w.sum(axis=1).to_numpy(float), GREY, "", width=6.0,
                               stack=w.to_numpy(float), colors=[colours[g] for g in cols], labels=cols)],
                 fmt, unit, zero_base=True, note="Click a sport in the legend to show or hide it",
                 frame=df, multi=True)


def tab_label(title: str) -> str:
    if title in TAB_LABELS:
        return TAB_LABELS[title]
    t = title.split(" (")[0].replace(" by person", "")
    return {"Weekly distance": "Distance / week", "Weekly time": "Time / week", "Heart rate": "Heart rate",
            "Training load": "Load", "Session length": "Duration", "Fitness": "Fitness"}.get(t, t)


def fmt_hours(h: float) -> str:
    return f"{h:,.0f} h" if h >= 100 else ga.fmt_dur(h)


def rolling(sd: pd.DataFrame, col: str, days: int = 90) -> tuple[np.ndarray, np.ndarray]:
    d = sd.dropna(subset=[col])
    if len(d) < 3:
        return np.array([]), np.array([])
    r = d.set_index("date")[col].rolling(f"{days}D", min_periods=3).median().dropna()
    return to_days(r.index), r.to_numpy(dtype=float)


def point_chart(sd, col, title, fmt, unit="", invert=False, note="", color=GREY) -> Chart | None:
    d = sd.dropna(subset=[col])
    if len(d) < 3:
        return None
    rx, ry = rolling(sd, col)
    layers = [Layer("points", to_days(d["date"]), d[col].to_numpy(float), color,
                    "each activity", rows=d.index.to_numpy())]
    if len(rx):
        layers.append(Layer("line", rx, ry, BLUE, "90-day rolling median", size=3))
    return Chart(title, layers, fmt, unit, invert=invert, note=note, frame=sd)


def weekly_chart(sd, col, title, unit, fmt) -> Chart:
    w = sd.set_index("date")[col].resample("W-MON", label="left", closed="left").sum()
    avg = w.rolling(4, min_periods=1).mean()
    x = to_days(w.index) + 3.5  # centre the bar on its week
    return Chart(title, [
        Layer("bars", x, w.to_numpy(float), GREY, "week", width=6.0),
        Layer("line", x, avg.to_numpy(float), ORANGE, "4-week average", size=2),
    ], fmt, unit, zero_base=True, frame=sd)


def build_charts(df: pd.DataFrame, sport: str) -> list[Chart]:
    """All charts available for one sport (or 'All sports')."""
    charts: list[Chart] = []
    if sport == "All sports":
        tl = ga.training_load(df, df["date"].max())
        x = to_days(tl["chronic"].index)
        c, a = tl["chronic"].to_numpy(float), tl["acute"].to_numpy(float)
        charts.append(Chart("Fitness & fatigue", [
            Layer("band", x, c * 0.8, BLUE, "productive band (0.8-1.3x)", y2=c * 1.3),
            Layer("line", x, c, BLUE, "Fitness (42-day)", size=3),
            Layer("line", x, a, ORANGE, "Fatigue (7-day)", size=2),
        ], lambda v: f"{v:.0f}", "load", zero_base=True,
            note=f"Load ratio now {tl['ratio']:.2f} - {tl['zone']}", frame=df))
        charts.append(multi_weekly_chart(df, "hours", "Weekly time by sport", "h", ga.fmt_dur))
        charts.append(multi_weekly_chart(df, "km", "Weekly distance by sport", "km", lambda v: f"{v:.1f} km"))
        charts.append(multi_point_chart(df, "hours", "Duration - every activity", ga.fmt_dur, "h"))
        charts.append(multi_point_chart(df, "km", "Distance - every activity", lambda v: f"{v:.2f} km", "km",
                                        where=lambda d: d["km"] > 0.1))
        charts.append(multi_point_chart(df, "average_heartrate", "Heart rate - every activity",
                                        lambda v: f"{v:.0f} bpm", "bpm"))
        charts.append(multi_point_chart(df, "training_load", "Training load - every activity",
                                        lambda v: f"{v:.0f}", "load"))
        charts.append(multi_point_chart(df, "m_per_beat", "Efficiency - every activity",
                                        lambda v: f"{v:.2f} m/beat", "m/beat", where=lambda d: d["km"] > 0.5))
        return [c for c in charts if c is not None]

    sd = df[df["sport"] == sport]
    is_pace = sport in ga.PACE_SPORTS
    if ga.has_distance(sd):
        charts.append(weekly_chart(sd, "km", "Weekly distance", "km", lambda v: f"{v:.1f} km"))
        if is_pace:
            charts.append(point_chart(sd, "pace", "Pace (faster = higher)", ga.fmt_pace, "min/km", invert=True))
        else:
            charts.append(point_chart(sd, "kmh", "Average speed", lambda v: f"{v:.1f} km/h", "km/h"))
        charts.append(point_chart(sd, "km", "Distance per activity", lambda v: f"{v:.2f} km", "km"))
        charts.append(point_chart(sd, "m_per_beat", "Aerobic efficiency (higher is better)",
                                  lambda v: f"{v:.2f} m/beat", "m/beat",
                                  note="Metres covered per heartbeat - rises as aerobic fitness improves"))
    else:
        charts.append(weekly_chart(sd, "hours", "Weekly training time", "h", ga.fmt_dur))
        charts.append(point_chart(sd, "hours", "Session length", ga.fmt_dur, "h"))
    charts.append(point_chart(sd, "average_heartrate", "Average heart rate", lambda v: f"{v:.0f} bpm", "bpm"))
    charts.append(point_chart(sd, "training_load", "Training load per activity", lambda v: f"{v:.0f}", "load"))
    if sd["weighted_average_watts"].notna().sum() >= 5:
        charts.append(point_chart(sd, "weighted_average_watts", "Power", lambda v: f"{v:.0f} W", "W"))
    if sport in ga.VO2_SPORTS and sd["vo2max"].notna().sum() >= 5:
        charts.append(point_chart(sd, "vo2max", "VO2 max estimate", lambda v: f"{v:.1f}", "ml/kg/min"))
    return [c for c in charts if c is not None]


# --------------------------------------------------------------------------- #
# Compare mode: one colour per person
# --------------------------------------------------------------------------- #
def hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def darker(c: tuple, f: float = 0.35) -> tuple:
    return tuple(int(v * (1 - f)) for v in c)


def panel_stack_chart(df, people, col, title, unit, fmt) -> Chart | None:
    """Weekly bars stacked by sport, one panel per person, same scale for everyone."""
    group, order, colours = sport_groups(df)
    d = df.assign(_g=group)
    span = pd.date_range(d["date"].min().normalize() - pd.Timedelta(days=7), d["date"].max().normalize(),
                         freq="W-MON")
    cols = [g for g in order if d.loc[d["_g"] == g, col].sum() > 0]
    if not cols:
        return None
    x = to_days(span) + 3.5
    layers = []
    for i, p in enumerate(people):
        pdf = d[d["person"] == p]
        w = pdf.pivot_table(index="date", columns="_g", values=col, aggfunc="sum")
        w = w.resample("W-MON", label="left", closed="left").sum() if len(w) else w
        w = w.reindex(index=span, columns=cols).fillna(0)
        layers.append(Layer("stack", x, w.sum(axis=1).to_numpy(float), GREY, "", width=6.0, panel=i,
                            stack=w.to_numpy(float), colors=[colours[g] for g in cols], labels=cols))
    return Chart(title, layers, fmt, unit, zero_base=True, frame=df, multi=True, panels=list(people),
                 note="Same scale for everyone · click a sport in the legend to show or hide it")


def panel_point_chart(df, people, col, title, fmt, unit="", invert=False, where=None,
                      median=True) -> Chart | None:
    """Every activity as a dot in its sport's colour, one panel per person; optional 90-day median."""
    group, order, colours = sport_groups(df)
    d = df.assign(_g=group).dropna(subset=[col])
    if where is not None:
        d = d[where(d)]
    if len(d) < 3:
        return None
    layers = []
    for i, p in enumerate(people):
        pdf = d[d["person"] == p]
        for g in order:
            gd = pdf[pdf["_g"] == g]
            if len(gd):
                layers.append(Layer("points", to_days(gd["date"]), gd[col].to_numpy(float), colours[g], g,
                                    rows=gd.index.to_numpy(), group=g, panel=i, size=3))
        if median:
            for g in order:
                rx, ry = rolling(pdf[pdf["_g"] == g], col)
                if len(rx):
                    layers.append(Layer("line", rx, ry, darker(colours[g]), f"{g} 90-day median", size=3,
                                        group=g, panel=i))
    note = "Same scale for everyone" + (" · line = 90-day rolling median" if median else "") + \
        " · click a sport in the legend to show or hide it"
    return Chart(title, layers, fmt, unit, invert=invert, frame=df, multi=True, panels=list(people), note=note)


def panel_fitness_chart(df, people) -> Chart:
    now = df["date"].max()
    layers, ratios = [], []
    for i, p in enumerate(people):
        tl = ga.training_load(df[df["person"] == p], now)
        x = to_days(tl["chronic"].index)
        c, a = tl["chronic"].to_numpy(float), tl["acute"].to_numpy(float)
        layers += [Layer("band", x, c * 0.8, BLUE, "productive band (0.8-1.3x)" if i == 0 else "", y2=c * 1.3, panel=i),
                   Layer("line", x, c, BLUE, "Fitness (42-day)" if i == 0 else "", size=3, panel=i),
                   Layer("line", x, a, ORANGE, "Fatigue (7-day)" if i == 0 else "", size=2, panel=i)]
        ratios.append(f"{p} {tl['ratio']:.2f}")
    return Chart("Fitness & fatigue by person", layers, lambda v: f"{v:.0f}", "load", zero_base=True,
                 frame=df, panels=list(people),
                 note="Load ratio now: " + " · ".join(ratios) + "  (relative to each person's own HR zones)")


def build_compare_charts(df: pd.DataFrame, sport: str, people: list[str]) -> list[Chart]:
    if sport == "All sports":
        charts = [panel_stack_chart(df, people, "hours", "Weekly time by sport", "h", ga.fmt_dur),
                  panel_stack_chart(df, people, "km", "Weekly distance by sport", "km", lambda v: f"{v:.1f} km"),
                  panel_fitness_chart(df, people),
                  panel_point_chart(df, people, "hours", "Duration - every activity", ga.fmt_dur, "h", median=False),
                  panel_point_chart(df, people, "average_heartrate", "Heart rate - every activity",
                                    lambda v: f"{v:.0f} bpm", "bpm", median=False),
                  panel_point_chart(df, people, "training_load", "Training load - every activity",
                                    lambda v: f"{v:.0f}", "load", median=False)]
        return [c for c in charts if c is not None]
    sd = df[df["sport"] == sport]
    charts = []
    if ga.has_distance(sd):
        charts.append(panel_stack_chart(sd, people, "km", "Weekly distance", "km", lambda v: f"{v:.1f} km"))
        if sport in ga.PACE_SPORTS:
            charts.append(panel_point_chart(sd, people, "pace", "Pace (faster = higher)", ga.fmt_pace, "min/km",
                                            invert=True))
        else:
            charts.append(panel_point_chart(sd, people, "kmh", "Average speed", lambda v: f"{v:.1f} km/h", "km/h"))
        charts.append(panel_point_chart(sd, people, "km", "Distance per activity", lambda v: f"{v:.2f} km", "km"))
        charts.append(panel_point_chart(sd, people, "m_per_beat", "Aerobic efficiency (higher is better)",
                                        lambda v: f"{v:.2f} m/beat", "m/beat"))
    else:
        charts.append(panel_stack_chart(sd, people, "hours", "Weekly training time", "h", ga.fmt_dur))
        charts.append(panel_point_chart(sd, people, "hours", "Session length", ga.fmt_dur, "h"))
    charts.append(panel_point_chart(sd, people, "average_heartrate", "Average heart rate",
                                    lambda v: f"{v:.0f} bpm", "bpm"))
    charts.append(panel_point_chart(sd, people, "training_load", "Training load per activity",
                                    lambda v: f"{v:.0f}", "load"))
    if sport in ga.VO2_SPORTS and sd["vo2max"].notna().sum() >= 5:
        charts.append(panel_point_chart(sd, people, "vo2max", "VO2 max estimate", lambda v: f"{v:.1f}",
                                        "ml/kg/min"))
    return [c for c in charts if c is not None]


# --------------------------------------------------------------------------- #
# Axis helpers
# --------------------------------------------------------------------------- #
def nice_ticks(lo: float, hi: float, n: int = 6) -> list[float]:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return []
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
    start = np.ceil(lo / step) * step
    return [round(v, 10) for v in np.arange(start, hi + step * 0.001, step)]


def date_ticks(x0: float, x1: float) -> tuple[list[float], str]:
    for freq, fmt in (("W-MON", "%d %b"), ("2W-MON", "%d %b"), ("MS", "%b %y"), ("2MS", "%b %y"),
                      ("3MS", "%b %y"), ("6MS", "%b %y"), ("YS", "%Y")):
        ticks = pd.date_range(from_days(x0), from_days(x1), freq=freq)
        if len(ticks) <= 10:
            return list(to_days(ticks)), fmt
    return list(to_days(pd.date_range(from_days(x0), from_days(x1), freq="YS"))), "%Y"


# --------------------------------------------------------------------------- #
# Viewer
# --------------------------------------------------------------------------- #
class Viewer:
    def __init__(self, df: pd.DataFrame, people: list[str] | None = None):
        pygame.init()
        pygame.display.set_caption("Garmin Stats Viewer")
        self.screen = pygame.display.set_mode((1280, 780), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        f = "segoeui,helveticaneue,arial,dejavusans"
        self.f_small = pygame.font.SysFont(f, 13)
        self.f_med = pygame.font.SysFont(f, 15)
        self.f_bold = pygame.font.SysFont(f, 15, bold=True)
        self.f_title = pygame.font.SysFont(f, 20, bold=True)
        self.f_big = pygame.font.SysFont(f, 22, bold=True)

        self.df = df
        counts = df["sport"].value_counts()
        self.sports = ["All sports"] + [s for s in counts.index if counts[s] >= 3]
        self.counts = counts
        self.people = people  # compare mode when set
        self.pcolours = {}  # compare mode colours by sport; people get their own panels
        self.sport_i = 1 if len(self.sports) > 1 else 0
        self.chart_i = 0
        self.range_i = 2
        self.cache: dict[str, list[Chart]] = {}
        self.hover = None        # (screen_pos, lines, highlight_xy)
        self.pinned = None       # frame row index of a clicked activity
        self.hidden: set[str] = set()  # sports switched off in the multi-sport legend
        self.dragging = False
        self.drag_moved = 0
        self.last_click = 0.0
        self.buttons: list[tuple[pygame.Rect, str, object]] = []
        self.toast = ("", 0.0)
        self.x0 = self.x1 = 0.0
        self.set_range(self.range_i)

    # -- state -------------------------------------------------------------- #
    @property
    def sport(self) -> str:
        return self.sports[self.sport_i]

    @property
    def charts(self) -> list[Chart]:
        if self.sport not in self.cache:
            self.cache[self.sport] = (build_compare_charts(self.df, self.sport, self.people) if self.people
                                      else build_charts(self.df, self.sport))
        return self.cache[self.sport]

    @property
    def chart(self) -> Chart:
        self.chart_i %= max(1, len(self.charts))
        return self.charts[self.chart_i]

    def data_extent(self) -> tuple[float, float]:
        xs = np.concatenate([l.x for l in self.chart.layers if len(l.x)])
        return float(xs.min()), float(xs.max())

    def set_range(self, i: int) -> None:
        self.range_i = i
        lo, hi = self.data_extent()
        days = RANGES[i][1]
        self.x1 = hi + 4
        self.x0 = lo - 4 if days is None else max(lo - 4, self.x1 - days)

    def select(self, sport_i=None, chart_i=None) -> None:
        if sport_i is not None:
            self.sport_i = sport_i % len(self.sports)
            self.chart_i = 0
            self.pinned = None
        if chart_i is not None:
            self.chart_i = chart_i % len(self.charts)
        self.set_range(self.range_i)

    # -- geometry ----------------------------------------------------------- #
    def plot_rect(self) -> pygame.Rect:
        w, h = self.screen.get_size()
        left = SIDEBAR_W + PAD + 64
        top = TOP_H + 44
        return pygame.Rect(left, top, max(100, w - left - PAD - 8), max(100, h - top - BOTTOM_H - 56))

    def shown(self, l: Layer) -> bool:
        return l.group is None or l.group not in self.hidden

    def stack_cols(self, l: Layer) -> list[int]:
        return [j for j, g in enumerate(l.labels) if g not in self.hidden]

    def layer_y(self, l: Layer) -> np.ndarray:
        """y values as drawn (stacked bars: total of the visible sports)."""
        if l.kind == "stack":
            cols = self.stack_cols(l)
            return l.stack[:, cols].sum(axis=1) if cols else np.zeros(len(l.x))
        return l.y

    def y_range(self) -> tuple[float, float]:
        ys = []
        for l in self.chart.layers:
            if not self.shown(l):
                continue
            m = (l.x >= self.x0) & (l.x <= self.x1)
            ys.append(self.layer_y(l)[m])
            if l.y2 is not None:
                ys.append(l.y2[m])
        ys = np.concatenate(ys) if ys else np.array([])
        ys = ys[np.isfinite(ys)]
        if not len(ys):
            return 0.0, 1.0
        if len(ys) > 20 and any(l.kind == "points" for l in self.chart.layers):
            lo, hi = np.percentile(ys, [1, 99])  # ignore extreme outliers
        else:
            lo, hi = ys.min(), ys.max()
        if self.chart.zero_base:
            lo = 0.0
        pad = (hi - lo) * 0.08 or max(abs(hi) * 0.1, 1)
        return lo - (0 if self.chart.zero_base else pad), hi + pad

    def sx(self, x, r: pygame.Rect):
        return r.left + (np.asarray(x) - self.x0) / (self.x1 - self.x0) * r.width

    def sy(self, y, r: pygame.Rect, lo, hi):
        t = (np.asarray(y) - lo) / (hi - lo)
        if self.chart.invert:
            t = 1 - t
        return r.bottom - t * r.height

    # -- text helpers ------------------------------------------------------- #
    def text(self, s, pos, font=None, color=INK, anchor="topleft"):
        surf = (font or self.f_med).render(str(s), True, color)
        rect = surf.get_rect(**{anchor: pos})
        self.screen.blit(surf, rect)
        return rect

    def button(self, rect, label, action, active=False, font=None):
        mouse = pygame.mouse.get_pos()
        bg = BLUE if active else (HILITE if rect.collidepoint(mouse) else PANEL)
        pygame.draw.rect(self.screen, bg, rect, border_radius=6)
        pygame.draw.rect(self.screen, BLUE if active else BORDER, rect, 1, border_radius=6)
        self.text(label, rect.center, font or self.f_med, PANEL if active else INK, "center")
        self.buttons.append((rect, label, action))

    # -- drawing ------------------------------------------------------------ #
    def draw(self) -> None:
        self.buttons = []
        self.screen.fill(BG)
        self.draw_sidebar()
        self.draw_header()
        self.draw_plot()
        self.draw_bottom()
        if self.hover:
            self.draw_tooltip(*self.hover[:2])
        msg, until = self.toast
        if msg and time.time() < until:
            w, _ = self.screen.get_size()
            r = self.text(msg, (w // 2, 14), self.f_bold, PANEL, "midtop").inflate(24, 10)
            pygame.draw.rect(self.screen, INK, r, border_radius=8)
            self.text(msg, r.center, self.f_bold, PANEL, "center")
        pygame.display.flip()

    def draw_sidebar(self) -> None:
        _, h = self.screen.get_size()
        pygame.draw.rect(self.screen, SIDEBAR, (0, 0, SIDEBAR_W, h))
        self.text("Garmin Stats", (PAD, 16), self.f_big)
        sub = f"Comparing {len(self.people)} people" if self.people else f"{len(self.df)} activities"
        self.text(sub, (PAD, 46), self.f_small, MUTED)
        y = 78
        for i, s in enumerate(self.sports):
            n = len(self.df) if s == "All sports" else int(self.counts[s])
            r = pygame.Rect(PAD - 6, y, SIDEBAR_W - 2 * PAD + 12, 30)
            active = i == self.sport_i
            if active or r.collidepoint(pygame.mouse.get_pos()):
                pygame.draw.rect(self.screen, BLUE if active else HILITE, r, border_radius=6)
            col = PANEL if active else INK
            self.text(s, (r.left + 10, r.centery), self.f_bold if active else self.f_med, col, "midleft")
            self.text(str(n), (r.right - 10, r.centery), self.f_small, PANEL if active else MUTED, "midright")
            self.buttons.append((r, s, ("sport", i)))
            y += 34
            if y > h - 180:
                break
        tips = ["wheel: zoom   drag: pan", "click point: details", "Left/Right: chart",
                "Up/Down: sport",
                "1-5 range   S screenshot",
                "legend click: hide/show", "A: show all"]
        for j, t in enumerate(tips):
            self.text(t, (PAD, h - 20 - (len(tips) - j) * 19), self.f_small, MUTED)

    def visible_stats(self) -> list[tuple[str, str, str]]:
        """Stats for the visible window, with change vs the previous window of equal length."""
        df = self.df if self.sport == "All sports" else self.df[self.df["sport"] == self.sport]
        if self.hidden and (self.people or self.sport == "All sports"):
            group, _, _ = sport_groups(self.df)
            df = df[~group.loc[df.index].isin(self.hidden)]  # tiles follow the legend
        d = to_days(df["date"])
        span = self.x1 - self.x0
        cur = df[(d >= self.x0) & (d <= self.x1)]
        prev = df[(d >= self.x0 - span) & (d < self.x0)]

        def chg(a, b):
            if not b:
                return ""
            return f"{(a - b) / b * 100:+.0f}%"

        if self.people:  # one tile per person: their volume in the visible window
            dist = self.sport == "All sports" or ga.has_distance(df)
            out = []
            for p in self.people:
                c, pv = cur[cur["person"] == p], prev[prev["person"] == p]
                if dist and c["km"].sum() > 0:
                    out.append((p, f"{c['km'].sum():.0f} km", chg(c["km"].sum(), pv["km"].sum())))
                else:
                    out.append((p, fmt_hours(c["hours"].sum()), chg(c["hours"].sum(), pv["hours"].sum())))
            return out

        out = [("Activities", str(len(cur)), chg(len(cur), len(prev)))]
        if ga.has_distance(df) or self.sport == "All sports":
            out.append(("Distance", f"{cur['km'].sum():.0f} km", chg(cur["km"].sum(), prev["km"].sum())))
        out.append(("Time", fmt_hours(cur["hours"].sum()), chg(cur["hours"].sum(), prev["hours"].sum())))
        if self.sport != "All sports" and ga.has_distance(df) and cur["hours"].sum():
            spd = cur["km"].sum() / cur["hours"].sum()
            pspd = prev["km"].sum() / prev["hours"].sum() if prev["hours"].sum() else 0
            if self.sport in ga.PACE_SPORTS:
                out.append(("Avg pace", ga.fmt_pace(60 / spd), chg(pspd, spd) if pspd else ""))
            else:
                out.append(("Avg speed", f"{spd:.1f} km/h", chg(spd, pspd)))
        if cur["average_heartrate"].notna().any():
            out.append(("Avg HR", f"{cur['average_heartrate'].mean():.0f} bpm", ""))
        if cur["training_load"].notna().any():
            out.append(("Load", f"{cur['training_load'].sum():.0f}",
                        chg(cur["training_load"].sum(), prev["training_load"].sum())))
        return out

    def draw_header(self) -> None:
        w, _ = self.screen.get_size()
        x = SIDEBAR_W + PAD
        # stat tiles
        stats = self.visible_stats()
        tile_w = min(170, (w - x - PAD) // max(1, len(stats)) - 8)
        for i, (k, v, c) in enumerate(stats):
            r = pygame.Rect(x + i * (tile_w + 8), 12, tile_w, 60)
            pygame.draw.rect(self.screen, PANEL, r, border_radius=8)
            pygame.draw.rect(self.screen, BORDER, r, 1, border_radius=8)
            if k in self.pcolours:
                pygame.draw.rect(self.screen, self.pcolours[k], (r.left + 1, r.top + 1, r.width - 2, 4),
                                 border_radius=3)
            self.text(k.upper(), (r.left + 10, r.top + 8), self.f_small, self.pcolours.get(k, MUTED))
            self.text(v, (r.left + 10, r.top + 26), self.f_big)
            if c:
                good = c.startswith("+")
                self.text(c, (r.right - 8, r.top + 8), self.f_small, GREEN if good else RED, "topright")
        note = "Change vs the previous period of the same length"
        if self.people:
            note = ("Distance" if self.sport == "All sports" or ga.has_distance(
                self.df[self.df["sport"] == self.sport]) else "Training time") + \
                " in the period on screen · change vs the previous period of the same length"
            if self.hidden:
                note += "  ·  excluding " + ", ".join(sorted(self.hidden))
        elif self.sport == "All sports" and self.hidden:
            note += "  ·  excluding " + ", ".join(sorted(self.hidden))
        self.text(note, (x, 78), self.f_small, MUTED)
        # chart tabs
        avail = w - len(RANGES) * 52 - PAD - 16 - x
        labels = [tab_label(c.title) for c in self.charts]
        font, padx = self.f_med, 22
        if sum(font.size(t)[0] + padx + 6 for t in labels) > avail:
            font, padx = self.f_small, 14
        tx = x
        for i, label in enumerate(labels):
            tw = font.size(label)[0] + padx
            if tx + tw > x + avail:  # very narrow window: keyboard Left/Right still reaches the rest
                self.text("…", (tx + 4, TOP_H - 3), self.f_bold, MUTED, "midleft")
                break
            self.button(pygame.Rect(tx, TOP_H - 18, tw, 30), label, ("chart", i), i == self.chart_i, font)
            tx += tw + 6
        # range buttons
        rx = w - PAD - len(RANGES) * 52
        for i, (label, _) in enumerate(RANGES):
            self.button(pygame.Rect(rx + i * 52, TOP_H - 18, 46, 30), label, ("range", i), i == self.range_i)

    def panel_rects(self) -> list:
        """Plot area split into one panel per person (compare mode) - all share the same axes."""
        r = self.plot_rect()
        names = self.chart.panels or [""]
        if len(names) == 1:
            return [r]
        slot = r.height / len(names)
        return [pygame.Rect(r.left, r.top + i * slot + 20, r.width, max(20, slot - 30)) for i in range(len(names))]

    def panel_at(self, pos) -> int | None:
        for i, pr in enumerate(self.panel_rects()):
            if pr.inflate(0, 24).collidepoint(pos):
                return i
        return None

    def draw_plot(self) -> None:
        c = self.chart
        r = self.plot_rect()
        frame = r.inflate(72, 78).move(-28, 4)
        pygame.draw.rect(self.screen, PANEL, frame, border_radius=10)
        pygame.draw.rect(self.screen, BORDER, frame, 1, border_radius=10)
        self.text(c.title, (r.left, r.top - 30), self.f_title)
        # legend
        if c.multi:
            self.draw_sport_legend(c, r)
        lx = r.right
        for l in ([] if c.multi else reversed([l for l in c.layers if l.panel == 0])):
            if not l.label:
                continue
            lr = self.text(l.label, (lx, r.top - 22), self.f_small, MUTED, "topright")
            sw = pygame.Rect(lr.left - 18, lr.centery - 4, 12, 8)
            if l.kind == "points":
                pygame.draw.circle(self.screen, l.color, sw.center, 4)
            elif l.kind == "band":
                pygame.draw.rect(self.screen, (219, 230, 252), sw, border_radius=2)
            else:
                pygame.draw.rect(self.screen, l.color, sw, border_radius=2)
            lx = sw.left - 14

        lo, hi = self.y_range()  # shared by every panel, so heights compare directly
        rects = self.panel_rects()
        many = len(rects) > 1
        ticks, fmt = date_ticks(self.x0, self.x1)
        for i, pr in enumerate(rects):
            for v in nice_ticks(lo, hi, 3 if many else 6):
                y = float(self.sy(v, pr, lo, hi))
                if pr.top - 1 <= y <= pr.bottom + 1:
                    pygame.draw.line(self.screen, GRID, (pr.left, y), (pr.right, y))
                    label = c.fmt(v).replace("/km", "")
                    if c.unit and label.endswith(" " + c.unit):
                        label = label[: -len(c.unit) - 1]  # unit is already shown above the axis
                    self.text(label, (pr.left - 8, y), self.f_small, MUTED, "midright")
            pygame.draw.line(self.screen, BORDER, pr.bottomleft, pr.bottomright)
            last = i == len(rects) - 1
            for t in ticks:
                x = float(self.sx(t, pr))
                if pr.left <= x <= pr.right:
                    pygame.draw.line(self.screen, GRID, (x, pr.bottom), (x, pr.bottom + (5 if last else 3)))
                    if last:
                        self.text(from_days(t).strftime(fmt), (x, pr.bottom + 8), self.f_small, MUTED, "midtop")
            self.screen.set_clip(pr.inflate(4, 10))
            for l in c.layers:
                if l.panel == i and self.shown(l):
                    self.draw_layer(l, pr, lo, hi)
            if self.pinned is not None and self.pinned in c.frame.index:
                for l in c.layers:
                    if (l.panel == i and l.kind == "points" and self.shown(l) and l.rows is not None
                            and self.pinned in l.rows):
                        k = int(np.where(l.rows == self.pinned)[0][0])
                        p = (float(self.sx(l.x[k], pr)), float(self.sy(l.y[k], pr, lo, hi)))
                        pygame.draw.circle(self.screen, ORANGE, p, 8, 2)
            self.screen.set_clip(None)
            if many:
                name = c.panels[i]
                tr = self.text(name, (pr.left, pr.top - 19), self.f_bold)
                summ = self.panel_summary(i)
                if summ:
                    self.text(summ, (tr.right + 10, pr.top - 18), self.f_small, MUTED)
        if c.unit:
            self.text(c.unit, (r.left - 8, rects[0].top - 8), self.f_small, MUTED, "bottomright")
        if self.hover and self.hover[2]:
            hx, hy = self.hover[2]
            self.screen.set_clip(r.inflate(10, 10))
            for pr in rects:  # crosshair through every panel, so the same week lines up
                pygame.draw.line(self.screen, BORDER, (hx, pr.top), (hx, pr.bottom))
            if hy is not None:
                pygame.draw.circle(self.screen, ORANGE, (hx, hy), 6)
                pygame.draw.circle(self.screen, PANEL, (hx, hy), 6, 2)
            self.screen.set_clip(None)
        if c.note and not getattr(self, "_legend_at_bottom", False):
            self.text(c.note, (r.left, r.bottom + 28), self.f_small, MUTED)

    def panel_summary(self, i: int) -> str:
        """Total of the visible weeks for a stacked-bar panel, or activity count for a points panel."""
        c = self.chart
        total, count, has_stack = 0.0, 0, False
        for l in c.layers:
            if l.panel != i or not self.shown(l):
                continue
            m = (l.x >= self.x0) & (l.x <= self.x1)
            if l.kind == "stack":
                has_stack = True
                cols = self.stack_cols(l)
                total += float(l.stack[m][:, cols].sum()) if cols else 0.0
            elif l.kind == "points":
                count += int(m.sum())
        if has_stack:
            return f"{fmt_hours(total)} on screen" if c.unit == "h" else f"{total:,.0f} {c.unit} on screen"
        return f"{count} activities on screen" if count else ""

    def draw_sport_legend(self, c: Chart, r) -> None:
        """Clickable sport chips: top-right of the chart, or under it if they don't fit."""
        groups, seen = [], set()
        for l in c.layers:
            pairs = list(zip(l.labels, l.colors)) if l.kind == "stack" else (
                [(l.group, self.pcolours.get(l.group, l.color))] if l.group else [])
            for g, col in pairs:
                if g not in seen:
                    seen.add(g)
                    groups.append((g, col))
        order = {g: i for i, g in enumerate(sport_groups(self.df)[1])} if not self.pcolours else {}
        groups.sort(key=lambda gc: order.get(gc[0], 99))
        chips = [(g, col, self.f_small.size(g)[0] + 30) for g, col in groups]
        total = sum(w + 6 for *_, w in chips)
        title_end = r.left + self.f_title.size(c.title)[0] + 20
        at_bottom = r.right - total < title_end
        self._legend_at_bottom = at_bottom
        x = r.left if at_bottom else r.right - total
        y = r.bottom + 24 if at_bottom else r.top - 30
        for g, col, w in chips:
            if at_bottom and x + w > r.right:
                break
            off = g in self.hidden
            chip = pygame.Rect(x, y, w, 22)
            hover = chip.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, HILITE if hover else PANEL, chip, border_radius=11)
            pygame.draw.rect(self.screen, BORDER if off else col, chip, 1, border_radius=11)
            dot = (chip.left + 12, chip.centery)
            if off:
                pygame.draw.circle(self.screen, BORDER, dot, 5, 2)
            else:
                pygame.draw.circle(self.screen, col, dot, 5)
            self.text(g, (chip.left + 22, chip.centery), self.f_small, BORDER if off else INK, "midleft")
            self.buttons.append((chip, g, ("toggle", g)))
            x += w + 6

    def draw_layer(self, l: Layer, r, lo, hi) -> None:
        m = (l.x >= self.x0 - l.width) & (l.x <= self.x1 + l.width) & np.isfinite(l.y)
        if not m.any():
            return
        xs, ys = self.sx(l.x[m], r), self.sy(l.y[m], r, lo, hi)
        if l.kind == "points":
            for x, y in zip(xs, ys):
                pygame.draw.circle(self.screen, l.color, (float(x), float(y)), l.size)
        elif l.kind == "line" and m.sum() >= 2:
            pygame.draw.lines(self.screen, l.color, False, list(zip(xs.tolist(), ys.tolist())), l.size)
        elif l.kind == "bars":
            bw = max(2.0, l.width / (self.x1 - self.x0) * r.width)
            base = float(self.sy(max(lo, 0), r, lo, hi))
            current_week = float(l.x[-1])  # highlight the current (latest) week
            for x, y, xd in zip(xs, ys, l.x[m]):
                col = BLUE if xd == current_week else l.color
                top = min(float(y), base)
                pygame.draw.rect(self.screen, col, pygame.Rect(float(x) - bw / 2, top, bw, abs(base - float(y))),
                                 border_radius=2)
        elif l.kind == "stack":
            bw = max(2.0, l.width / (self.x1 - self.x0) * r.width)
            cols = self.stack_cols(l)
            base = np.zeros(int(m.sum()))
            for j in cols:
                vals = l.stack[m, j]
                y0, y1 = self.sy(base, r, lo, hi), self.sy(base + vals, r, lo, hi)
                for x, a, b, v in zip(xs, y0, y1, vals):
                    if v > 0:
                        pygame.draw.rect(self.screen, l.colors[j],
                                         pygame.Rect(float(x) - bw / 2, float(b), bw, max(1.0, float(a - b))))
                base = base + vals
        elif l.kind == "band" and l.y2 is not None:
            y2 = self.sy(l.y2[m], r, lo, hi)
            pts = list(zip(xs.tolist(), ys.tolist())) + list(zip(xs[::-1].tolist(), y2[::-1].tolist()))
            if len(pts) >= 3:
                surf = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
                pygame.draw.polygon(surf, (*l.color, 28), pts)
                self.screen.blit(surf, (0, 0))

    def activity_lines(self, idx) -> list[str]:
        row = self.df.loc[idx]
        who = f"{row['person']}  ·  " if "person" in row.index else ""
        lines = [f"{row['name']}", f"{who}{row['date']:%a %d %b %Y, %H:%M}  ·  {row['sport']}"]
        parts = []
        if row["km"] > 0.05:
            parts.append(f"{row['km']:.2f} km")
        parts.append(ga.fmt_dur(row["hours"]))
        if row["km"] > 0.05 and row["average_speed"] > 0:
            parts.append(ga.fmt_pace(row["pace"]) if row["sport"] in ga.PACE_SPORTS else f"{row['kmh']:.1f} km/h")
        lines.append("   ".join(parts))
        extra = []
        for col, f in (("average_heartrate", "HR {:.0f}"), ("training_load", "Load {:.0f}"),
                       ("aerobic_te", "TE {:.1f}"), ("weighted_average_watts", "{:.0f} W"),
                       ("total_elevation_gain", "Elev {:.0f} m")):
            v = row[col]
            if pd.notna(v) and v:
                extra.append(f.format(v))
        if extra:
            lines.append("   ".join(extra))
        return lines

    def draw_tooltip(self, pos, lines) -> None:
        if not lines:
            return
        fonts = [self.f_bold] + [self.f_small] * (len(lines) - 1)
        w = max(f.size(s)[0] for f, s in zip(fonts, lines)) + 20
        h = sum(f.get_linesize() for f in fonts) + 14
        sw, sh = self.screen.get_size()
        x = pos[0] + 16 if pos[0] + 16 + w < sw else pos[0] - 16 - w
        y = min(max(8, pos[1] - h - 10), sh - h - 8)
        box = pygame.Rect(x, y, w, h)
        shadow = box.move(2, 3)
        pygame.draw.rect(self.screen, GRID, shadow, border_radius=8)
        pygame.draw.rect(self.screen, PANEL, box, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, box, 1, border_radius=8)
        ty = box.top + 7
        for f, s in zip(fonts, lines):
            self.text(s, (box.left + 10, ty), f, INK if f is self.f_bold else MUTED)
            ty += f.get_linesize()

    def draw_bottom(self) -> None:
        w, h = self.screen.get_size()
        r = pygame.Rect(SIDEBAR_W + PAD, h - BOTTOM_H + 6, w - SIDEBAR_W - 2 * PAD, BOTTOM_H - 18)
        pygame.draw.rect(self.screen, PANEL, r, border_radius=10)
        pygame.draw.rect(self.screen, BORDER, r, 1, border_radius=10)
        if self.pinned is None or self.pinned not in self.df.index:
            self.text("Click an activity on the chart to pin its details here.",
                      (r.left + 14, r.centery), self.f_med, MUTED, "midleft")
            return
        lines = self.activity_lines(self.pinned)
        self.text(lines[0], (r.left + 14, r.top + 10), self.f_bold)
        self.text("   ·   ".join(lines[1:]), (r.left + 14, r.top + 36), self.f_med, MUTED)
        self.text("x clear", (r.right - 14, r.top + 10), self.f_small, MUTED, "topright")
        self.buttons.append((pygame.Rect(r.right - 70, r.top + 4, 64, 24), "clear", ("clear", None)))

    # -- interaction -------------------------------------------------------- #
    def update_hover(self, pos) -> None:
        self.hover = None
        if not self.plot_rect().collidepoint(pos):
            return
        pi = self.panel_at(pos)
        if pi is None:
            return
        r = self.panel_rects()[pi]
        c = self.chart
        layers = [l for l in c.layers if l.panel == pi and self.shown(l)]
        lo, hi = self.y_range()
        xd = self.x0 + (pos[0] - r.left) / r.width * (self.x1 - self.x0)
        best = None  # (distance, idx, value, screen xy)
        for pts in layers:
            if pts.kind != "points":
                continue
            m = (pts.x >= self.x0) & (pts.x <= self.x1)
            if not m.any():
                continue
            xs, ys = self.sx(pts.x[m], r), self.sy(pts.y[m], r, lo, hi)
            dist = np.hypot(xs - pos[0], ys - pos[1])
            k = int(np.argmin(dist))
            if dist[k] < 14 and (best is None or dist[k] < best[0]):
                best = (dist[k], pts.rows[m][k], pts.y[m][k], (float(xs[k]), float(ys[k])))
        if best is not None:
            _, idx, val, xy = best
            lines = self.activity_lines(idx)
            lines.insert(1, f"{tab_label(c.title)}: {c.fmt(val)}")
            self.hover = (pos, lines, xy, idx)
            return
        # bars / lines: read values at the cursor date
        who = f"{c.panels[pi]}  ·  " if c.panels and len(c.panels) > 1 else ""
        lines = [who + from_days(xd).strftime("%a %d %b %Y")]
        snap_x = None
        for l in layers:
            if l.kind not in ("bars", "line", "stack") or not len(l.x):
                continue
            k = int(np.argmin(np.abs(l.x - xd)))
            if abs(l.x[k] - xd) > max(l.width, 4):
                continue
            if l.kind == "stack":
                lines[0] = f"{who}Week of {from_days(l.x[k] - 3.5):%d %b %Y}"
                snap_x = float(self.sx(l.x[k], r))
                cols = self.stack_cols(l)
                for j in cols:
                    if l.stack[k, j] > 0:
                        lines.append(f"{l.labels[j]}: {c.fmt(l.stack[k, j])}")
                lines.append(f"Total: {c.fmt(l.stack[k, cols].sum() if cols else 0)}")
                continue
            if l.kind == "bars":
                lines[0] = f"{who}Week of {from_days(l.x[k] - 3.5):%d %b %Y}"
                snap_x = float(self.sx(l.x[k], r))
            name = l.label or "value"
            lines.append(f"{name}: {c.fmt(l.y[k])}")
        if len(lines) > 1:
            self.hover = (pos, lines, (snap_x if snap_x is not None else pos[0], None), None)

    def zoom(self, factor: float, at_x: float) -> None:
        lo, hi = self.data_extent()
        full = hi - lo + 8
        new_span = min(max((self.x1 - self.x0) * factor, 10), full * 1.2)
        t = (at_x - self.x0) / (self.x1 - self.x0)
        self.x0 = at_x - t * new_span
        self.x1 = self.x0 + new_span
        self.clamp()
        self.range_i = -1

    def clamp(self) -> None:
        lo, hi = self.data_extent()
        span = self.x1 - self.x0
        if self.x1 > hi + span * 0.3:
            self.x1 = hi + span * 0.3
            self.x0 = self.x1 - span
        if self.x0 < lo - span * 0.3:
            self.x0 = lo - span * 0.3
            self.x1 = self.x0 + span

    def screenshot(self) -> None:
        path = Path.cwd() / f"garmin_{self.sport.replace(' ', '_')}_{datetime.now():%Y%m%d_%H%M%S}.png"
        pygame.image.save(self.screen, str(path))
        self.toast = (f"Saved {path.name}", time.time() + 2.5)

    def handle(self, ev) -> bool:
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.KEYDOWN:
            k = ev.key
            if k in (pygame.K_ESCAPE, pygame.K_q):
                return False
            if k == pygame.K_DOWN:
                self.select(sport_i=self.sport_i + 1)
            elif k == pygame.K_UP:
                self.select(sport_i=self.sport_i - 1)
            elif k == pygame.K_RIGHT:
                self.select(chart_i=self.chart_i + 1)
            elif k == pygame.K_LEFT:
                self.select(chart_i=self.chart_i - 1)
            elif k == pygame.K_s:
                self.screenshot()
            elif k == pygame.K_a:
                self.hidden.clear()
            elif pygame.K_1 <= k <= pygame.K_5:
                self.set_range(k - pygame.K_1)
        elif ev.type == pygame.MOUSEWHEEL:
            r = self.plot_rect()
            mx, _ = pygame.mouse.get_pos()
            at = self.x0 + (min(max(mx, r.left), r.right) - r.left) / r.width * (self.x1 - self.x0)
            self.zoom(0.85 ** ev.y, at)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for rect, _, action in self.buttons:
                if rect.collidepoint(ev.pos):
                    kind, val = action
                    if kind == "sport":
                        self.select(sport_i=val)
                    elif kind == "chart":
                        self.select(chart_i=val)
                    elif kind == "range":
                        self.set_range(val)
                    elif kind == "clear":
                        self.pinned = None
                    elif kind == "toggle":
                        self.hidden ^= {val}
                    return True
            if self.plot_rect().collidepoint(ev.pos):
                now = time.time()
                if now - self.last_click < 0.35:
                    self.set_range(len(RANGES) - 1)
                self.last_click = now
                self.dragging, self.drag_moved = True, 0
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            if self.dragging and self.drag_moved < 4 and self.hover and self.hover[2] and self.hover[2][1] is not None:
                # it was a click on a point -> pin it
                self.pin_hovered(ev.pos)
            self.dragging = False
        elif ev.type == pygame.MOUSEMOTION:
            if self.dragging:
                self.drag_moved += abs(ev.rel[0]) + abs(ev.rel[1])
                r = self.plot_rect()
                shift = ev.rel[0] / r.width * (self.x1 - self.x0)
                self.x0 -= shift
                self.x1 -= shift
                self.clamp()
                self.range_i = -1
        return True

    def pin_hovered(self, pos) -> None:
        self.update_hover(pos)
        if self.hover and self.hover[3] is not None:
            self.pinned = self.hover[3]

    def run(self, max_frames: int | None = None) -> None:
        running, frames = True, 0
        while running:
            for ev in pygame.event.get():
                running = self.handle(ev) and running
            self.update_hover(pygame.mouse.get_pos())
            self.draw()
            self.clock.tick(60)
            frames += 1
            if max_frames and frames >= max_frames:
                break
        pygame.quit()


def main() -> None:
    import argparse
    ga.load_dotenv()
    ap = argparse.ArgumentParser(description="Interactive Garmin charts")
    ap.add_argument("--person", help="view someone else's data, e.g. --person alice")
    ap.add_argument("--compare", nargs="*", metavar="NAME",
                    help="compare people on the same charts (no names = everyone with data)")
    args = ap.parse_args()
    if args.compare is not None:
        df, people = ga.load_people(args.compare or None)
        Viewer(df, people).run()
        return
    ga.set_person(args.person)
    acts = ga.load_cache()
    if not acts:
        sys.exit(f"No activities found in {ga.CACHE_FILE.relative_to(ga.HERE)}.\n"
                 "Run `python garmin_analyser.py sync` first.")
    df = ga.to_frame(acts)
    Viewer(df).run()


if __name__ == "__main__":
    main()
