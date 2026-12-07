#!/usr/bin/env python3
"""
Garmin Stats Viewer - interactive pygame graphs
===============================================

Reads the activities downloaded by garmin_analyser.py (data/activities.json)
and shows them as interactive charts.

    python garmin_viewer.py                     every athlete with data, starting with you
    python garmin_viewer.py --compare           start comparing everyone
    python garmin_viewer.py --compare me alice  start comparing just those athletes
    python garmin_viewer.py --person alice      start with Alice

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
  click legend ..... show / hide a sport
  A ................ show every sport again
  tick athletes .... (sidebar) one = their charts, several = stacked comparison
  right-click ...... (athlete) show only that athlete
  C ................ compare everyone / back to the first athlete
  S ................ save a screenshot (PNG)
  G ................ edit your activity categories (saved in categories.json)
  I ................ injuries: add / edit / delete (saved in injuries.json)
  Shift + drag ..... mark an injury period directly on a chart
  H ................ help: every mouse and keyboard shortcut
  wheel on sidebar . scroll the sports list
  Esc / Q .......... quit
"""
from __future__ import annotations

import json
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

NEEDS_ANALYSER = "3.4"
def _ver(v: str) -> tuple:
    return tuple(int(x) for x in v.split(".") if x.isdigit())


if _ver(getattr(ga, "__version__", "0")) < _ver(NEEDS_ANALYSER):
    sys.exit(f"garmin_analyser.py is out of date (found version {getattr(ga, '__version__', 'older than 2.2')}, "
             f"need {NEEDS_ANALYSER}).\nReplace garmin_analyser.py with the copy that came with this "
             f"garmin_viewer.py - they must be from the same release.\nIt was loaded from: {ga.__file__}")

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
BOTTOM_H = 100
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
    "Max heart rate": "Max HR", "Max heart rate - every activity": "Max HR",
    "Weekly time in HR zones": "HR zones",
}


# Colour per sport for the multi-sport charts (colour-blind-friendly, distinct hues)
_HEX = lambda h: tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))  # noqa: E731
def sport_groups(df: pd.DataFrame) -> tuple[pd.Series, list[str], dict]:
    """Sport per activity (every sport, nothing grouped), sports by frequency, colour map."""
    group = df["sport"]
    order = list(df["sport"].value_counts().index)
    colours = {g: _HEX(ga.sport_colour(g)) for g in order}  # same colours as the HTML reports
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


ZONE_RGB = [_HEX(c) for c in ga.ZONE_COLOURS]


def _zone_week_table(d: pd.DataFrame, span) -> np.ndarray:
    if not len(d):
        return np.zeros((len(span), 5))
    w = d.set_index("date")[ga.ZONE_HOURS].resample("W-MON", label="left", closed="left").sum()
    return w.reindex(span).fillna(0).to_numpy(float)


def zones_chart(df: pd.DataFrame, people: list[str] | None = None, title: str = "Weekly time in HR zones"):
    """Weekly time in Garmin's 5 heart-rate zones (one panel per person when comparing)."""
    if df[ga.ZONE_HOURS].sum().sum() <= 0:
        return None
    span = pd.date_range(df["date"].min().normalize() - pd.Timedelta(days=7), df["date"].max().normalize(),
                         freq="W-MON")
    x = to_days(span) + 3.5
    groups = people or [None]
    layers = []
    for i, p in enumerate(groups):
        d = df if p is None else df[df["person"] == p]
        t = _zone_week_table(d, span)
        layers.append(Layer("stack", x, t.sum(axis=1), GREY, "", width=6.0, panel=i, stack=t,
                            colors=list(ZONE_RGB), labels=list(ga.ZONE_NAMES)))
    return Chart(title, layers, ga.fmt_dur, "h", zero_base=True, frame=df, multi=True,
                 panels=list(people) if people else None,
                 note="Garmin's heart-rate zones · click a zone in the legend to show or hide it")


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
        charts.append(multi_point_chart(df, "max_heartrate", "Max heart rate - every activity",
                                        lambda v: f"{v:.0f} bpm", "bpm"))
        charts.append(zones_chart(df))
        charts.append(multi_point_chart(df, "training_load", "Training load - every activity",
                                        lambda v: f"{v:.0f}", "load"))
        charts.append(multi_point_chart(df, "m_per_beat", "Efficiency - every activity",
                                        lambda v: f"{v:.2f} m/beat", "m/beat", where=lambda d: d["km"] > 0.5))
        return [c for c in charts if c is not None]

    sd = df[df["sport"] == sport]
    if sd.empty:
        return []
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
    charts.append(point_chart(sd, "max_heartrate", "Max heart rate", lambda v: f"{v:.0f} bpm", "bpm"))
    charts.append(zones_chart(sd))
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
                  panel_point_chart(df, people, "max_heartrate", "Max heart rate - every activity",
                                    lambda v: f"{v:.0f} bpm", "bpm", median=False),
                  zones_chart(df, people),
                  panel_point_chart(df, people, "training_load", "Training load - every activity",
                                    lambda v: f"{v:.0f}", "load", median=False)]
        return [c for c in charts if c is not None]
    sd = df[df["sport"] == sport]
    if sd.empty:
        return []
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
    charts.append(panel_point_chart(sd, people, "max_heartrate", "Max heart rate",
                                    lambda v: f"{v:.0f} bpm", "bpm"))
    charts.append(zones_chart(sd, people))
    charts.append(panel_point_chart(sd, people, "training_load", "Training load per activity",
                                    lambda v: f"{v:.0f}", "load"))
    if sport in ga.VO2_SPORTS and sd["vo2max"].notna().sum() >= 5:
        charts.append(panel_point_chart(sd, people, "vo2max", "VO2 max estimate", lambda v: f"{v:.1f}",
                                        "ml/kg/min"))
    return [c for c in charts if c is not None]


# --------------------------------------------------------------------------- #
# Health: sleep, HRV, resting HR, steps, pulse ox, VO2 max, body battery, stress
# --------------------------------------------------------------------------- #
HEALTH = "Health"
SLEEP_STAGES = [("deep_h", "Deep", (30, 58, 138)), ("light_h", "Light", (96, 165, 250)),
                ("rem_h", "REM", (168, 85, 247)), ("awake_h", "Awake", (245, 158, 11))]
HEALTH_SERIES = [  # column, title, format, unit, colour, zero-based
    ("sleep_score", "Sleep score", lambda v: f"{v:.0f}", "score", (99, 102, 241), False),
    ("hrv", "HRV (overnight average)", lambda v: f"{v:.0f} ms", "ms", (124, 58, 237), False),
    ("resting_hr", "Resting HR", lambda v: f"{v:.0f} bpm", "bpm", (220, 38, 38), False),
    ("spo2", "Pulse ox (overnight SpO2)", lambda v: f"{v:.0f}%", "%", (8, 145, 178), False),
    ("vo2max", "VO2 max (Garmin estimate)", lambda v: f"{v:.1f}", "ml/kg/min", (37, 99, 235), False),
    ("stress", "Stress (daily average)", lambda v: f"{v:.0f}", "stress", (234, 88, 12), True),
]


def _hp(h: pd.DataFrame, people: list[str] | None):
    """(panel index, person, that person's rows) for each panel."""
    if people:
        return [(i, p, h[h["person"] == p]) for i, p in enumerate(people)]
    return [(0, None, h)]


def _avg7(d: pd.DataFrame, col: str):
    s = d.set_index("date")[col].dropna()
    if len(s) < 3:
        return np.array([]), np.array([])
    r = s.rolling("7D", min_periods=3).mean()
    return to_days(r.index) + 0.5, r.to_numpy(float)


def health_series_chart(h, people, col, title, fmt, unit, colour, zero=False) -> Chart | None:
    if col not in h or h[col].notna().sum() < 3:
        return None
    light = tuple(int(v + (255 - v) * 0.55) for v in colour)
    layers = []
    for i, p, d in _hp(h, people):
        d = d.dropna(subset=[col])
        if not len(d):
            continue
        x = to_days(d["date"]) + 0.5
        if col == "hrv" and {"hrv_low", "hrv_high"} <= set(d) and d["hrv_low"].notna().any():
            b = d.dropna(subset=["hrv_low", "hrv_high"])
            layers.append(Layer("band", to_days(b["date"]) + 0.5, b["hrv_low"].to_numpy(float), colour,
                                "baseline range", y2=b["hrv_high"].to_numpy(float), panel=i))
        layers.append(Layer("points", x, d[col].to_numpy(float), light, "each day",
                            panel=i, size=2, width=1.0))
        ax, ay = _avg7(d, col)
        if len(ax):
            layers.append(Layer("line", ax, ay, colour, "7-day average", size=3, panel=i,
                                width=1.0))
    if not layers:
        return None
    return Chart(title, layers, fmt, unit, zero_base=zero, frame=h, panels=list(people) if people else None)


def sleep_chart(h, people) -> Chart | None:
    if "sleep_h" not in h or h["sleep_h"].notna().sum() < 3:
        return None
    stages = [(c, n, col) for c, n, col in SLEEP_STAGES if c in h and h[c].notna().any()]
    layers = []
    for i, p, d in _hp(h, people):
        d = d.dropna(subset=["sleep_h"])
        if not len(d):
            continue
        x = to_days(d["date"]) + 0.5
        if stages:
            t = d[[c for c, _, _ in stages]].fillna(0).to_numpy(float)
            layers.append(Layer("stack", x, t.sum(axis=1), GREY, "", width=0.8, panel=i, stack=t,
                                colors=[col for _, _, col in stages], labels=[n for _, n, _ in stages]))
        else:
            layers.append(Layer("bars", x, d["sleep_h"].to_numpy(float), (96, 165, 250), "sleep", width=0.8,
                                panel=i))
        ax, ay = _avg7(d, "sleep_h")
        if len(ax):
            layers.append(Layer("line", ax, ay, INK, "7-day average", size=2, panel=i, width=1.0))
    return Chart("Sleep (hours by stage)", layers, ga.fmt_dur, "h", zero_base=True, frame=h, multi=bool(stages),
                 panels=list(people) if people else None,
                 note="Each night by sleep stage · dark line = 7-day average · click a stage to show or hide it")


def steps_chart(h, people) -> Chart | None:
    if "steps" not in h or h["steps"].notna().sum() < 3:
        return None
    layers = []
    for i, p, d in _hp(h, people):
        d = d.dropna(subset=["steps"])
        if not len(d):
            continue
        layers.append(Layer("bars", to_days(d["date"]) + 0.5, d["steps"].to_numpy(float), (134, 239, 172),
                            "Steps", width=0.8, panel=i))
        ax, ay = _avg7(d, "steps")
        if len(ax):
            layers.append(Layer("line", ax, ay, (21, 128, 61), "7-day average", size=3,
                                panel=i, width=1.0))
    return Chart("Steps", layers, lambda v: f"{v:,.0f}", "steps", zero_base=True, frame=h,
                 panels=list(people) if people else None) if layers else None


def body_battery_chart(h, people) -> Chart | None:
    if "body_battery_high" not in h or h["body_battery_high"].notna().sum() < 3:
        return None
    layers = []
    for i, p, d in _hp(h, people):
        d = d.dropna(subset=["body_battery_high"])
        if not len(d):
            continue
        x = to_days(d["date"]) + 0.5
        if "body_battery_low" in d and d["body_battery_low"].notna().any():
            b = d.dropna(subset=["body_battery_low"])
            layers.append(Layer("band", to_days(b["date"]) + 0.5, b["body_battery_low"].to_numpy(float),
                                (13, 148, 136), "daily low - high",
                                y2=b["body_battery_high"].to_numpy(float), panel=i))
        layers.append(Layer("line", x, d["body_battery_high"].to_numpy(float), (13, 148, 136),
                            "daily high", size=2, panel=i, width=1.0))
    return Chart("Body battery (daily high and low)", layers, lambda v: f"{v:.0f}", "battery", zero_base=True,
                 frame=h, panels=list(people) if people else None) if layers else None


def build_health_charts(h: pd.DataFrame, people: list[str] | None) -> list[Chart]:
    if h is None or h.empty:
        return []
    charts = [sleep_chart(h, people)]
    for col, title, fmt, unit, colour, zero in HEALTH_SERIES:
        charts.append(health_series_chart(h, people, col, title, fmt, unit, colour, zero))
        if col == "resting_hr":
            charts.append(steps_chart(h, people))
    charts.insert(5, body_battery_chart(h, people))
    return [c for c in charts if c is not None]


# --------------------------------------------------------------------------- #
# User-defined activity categories (saved in categories.json)
# --------------------------------------------------------------------------- #
CATEGORIES_FILE = ga.HERE / "categories.json"
_BASE_PACE, _BASE_VO2 = set(ga.PACE_SPORTS), set(ga.VO2_SPORTS)


class Categories:
    """Your own groupings of Garmin sports, plus which ones are switched off.

    categories.json looks like:
      {"group_by_category": true,
       "categories": [{"name": "Water sports", "colour": "#0891b2",
                       "sports": ["Wakeboarding", "Kayaking", "Lap Swimming"]}],
       "hidden": ["Incident Detected"]}
    """

    def __init__(self, path: Path = CATEGORIES_FILE):
        self.path = path
        self.items: list[dict] = []
        self.group = True
        self.hidden: list[str] = []
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            print(f"Warning: couldn't read {self.path.name} ({e}) - starting without categories.")
            return
        for i, c in enumerate(data.get("categories") or []):
            if isinstance(c, dict) and str(c.get("name", "")).strip():
                self.items.append({"name": str(c["name"]).strip(),
                                   "colour": c.get("colour") or ga.PALETTE[i % len(ga.PALETTE)],
                                   "sports": [str(x) for x in c.get("sports") or []]})
        self.group = bool(data.get("group_by_category", True))
        self.hidden = [str(x) for x in data.get("hidden") or []]

    def save(self) -> None:
        data = {"group_by_category": self.group, "categories": self.items, "hidden": sorted(self.hidden)}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def mapping(self) -> dict[str, str]:
        return {sport: c["name"] for c in self.items for sport in c["sports"]}

    def owner(self, sport: str) -> dict | None:
        return next((c for c in self.items if sport in c["sports"]), None)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sport column -> your category (when grouping is on). Garmin's sport stays in garmin_sport."""
        out = df.assign(sport=df["garmin_sport"])
        for c in self.items:
            ga.set_sport_colour(c["name"], c["colour"])
            members = set(c["sports"])
            # a category is shown as pace (or gets VO2 charts) only if all its sports are
            for base, target in ((_BASE_PACE, ga.PACE_SPORTS), (_BASE_VO2, ga.VO2_SPORTS)):
                if members and members <= base:
                    target.add(c["name"])
                else:
                    target.discard(c["name"])
        if self.group and self.items:
            out["sport"] = out["garmin_sport"].map(self.mapping()).fillna(out["garmin_sport"])
        return out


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
    def __init__(self, df: pd.DataFrame, people: list[str] | None = None,
                 selected: list[str] | None = None, health: pd.DataFrame | None = None):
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

        if "person" not in df.columns:  # a single person's frame
            df = df.assign(person=ga.display_name(ga.PERSON))
        self.raw_df = df.assign(garmin_sport=df["sport"])
        self.all_health = health if health is not None else pd.DataFrame()
        self.health = pd.DataFrame()
        self.cats = Categories()
        self.editor = None  # category editor state when it's open
        self.inj = ga.load_injuries()  # injury periods (injuries.json)
        self.inj_editor = None         # injury editor state when it's open
        self.sel_drag = None           # Shift+drag selection of a period on a chart
        self.all_df = self.cats.apply(self.raw_df)
        self.athletes = list(people or dict.fromkeys(df["person"]))
        self.selected = [p for p in (selected or self.athletes) if p in self.athletes] or self.athletes[:1]
        self.pcolours = {}  # compare mode colours by sport; people get their own panels
        self.sport_i = 0
        self.side_scroll = 0
        self.show_help = False
        self._sports_view = (0, 0)
        self.apply_selection(first=True)
        self.chart_i = 0
        self.range_i = 2
        self.cache: dict[str, list[Chart]] = {}
        self.hover = None        # (screen_pos, lines, highlight_xy)
        self.pinned = None       # frame row index of a clicked activity
        self.hidden: set[str] = set(self.cats.hidden)  # switched off (saved in categories.json)
        self.dragging = False
        self.drag_moved = 0
        self.last_click = 0.0
        self.buttons: list[tuple[pygame.Rect, str, object]] = []
        self.toast = ("", 0.0)
        self.x0 = self.x1 = 0.0
        self.set_range(self.range_i)

    # -- injuries ------------------------------------------------------------ #
    def x_at(self, px: int) -> float:
        r = self.plot_rect()
        return self.x0 + (min(max(px, r.left), r.right) - r.left) / r.width * (self.x1 - self.x0)

    def panel_person(self, i: int) -> str | None:
        c = self.chart
        if c.panels and len(c.panels) > 1:
            return c.panels[i]
        return self.selected[0] if len(self.selected) == 1 else None

    def panel_injuries(self, i: int) -> list[dict]:
        if not self.inj["show"]:
            return []
        person = self.panel_person(i)
        people = {person} if person else set(self.selected)
        return [x for x in self.inj["injuries"] if x["person"] in people]

    def injury_days(self, inj: dict) -> tuple[float, float]:
        s, e = ga.injury_span(inj)
        return float(to_days([s])[0]), float(to_days([e])[0])

    def draw_injury_bands(self, injuries: list[dict], pr) -> None:
        for inj in injuries:
            a, b = self.injury_days(inj)
            if b < self.x0 or a > self.x1:
                continue
            xa, xb = max(float(self.sx(a, pr)), pr.left), min(float(self.sx(b, pr)), pr.right)
            band = pygame.Surface((max(2, int(xb - xa)), pr.height), pygame.SRCALPHA)
            band.fill((220, 38, 38, 34))
            self.screen.blit(band, (xa, pr.top))

    def draw_injury_labels(self, injuries: list[dict], pr) -> None:
        row_ends: list[float] = []  # stack labels that would overlap
        many = len({i["person"] for i in injuries}) > 1
        for inj in sorted(injuries, key=lambda i: i["start"]):
            a, b = self.injury_days(inj)
            if b < self.x0 or a > self.x1:
                continue
            xa = float(self.sx(a, pr))
            if pr.left <= xa <= pr.right:
                pygame.draw.line(self.screen, RED, (xa, pr.top), (xa, pr.bottom), 1)
            label = (f"{inj['person']}: " if many else "") + inj["title"]
            label = self.fit(label, self.f_small, 220)
            w = self.f_small.size(label)[0]
            lx = max(xa, pr.left) + 4
            if lx + w > pr.right:
                lx = pr.right - w - 4
            row = next((k for k, end in enumerate(row_ends) if end < lx), len(row_ends))
            if row == len(row_ends):
                row_ends.append(lx + w + 6)
            else:
                row_ends[row] = lx + w + 6
            self.text(label, (lx, pr.top + 3 + 16 * row), self.f_small, RED)

    def injury_hover_lines(self, panel: int, xd: float) -> list[str]:
        out = []
        for inj in self.panel_injuries(panel):
            a, b = self.injury_days(inj)
            if a <= xd <= b:
                who = f"{inj['person']}: " if len(self.selected) > 1 else ""
                out.append(f"INJURY  {who}{inj['title']}  ·  {ga.injury_dates_text(inj)}")
                out += self.wrap(inj["description"], 60)[:4]
        return out

    @staticmethod
    def wrap(text: str, width: int) -> list[str]:
        words, lines, cur = (text or "").split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > width and cur:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        return lines + ([cur] if cur else [])

    def open_injuries(self, new: dict | None = None) -> None:
        mine = self.sorted_injuries()
        self.inj_editor = {"sel": None, "form": None, "focus": None, "buttons": [], "error": ""}
        if new is not None:
            self.new_injury_form(new)
        elif mine:
            self.select_injury(mine[0]["id"])

    def sorted_injuries(self) -> list[dict]:
        return sorted(self.inj["injuries"], key=lambda x: (x["start"], x["id"]), reverse=True)

    def select_injury(self, inj_id: str) -> None:
        ed = self.inj_editor
        inj = next(x for x in self.inj["injuries"] if x["id"] == inj_id)
        ed.update(sel=inj_id, form={k: (inj.get(k) or "") for k in ("person", "title", "start", "end",
                                                                       "description")},
                  focus=None, error="")

    def new_injury_form(self, prefill: dict) -> None:
        ed = self.inj_editor
        today = f"{pd.Timestamp.now():%Y-%m-%d}"
        ed.update(sel=None, error="", focus="title",
                  form={"person": prefill.get("person") or self.selected[0], "title": "",
                        "start": prefill.get("start") or today, "end": prefill.get("end", ""),
                        "description": ""})
        self.text_input(True)

    def text_input(self, on: bool) -> None:
        try:
            pygame.key.start_text_input() if on else pygame.key.stop_text_input()
        except Exception:
            pass

    def save_injury(self) -> None:
        ed = self.inj_editor
        f = {k: v.strip() for k, v in ed["form"].items()}

        def parse(text):
            import re
            if not re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", text):
                raise ValueError(text)
            return pd.Timestamp(text)
        try:
            start = parse(f["start"])
        except (ValueError, TypeError):
            ed["error"] = "Start date must look like 2026-03-01"
            ed["focus"] = "start"
            return
        end = None
        if f["end"]:
            try:
                end = parse(f["end"])
            except (ValueError, TypeError):
                ed["focus"] = "end"
                ed["error"] = "End date must look like 2026-03-20, or be left blank if it's ongoing"
                return
            if end < start:
                ed["error"] = "The end date is before the start date"
                return
        if not f["title"]:
            ed["error"] = "Give the injury a short title, e.g. Calf strain"
            ed["focus"] = "title"
            return
        record = {"person": f["person"], "title": f["title"], "start": f"{start:%Y-%m-%d}",
                  "end": f"{end:%Y-%m-%d}" if end is not None else None, "description": f["description"]}
        if ed["sel"] is None:
            ids = {x["id"] for x in self.inj["injuries"]}
            n = 1
            while f"inj{n}" in ids:
                n += 1
            record["id"] = f"inj{n}"
            self.inj["injuries"].append(record)
        else:
            record["id"] = ed["sel"]
            self.inj["injuries"] = [record if x["id"] == ed["sel"] else x for x in self.inj["injuries"]]
        ga.save_injuries(self.inj)
        self.select_injury(record["id"])
        self.text_input(False)
        self.toast = (f'Saved "{record["title"]}"', time.time() + 2)

    FIELDS = ("title", "start", "end", "description")

    def injury_event(self, ev) -> bool:
        ed = self.inj_editor
        if ev.type == pygame.QUIT:
            return False
        if ed["focus"] and ed["form"] is not None:
            if ev.type == getattr(pygame, "TEXTINPUT", -1):
                limit = 400 if ed["focus"] == "description" else 60
                ed["form"][ed["focus"]] = (ed["form"][ed["focus"]] + ev.text)[:limit]
                return True
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_BACKSPACE:
                    ed["form"][ed["focus"]] = ed["form"][ed["focus"]][:-1]
                elif ev.key == pygame.K_TAB:
                    i = self.FIELDS.index(ed["focus"])
                    ed["focus"] = self.FIELDS[(i + 1) % len(self.FIELDS)]
                elif ev.key == pygame.K_RETURN:
                    self.save_injury()
                elif ev.key == pygame.K_ESCAPE:
                    ed["focus"] = None
                    self.text_input(False)
                return True
        elif ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_i):
            self.inj_editor = None
            self.text_input(False)
            return True
        if not (ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1):
            return True
        for rect, (kind, val) in ed["buttons"]:
            if not rect.collidepoint(ev.pos):
                continue
            if kind == "inj_done":
                self.inj_editor = None
                self.text_input(False)
            elif kind == "inj_show":
                self.inj["show"] = not self.inj["show"]
                ga.save_injuries(self.inj)
            elif kind == "inj_select":
                self.select_injury(val)
            elif kind == "inj_new":
                self.new_injury_form({})
            elif kind == "inj_delete" and ed["sel"]:
                gone = next(x for x in self.inj["injuries"] if x["id"] == ed["sel"])
                self.inj["injuries"] = [x for x in self.inj["injuries"] if x["id"] != ed["sel"]]
                ga.save_injuries(self.inj)
                ed.update(sel=None, form=None, focus=None)
                self.toast = (f'Deleted "{gone["title"]}"', time.time() + 2)
            elif kind == "inj_focus":
                ed["focus"] = val
                self.text_input(True)
            elif kind == "inj_person" and ed["form"] is not None:
                people = self.athletes
                cur = ed["form"]["person"]
                ed["form"]["person"] = people[(people.index(cur) + 1) % len(people)] if cur in people else people[0]
            elif kind == "inj_ongoing" and ed["form"] is not None:
                ed["form"]["end"] = "" if ed["form"]["end"] else f"{pd.Timestamp.now():%Y-%m-%d}"
            elif kind == "inj_save":
                self.save_injury()
            elif kind == "inj_cancel":
                if ed["sel"]:
                    self.select_injury(ed["sel"])
                else:
                    ed.update(form=None, focus=None, error="")
                self.text_input(False)
            return True
        return True

    def draw_injury_editor(self) -> None:
        ed = self.inj_editor
        ed["buttons"] = []
        w, h = self.screen.get_size()
        shade = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(shade, (15, 23, 42, 110), pygame.Rect(0, 0, w, h))
        self.screen.blit(shade, (0, 0))
        box = pygame.Rect(0, 0, min(940, w - 60), min(600, h - 40))
        box.center = (w // 2, h // 2)
        pygame.draw.rect(self.screen, PANEL, box, border_radius=12)
        pygame.draw.rect(self.screen, BORDER, box, 1, border_radius=12)
        self.text("Injuries", (box.left + 24, box.top + 18), self.f_title)
        self.text(f"Shown as red bands on every chart. Saved in {ga.INJURIES_FILE.name}.  "
                  "Tip: Shift + drag across a chart to mark a period.", (box.left + 24, box.top + 48),
                  self.f_small, MUTED)
        on = self.inj["show"]
        tg = pygame.Rect(0, 0, 200, 30)
        tg.topright = (box.right - 24, box.top + 16)
        pygame.draw.rect(self.screen, BLUE if on else PANEL, tg, border_radius=15)
        pygame.draw.rect(self.screen, BLUE if on else BORDER, tg, 1, border_radius=15)
        self.text(f"Show on charts: {'ON' if on else 'OFF'}", tg.center, self.f_bold, PANEL if on else INK, "center")
        ed["buttons"].append((tg, ("inj_show", None)))

        # list
        L = pygame.Rect(box.left + 24, box.top + 84, 320, box.height - 150)
        pygame.draw.rect(self.screen, SIDEBAR, L, border_radius=8)
        self.text("ALL INJURIES", (L.left + 12, L.top + 10), self.f_small, MUTED)
        y = L.top + 32
        items = self.sorted_injuries()
        if not items:
            self.text("None yet - click + New", (L.left + 12, y + 4), self.f_med, MUTED)
        for inj in items:
            if y > L.bottom - 44:
                break
            r = pygame.Rect(L.left + 6, y, L.width - 12, 42)
            if inj["id"] == ed["sel"]:
                pygame.draw.rect(self.screen, HILITE, r, border_radius=6)
                pygame.draw.rect(self.screen, BLUE, r, 1, border_radius=6)
            who = f"{inj['person']}  ·  " if len(self.athletes) > 1 else ""
            self.text(self.fit(who + inj["title"], self.f_bold, r.width - 16), (r.left + 10, r.top + 4), self.f_bold)
            self.text(ga.injury_dates_text(inj), (r.left + 10, r.top + 23), self.f_small, MUTED)
            ed["buttons"].append((r, ("inj_select", inj["id"])))
            y += 46
        bx = L.left
        for lab, act in (("+ New", "inj_new"), ("Delete", "inj_delete")):
            rr = pygame.Rect(bx, L.bottom + 10, 96, 30)
            enabled = act == "inj_new" or ed["sel"] is not None
            pygame.draw.rect(self.screen, PANEL, rr, border_radius=6)
            pygame.draw.rect(self.screen, BORDER if enabled else GRID, rr, 1, border_radius=6)
            self.text(lab, rr.center, self.f_med, INK if enabled else BORDER, "center")
            ed["buttons"].append((rr, (act, None)))
            bx += 104

        # form
        F = pygame.Rect(L.right + 24, L.top, box.right - 24 - (L.right + 24), L.height)
        form = ed["form"]
        if form is None:
            self.text("Select an injury, or click + New to add one.", (F.left, F.top + 10), self.f_med, MUTED)
        else:
            self.text("NEW INJURY" if ed["sel"] is None else "EDIT INJURY", (F.left, F.top + 10), self.f_small, MUTED)
            y = F.top + 34
            # athlete (click to change)
            self.text("Athlete", (F.left, y + 6), self.f_bold)
            ab = pygame.Rect(F.left + 110, y, F.width - 110, 30)
            pygame.draw.rect(self.screen, PANEL, ab, border_radius=6)
            pygame.draw.rect(self.screen, BORDER, ab, 1, border_radius=6)
            self.text(form["person"] + ("    (click to change)" if len(self.athletes) > 1 else ""),
                      (ab.left + 10, ab.centery), self.f_med, INK, "midleft")
            if len(self.athletes) > 1:
                ed["buttons"].append((ab, ("inj_person", None)))
            y += 40
            caret = "|" if int(time.time() * 2) % 2 == 0 else " "
            for key, label, hint, height in (("title", "Title", "e.g. Calf strain", 30),
                                             ("start", "Start", "YYYY-MM-DD", 30),
                                             ("end", "End", "YYYY-MM-DD, or blank = ongoing", 30),
                                             ("description", "Notes", "what happened, treatment, advice...", 120)):
                self.text(label, (F.left, y + 6), self.f_bold)
                fr = pygame.Rect(F.left + 110, y, F.width - 110 - (110 if key == "end" else 0), height)
                focused = ed["focus"] == key
                pygame.draw.rect(self.screen, PANEL, fr, border_radius=6)
                pygame.draw.rect(self.screen, BLUE if focused else BORDER, fr, 2 if focused else 1, border_radius=6)
                val = form[key]
                if key == "description":
                    lines = self.wrap(val, max(20, (fr.width - 20) // 8)) or [""]
                    lines = lines[-5:]
                    if focused:
                        lines[-1] += caret
                    for j, ln in enumerate(lines):
                        self.text(ln, (fr.left + 10, fr.top + 8 + j * 20), self.f_med, INK)
                else:
                    self.text(val + (caret if focused else ""), (fr.left + 10, fr.centery), self.f_med, INK, "midleft")
                if not val and not focused:
                    self.text(hint, (fr.left + 10, fr.top + 15 if key == "description" else fr.centery),
                              self.f_small, MUTED, "midleft")
                ed["buttons"].append((fr, ("inj_focus", key)))
                if key == "end":
                    og = pygame.Rect(fr.right + 10, y, 100, 30)
                    ongoing = not form["end"]
                    pygame.draw.rect(self.screen, RED if ongoing else PANEL, og, border_radius=6)
                    pygame.draw.rect(self.screen, RED if ongoing else BORDER, og, 1, border_radius=6)
                    self.text("Ongoing", og.center, self.f_med, PANEL if ongoing else INK, "center")
                    ed["buttons"].append((og, ("inj_ongoing", None)))
                y += height + 10
            if ed["error"]:
                self.text(ed["error"], (F.left + 110, y), self.f_small, RED)
            sv = pygame.Rect(F.left + 110, y + 22, 100, 32)
            cn = pygame.Rect(sv.right + 10, sv.top, 100, 32)
            pygame.draw.rect(self.screen, BLUE, sv, border_radius=8)
            self.text("Save", sv.center, self.f_bold, PANEL, "center")
            pygame.draw.rect(self.screen, PANEL, cn, border_radius=8)
            pygame.draw.rect(self.screen, BORDER, cn, 1, border_radius=8)
            self.text("Cancel", cn.center, self.f_med, INK, "center")
            ed["buttons"] += [(sv, ("inj_save", None)), (cn, ("inj_cancel", None))]
            self.text("Tab: next field  ·  Enter: save", (cn.right + 14, cn.centery), self.f_small, MUTED, "midleft")
        done = pygame.Rect(0, 0, 100, 32)
        done.bottomright = (box.right - 24, box.bottom - 16)
        pygame.draw.rect(self.screen, BLUE, done, border_radius=8)
        self.text("Done", done.center, self.f_bold, PANEL, "center")
        ed["buttons"].append((done, ("inj_done", None)))

    # -- categories ----------------------------------------------------------- #
    def save_hidden(self) -> None:
        self.cats.hidden = sorted(self.hidden - set(ga.ZONE_NAMES) - {n for _, n, _ in SLEEP_STAGES})
        self.cats.save()

    def toggle_hidden(self, name: str) -> None:
        self.hidden ^= {name}
        self.save_hidden()

    def refresh_categories(self) -> None:
        """Save categories.json and rebuild every chart with the new grouping."""
        self.cats.hidden = sorted(self.hidden - set(ga.ZONE_NAMES))
        self.cats.save()
        self.all_df = self.cats.apply(self.raw_df)
        self.apply_selection()

    def open_editor(self) -> None:
        self.editor = {"sel": 0 if self.cats.items else None, "typing": None, "text": "", "buttons": []}

    @staticmethod
    def fit(text: str, font, width: int) -> str:
        """Shorten text with an ellipsis so it fits in width pixels."""
        if font.size(text)[0] <= width:
            return text
        while text and font.size(text + "…")[0] > width:
            text = text[:-1]
        return text.rstrip() + "…"

    def free_colour(self, after: str | None = None, skip: dict | None = None) -> str:
        """Next palette colour not used by another category or by a sport shown on its own."""
        grouped = set(self.cats.mapping()) if self.cats.group else set()
        used = {c["colour"] for c in self.cats.items if c is not skip}
        used |= {ga.sport_colour(sp) for sp in self.raw_sports() if sp not in grouped}
        pal = ga.PALETTE
        start = (pal.index(after) + 1) if after in pal else 0
        order = pal[start:] + pal[:start]
        return next((c for c in order if c not in used), order[0])

    def raw_sports(self) -> list[str]:
        return list(self.raw_df["garmin_sport"].value_counts().index)

    def start_typing(self, mode: str) -> None:
        ed = self.editor
        ed["typing"] = mode
        ed["text"] = self.cats.items[ed["sel"]]["name"] if mode == "rename" else ""
        try:
            pygame.key.start_text_input()
        except Exception:
            pass

    def stop_typing(self) -> None:
        self.editor["typing"] = None
        try:
            pygame.key.stop_text_input()
        except Exception:
            pass

    def commit_name(self) -> None:
        ed = self.editor
        name = ed["text"].strip()
        others = [c["name"].lower() for i, c in enumerate(self.cats.items)
                  if not (ed["typing"] == "rename" and i == ed["sel"])]
        if not name:
            self.toast = ("Type a name first", time.time() + 2)
            return
        if name.lower() in others:
            self.toast = (f'There is already a category called "{name}"', time.time() + 2.5)
            return
        if ed["typing"] == "new":
            colour = self.free_colour()
            self.cats.items.append({"name": name, "colour": colour, "sports": []})
            ed["sel"] = len(self.cats.items) - 1
        else:
            old = self.cats.items[ed["sel"]]["name"]
            self.cats.items[ed["sel"]]["name"] = name
            if old in self.hidden:
                self.hidden = (self.hidden - {old}) | {name}
        self.stop_typing()
        self.refresh_categories()

    def editor_event(self, ev) -> bool:
        ed = self.editor
        if ev.type == pygame.QUIT:
            return False
        if ed["typing"]:
            if ev.type == getattr(pygame, "TEXTINPUT", -1):
                ed["text"] = (ed["text"] + ev.text)[:40]
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_RETURN:
                    self.commit_name()
                elif ev.key == pygame.K_ESCAPE:
                    self.stop_typing()
                elif ev.key == pygame.K_BACKSPACE:
                    ed["text"] = ed["text"][:-1]
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                for rect, action in ed["buttons"]:
                    if rect.collidepoint(ev.pos) and action[0] in ("ed_ok", "ed_cancel"):
                        self.commit_name() if action[0] == "ed_ok" else self.stop_typing()
            return True
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_g):
            self.editor = None
            return True
        if not (ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1):
            return True
        for rect, action in ed["buttons"]:
            if not rect.collidepoint(ev.pos):
                continue
            kind, val = action
            items, sel = self.cats.items, ed["sel"]
            if kind == "ed_done":
                self.editor = None
            elif kind == "ed_group":
                self.cats.group = not self.cats.group
                self.refresh_categories()
            elif kind == "ed_select":
                ed["sel"] = val
            elif kind == "ed_new":
                self.start_typing("new")
            elif kind == "ed_rename" and sel is not None:
                self.start_typing("rename")
            elif kind == "ed_delete" and sel is not None:
                gone = items.pop(sel)["name"]
                self.hidden.discard(gone)
                ed["sel"] = (min(sel, len(items) - 1)) if items else None
                self.refresh_categories()
                self.toast = (f'Deleted "{gone}" - its sports are shown on their own again', time.time() + 2.5)
            elif kind == "ed_colour":
                c = items[val]
                c["colour"] = self.free_colour(after=c["colour"], skip=c)
                self.refresh_categories()
            elif kind == "ed_sport" and sel is not None:
                cat = items[sel]
                if val in cat["sports"]:
                    cat["sports"].remove(val)
                else:
                    for other in items:  # a sport belongs to one category at a time
                        if val in other["sports"]:
                            other["sports"].remove(val)
                    cat["sports"].append(val)
                self.refresh_categories()
            return True
        return True

    def draw_editor(self) -> None:
        ed = self.editor
        ed["buttons"] = []
        w, h = self.screen.get_size()
        shade = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(shade, (15, 23, 42, 110), pygame.Rect(0, 0, w, h))
        self.screen.blit(shade, (0, 0))
        box = pygame.Rect(0, 0, min(940, w - 60), min(620, h - 40))
        box.center = (w // 2, h // 2)
        pygame.draw.rect(self.screen, PANEL, box, border_radius=12)
        pygame.draw.rect(self.screen, BORDER, box, 1, border_radius=12)
        self.text("Activity categories", (box.left + 24, box.top + 18), self.f_title)
        self.text(f"Group Garmin sports into your own categories. Saved in {CATEGORIES_FILE.name} "
                  "and used every time the viewer opens.", (box.left + 24, box.top + 48), self.f_small, MUTED)
        # grouping on/off
        on = self.cats.group
        tg = pygame.Rect(0, 0, 220, 30)
        tg.topright = (box.right - 24, box.top + 16)
        pygame.draw.rect(self.screen, BLUE if on else PANEL, tg, border_radius=15)
        pygame.draw.rect(self.screen, BLUE if on else BORDER, tg, 1, border_radius=15)
        self.text(f"Charts by category: {'ON' if on else 'OFF'}", tg.center, self.f_bold, PANEL if on else INK,
                  "center")
        ed["buttons"].append((tg, ("ed_group", None)))

        # left: categories
        L = pygame.Rect(box.left + 24, box.top + 84, 280, box.height - 160)
        pygame.draw.rect(self.screen, SIDEBAR, L, border_radius=8)
        self.text("YOUR CATEGORIES", (L.left + 12, L.top + 10), self.f_small, MUTED)
        y = L.top + 32
        if not self.cats.items and not ed["typing"]:
            self.text("None yet - click + New", (L.left + 12, y + 4), self.f_med, MUTED)
        for i, c in enumerate(self.cats.items):
            r = pygame.Rect(L.left + 6, y, L.width - 12, 30)
            if i == ed["sel"]:
                pygame.draw.rect(self.screen, HILITE, r, border_radius=6)
                pygame.draw.rect(self.screen, BLUE, r, 1, border_radius=6)
            dot = (r.left + 16, r.centery)
            pygame.draw.circle(self.screen, _HEX(c["colour"]), dot, 7)
            ed["buttons"].append((pygame.Rect(dot[0] - 10, dot[1] - 10, 20, 20), ("ed_colour", i)))
            self.text(self.fit(c["name"], self.f_bold, r.width - 110), (r.left + 32, r.centery),
                      self.f_bold if i == ed["sel"] else self.f_med,
                      MUTED if c["name"] in self.hidden else INK, "midleft")
            self.text(f"{len(c['sports'])} sports", (r.right - 8, r.centery), self.f_small, MUTED, "midright")
            ed["buttons"].append((r, ("ed_select", i)))
            y += 34
        if ed["typing"]:
            field = pygame.Rect(L.left + 6, y, L.width - 12, 30)
            pygame.draw.rect(self.screen, PANEL, field, border_radius=6)
            pygame.draw.rect(self.screen, BLUE, field, 2, border_radius=6)
            caret = "|" if int(time.time() * 2) % 2 == 0 else " "
            shown = ed["text"] or ""
            self.text(shown + caret, (field.left + 10, field.centery), self.f_med, INK, "midleft")
            if not shown:
                self.text("type a name, then Enter", (field.left + 18, field.centery), self.f_small, MUTED,
                          "midleft")
            ok = pygame.Rect(field.left, field.bottom + 6, 80, 26)
            cancel = pygame.Rect(ok.right + 8, ok.top, 80, 26)
            for rr, lab, act in ((ok, "Save", "ed_ok"), (cancel, "Cancel", "ed_cancel")):
                pygame.draw.rect(self.screen, BLUE if act == "ed_ok" else PANEL, rr, border_radius=6)
                pygame.draw.rect(self.screen, BLUE if act == "ed_ok" else BORDER, rr, 1, border_radius=6)
                self.text(lab, rr.center, self.f_med, PANEL if act == "ed_ok" else INK, "center")
                ed["buttons"].append((rr, (act, None)))
        bx = L.left
        for lab, act in (("+ New", "ed_new"), ("Rename", "ed_rename"), ("Delete", "ed_delete")):
            rr = pygame.Rect(bx, L.bottom + 10, 88, 30)
            enabled = act == "ed_new" or ed["sel"] is not None
            pygame.draw.rect(self.screen, PANEL, rr, border_radius=6)
            pygame.draw.rect(self.screen, BORDER if enabled else GRID, rr, 1, border_radius=6)
            self.text(lab, rr.center, self.f_med, INK if enabled else BORDER, "center")
            ed["buttons"].append((rr, (act, None)))
            bx += 96

        # right: sports in the selected category
        R = pygame.Rect(L.right + 20, L.top, box.right - 24 - (L.right + 20), L.height + 40)
        sel = ed["sel"]
        if sel is None:
            self.text("Create a category, then tick the sports that belong in it.", (R.left, R.top + 10),
                      self.f_med, MUTED)
        else:
            cat = self.cats.items[sel]
            self.text(f"SPORTS IN {cat['name'].upper()}  -  click to add or remove", (R.left, R.top + 10),
                      self.f_small, MUTED)
            counts = self.raw_df["garmin_sport"].value_counts()
            sports = self.raw_sports() + [s for s in cat["sports"] if s not in counts.index]
            col_w = 230
            ncols = max(1, R.width // col_w)
            rows = -(-len(sports) // ncols)
            for j, sp in enumerate(sports):
                cx = R.left + (j // rows) * col_w
                cy = R.top + 34 + (j % rows) * 28
                if cy > box.bottom - 70:
                    continue
                inside = sp in cat["sports"]
                owner = self.cats.owner(sp)
                rr = pygame.Rect(cx, cy, col_w - 10, 26)
                if rr.collidepoint(pygame.mouse.get_pos()):
                    pygame.draw.rect(self.screen, HILITE, rr, border_radius=6)
                boxr = pygame.Rect(rr.left + 6, rr.centery - 7, 14, 14)
                pygame.draw.rect(self.screen, BLUE if inside else PANEL, boxr, border_radius=3)
                pygame.draw.rect(self.screen, BLUE if inside else BORDER, boxr, 1, border_radius=3)
                if inside:
                    pygame.draw.lines(self.screen, PANEL, False, [(boxr.left + 3, boxr.centery),
                                      (boxr.left + 6, boxr.bottom - 4), (boxr.right - 3, boxr.top + 3)], 2)
                label = sp if owner is None or owner is cat else f"{sp}  ({owner['name']})"
                cnt = self.text(str(int(counts.get(sp, 0))), (rr.right - 6, rr.centery), self.f_small, MUTED,
                                "midright")
                label = self.fit(label, self.f_med, cnt.left - 8 - (boxr.right + 8))
                self.text(label, (boxr.right + 8, rr.centery), self.f_med, INK if inside else
                          (MUTED if owner is not None else INK), "midleft")
                ed["buttons"].append((rr, ("ed_sport", sp)))
        self.text("Sports that aren't in a category are shown on their own. Click a colour dot to change it.",
                  (box.left + 24, box.bottom - 30), self.f_small, MUTED)
        done = pygame.Rect(0, 0, 100, 32)
        done.bottomright = (box.right - 24, box.bottom - 16)
        pygame.draw.rect(self.screen, BLUE, done, border_radius=8)
        self.text("Done", done.center, self.f_bold, PANEL, "center")
        ed["buttons"].append((done, ("ed_done", None)))

    # -- athletes ----------------------------------------------------------- #
    def apply_selection(self, first: bool = False) -> None:
        """Show the ticked athletes: one = their own charts, two or more = stacked comparison panels."""
        keep = self.sport if not first else None
        self.selected = [p for p in self.athletes if p in self.selected]
        self.df = self.all_df[self.all_df["person"].isin(self.selected)]
        self.people = self.selected if len(self.selected) > 1 else None
        counts = self.df["sport"].value_counts()
        self.counts = counts
        h = self.all_health
        self.health = h[h["person"].isin(self.selected)] if not h.empty else h
        self.sports = (["All sports"] + ([HEALTH] if not self.health.empty else [])
                       + list(counts.index))  # every sport, however few activities
        if keep in self.sports:
            self.sport_i = self.sports.index(keep)
        else:
            self.sport_i = 0
        self.cache = {}
        self.chart_i = 0
        self.pinned = None
        if not first:
            self.set_range(self.range_i if self.range_i >= 0 else len(RANGES) - 1)

    def toggle_athlete(self, name: str, solo: bool = False) -> None:
        if solo:
            self.selected = [name]
        elif name in self.selected:
            if len(self.selected) == 1:
                self.toast = ("At least one athlete must be selected", time.time() + 2)
                return
            self.selected = [p for p in self.selected if p != name]
        else:
            self.selected = self.selected + [name]
        self.apply_selection()

    # -- state -------------------------------------------------------------- #
    @property
    def sport(self) -> str:
        return self.sports[self.sport_i]

    @property
    def charts(self) -> list[Chart]:
        if self.sport not in self.cache:
            if self.sport == HEALTH:
                self.cache[self.sport] = build_health_charts(self.health, self.people)
            else:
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
    def plot_area(self) -> pygame.Rect:
        """The chart's whole area under its title (legend rows + plot)."""
        w, h = self.screen.get_size()
        left = SIDEBAR_W + PAD + 64
        top = TOP_H + 44
        return pygame.Rect(left, top, max(100, w - left - PAD - 8), max(100, h - top - BOTTOM_H - 56))

    def legend_layout(self) -> tuple[list, int]:
        """Sport chips for multi-sport charts, wrapped onto as many rows as needed."""
        c, area = self.chart, self.plot_area()
        key = (id(c), area.left, area.top, area.width)
        if getattr(self, "_legend_key", None) == key:
            return self._legend_cache
        chips = []
        if c.multi:
            groups, seen = [], set()
            for l in c.layers:
                pairs = list(zip(l.labels, l.colors)) if l.kind == "stack" else (
                    [(l.group, l.color)] if l.group else [])
                for g, col in pairs:
                    if g not in seen:
                        seen.add(g)
                        groups.append((g, col))
            order = {g: i for i, g in enumerate(sport_groups(self.df)[1])}
            groups.sort(key=lambda gc: order.get(gc[0], 999))
            x, y = area.left, area.top - 2
            for g, col in groups:
                w = self.f_small.size(g)[0] + 30
                if x + w > area.right and x > area.left:
                    x, y = area.left, y + 26
                chips.append((g, col, pygame.Rect(x, y, w, 22)))
                x += w + 6
        height = (chips[-1][2].bottom - area.top + 10) if chips else 0
        self._legend_key, self._legend_cache = key, (chips, height)
        return chips, height

    def plot_rect(self) -> pygame.Rect:
        area = self.plot_area()
        _, lh = self.legend_layout()
        return pygame.Rect(area.left, area.top + lh, area.width, max(60, area.height - lh))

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
        if self.show_help:
            self.draw_help()
        if self.editor is not None:
            self.draw_editor()
        if self.inj_editor is not None:
            self.draw_injury_editor()
        msg, until = self.toast
        if msg and time.time() < until:
            w, _ = self.screen.get_size()
            r = self.text(msg, (w // 2, 14), self.f_bold, PANEL, "midtop").inflate(24, 10)
            pygame.draw.rect(self.screen, INK, r, border_radius=8)
            self.text(msg, r.center, self.f_bold, PANEL, "center")
        pygame.display.flip()

    def draw_help(self) -> None:
        tips = [("Mouse", ""), ("Hover", "value / activity under the cursor"), ("Click a point", "pin its details"),
                ("Wheel on chart", "zoom in / out"), ("Drag", "pan through time"),
                ("Double-click", "show all history"), ("Wheel on sidebar", "scroll the sports list"),
                ("Click legend", "hide / show a sport"), ("Sidebar checkbox", "switch a sport / category on or off"), ("Tick athletes", "one = their charts, several = compare"),
                ("Right-click athlete", "show only that athlete"), ("Keys", ""), ("Up / Down", "previous / next sport"),
                ("Left / Right", "previous / next chart"), ("1 - 5", "range 3M / 6M / 1Y / 2Y / All"),
                ("A", "show all sports again"), ("C", "compare everyone / back to one"), ("S", "save a screenshot"),
                ("G", "edit your activity categories"), ("I", "injuries: add / edit / delete"),
                ("Shift + drag", "mark an injury period on a chart"), ("H", "show / hide this help"), ("Esc", "quit")]
        w, h = self.screen.get_size()
        box = pygame.Rect(0, 0, 560, 22 * len(tips) + 40)
        box.center = (w // 2, h // 2)
        shade = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(shade, (15, 23, 42, 90), pygame.Rect(0, 0, w, h))
        self.screen.blit(shade, (0, 0))
        pygame.draw.rect(self.screen, PANEL, box, border_radius=12)
        pygame.draw.rect(self.screen, BORDER, box, 1, border_radius=12)
        y = box.top + 20
        for k, v in tips:
            if not v:
                self.text(k.upper(), (box.left + 24, y), self.f_small, MUTED)
            else:
                self.text(k, (box.left + 24, y), self.f_bold)
                self.text(v, (box.left + 210, y), self.f_med, MUTED)
            y += 22

    def draw_sidebar(self) -> None:
        _, h = self.screen.get_size()
        pygame.draw.rect(self.screen, SIDEBAR, (0, 0, SIDEBAR_W, h))
        self.text("Garmin Stats", (PAD, 16), self.f_big)
        if self.people:
            sub = f"Comparing {len(self.people)} athletes"
        else:
            sub = f"{self.selected[0]} · {len(self.df)} activities"
        self.text(sub, (PAD, 46), self.f_small, MUTED)
        n_inj = len([x for x in self.inj["injuries"] if x["person"] in self.selected])
        il = self.text(f"Injuries ({n_inj})  ·  I to edit" if n_inj else "+ Add injury  (I)", (PAD, 64),
                       self.f_small, RED if n_inj else BLUE)
        self.buttons.append((il.inflate(8, 6), "injuries", ("injuries", None)))
        y = 90
        mouse = pygame.mouse.get_pos()
        if len(self.athletes) > 1:
            self.text("ATHLETES", (PAD, y), self.f_small, MUTED)
            y += 20
            per = self.all_df["person"].value_counts()
            for name in self.athletes:
                r = pygame.Rect(PAD - 6, y, SIDEBAR_W - 2 * PAD + 12, 26)
                on = name in self.selected
                if r.collidepoint(mouse):
                    pygame.draw.rect(self.screen, HILITE, r, border_radius=6)
                box = pygame.Rect(r.left + 8, r.centery - 7, 14, 14)
                pygame.draw.rect(self.screen, BLUE if on else PANEL, box, border_radius=3)
                pygame.draw.rect(self.screen, BLUE if on else BORDER, box, 1, border_radius=3)
                if on:
                    pygame.draw.lines(self.screen, PANEL, False,
                                      [(box.left + 3, box.centery), (box.left + 6, box.bottom - 4),
                                       (box.right - 3, box.top + 3)], 2)
                self.text(name, (box.right + 8, r.centery), self.f_bold if on else self.f_med,
                          INK if on else MUTED, "midleft")
                self.text(str(int(per.get(name, 0))), (r.right - 10, r.centery), self.f_small, MUTED, "midright")
                self.buttons.append((r, name, ("athlete", name)))
                y += 28
            y += 8
        grouped = self.cats.group and self.cats.items
        self.text("CATEGORIES" if grouped else "SPORTS", (PAD, y), self.f_small, MUTED)
        eb = self.text("Edit categories", (SIDEBAR_W - PAD, y), self.f_small, BLUE, "topright")
        self.buttons.append((eb.inflate(8, 6), "edit", ("editor", None)))
        y += 20
        # sports list: scrolls with the mouse wheel when there are more than fit
        top, bottom = y, h - 34
        self._sports_view = (top, bottom)
        row = 28
        self.side_scroll = max(0, min(self.side_scroll, len(self.sports) * row - (bottom - top)))
        self.screen.set_clip(pygame.Rect(0, top, SIDEBAR_W, bottom - top))
        for i, s in enumerate(self.sports):
            ry = top + i * row - self.side_scroll
            if ry + row < top or ry > bottom:
                continue
            n = (len(self.df) if s == "All sports" else
                 self.health["date"].dt.normalize().nunique() if s == HEALTH else int(self.counts[s]))
            r = pygame.Rect(PAD - 6, ry, SIDEBAR_W - 2 * PAD + 12, row - 2)
            active = i == self.sport_i
            if active or (r.collidepoint(mouse) and top <= mouse[1] <= bottom):
                pygame.draw.rect(self.screen, BLUE if active else HILITE, r, border_radius=6)
            off = s in self.hidden
            col = PANEL if active else (MUTED if off else INK)
            tx = r.left + 10
            visible_row = ry >= top - row // 2 and ry + row <= bottom + row // 2
            if s not in ("All sports", HEALTH):  # show / hide checkbox
                box = pygame.Rect(r.left + 8, r.centery - 7, 14, 14)
                edge = PANEL if active else (BORDER if off else BLUE)
                pygame.draw.rect(self.screen, edge, box, 1, border_radius=3)
                if not off:
                    pygame.draw.lines(self.screen, edge, False, [(box.left + 3, box.centery),
                                      (box.left + 6, box.bottom - 4), (box.right - 3, box.top + 3)], 2)
                if visible_row:
                    self.buttons.append((box.inflate(8, 8), s, ("toggle", s)))
                tx = box.right + 8
            self.text(s, (tx, r.centery), self.f_bold if active else self.f_med, col, "midleft")
            self.text(str(n), (r.right - 10, r.centery), self.f_small, PANEL if active else MUTED, "midright")
            if visible_row:
                self.buttons.append((r.clip(pygame.Rect(0, top, SIDEBAR_W, bottom - top)), s, ("sport", i)))
        self.screen.set_clip(None)
        more = len(self.sports) * row - (bottom - top) - self.side_scroll
        hint = "scroll for more sports · H: help" if more > 0 else "H: help & shortcuts"
        self.text(hint, (PAD, h - 24), self.f_small, MUTED)

    def health_stats(self) -> list[tuple[str, str, str]]:
        """Averages over the days on screen, vs the period of the same length before."""
        h = self.health
        d = to_days(h["date"]) + 0.5
        span = self.x1 - self.x0
        cur, prev = h[(d >= self.x0) & (d <= self.x1)], h[(d >= self.x0 - span) & (d < self.x0)]

        def chg(col, higher_better=True):
            a, b = cur[col].mean(), prev[col].mean() if col in prev else np.nan
            if not (np.isfinite(a) and np.isfinite(b)) or not b:
                return ""
            pct = (a - b) / b * 100
            return f"{pct:+.0f}%" if higher_better else f"{pct:+.0f}% "  # trailing space: lower is better
        if self.people:
            out = []
            for p in self.people:
                c = cur[cur["person"] == p]
                sleep = ga.fmt_dur(c["sleep_h"].mean()) if "sleep_h" in c and c["sleep_h"].notna().any() else "–"
                hrv = f"  ·  HRV {c['hrv'].mean():.0f}" if "hrv" in c and c["hrv"].notna().any() else ""
                out.append((f"{p}{hrv}", sleep, ""))
            return out
        out = []
        for col, key in (("sleep_h", "Sleep"), ("sleep_score", "Sleep score"), ("hrv", "HRV"),
                         ("resting_hr", "Resting HR"), ("steps", "Steps / day"), ("spo2", "Pulse ox")):
            if col in cur and cur[col].notna().any():
                label, fmt = ga.HEALTH_LABELS[col]
                out.append((key, fmt(cur[col].mean()), chg(col, ga.HEALTH_HIGHER_BETTER[col])))
        return out

    def visible_stats(self) -> list[tuple[str, str, str]]:
        """Stats for the visible window, with change vs the previous window of equal length."""
        if self.sport == HEALTH:
            return self.health_stats()
        df = self.df if self.sport == "All sports" else self.df[self.df["sport"] == self.sport]
        hidden_sports = self.hidden - set(ga.ZONE_NAMES)
        if hidden_sports and (self.people or self.sport == "All sports"):
            group, _, _ = sport_groups(self.df)
            df = df[~group.loc[df.index].isin(hidden_sports)]  # tiles follow the legend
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
        if cur["max_heartrate"].notna().any():
            out.append(("Max HR", f"{cur['max_heartrate'].max():.0f} bpm", ""))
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
                good = c.startswith("+") != c.endswith(" ")  # a trailing space marks "lower is better"
                self.text(c, (r.right - 8, r.top + 8), self.f_small, GREEN if good else RED, "topright")
        note = "Change vs the previous period of the same length"
        if self.people:
            note = ("Average sleep (and HRV) for the days on screen" if self.sport == HEALTH else
                    ("Distance" if self.sport == "All sports" or ga.has_distance(
                self.df[self.df["sport"] == self.sport]) else "Training time") + \
                " in the period on screen · change vs the previous period of the same length")
            if self.hidden - set(ga.ZONE_NAMES):
                note += "  ·  excluding " + ", ".join(sorted(self.hidden - set(ga.ZONE_NAMES)))
        elif self.sport == "All sports" and self.hidden - set(ga.ZONE_NAMES):
            note += "  ·  excluding " + ", ".join(sorted(self.hidden - set(ga.ZONE_NAMES)))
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
        area = self.plot_area()
        r = self.plot_rect()
        frame = area.inflate(72, 78).move(-28, 4)
        pygame.draw.rect(self.screen, PANEL, frame, border_radius=10)
        pygame.draw.rect(self.screen, BORDER, frame, 1, border_radius=10)
        self.text(c.title, (area.left, area.top - 30), self.f_title)
        # legend
        if c.multi:
            self.draw_sport_legend()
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
            injuries = self.panel_injuries(i)
            self.draw_injury_bands(injuries, pr)
            for l in c.layers:
                if l.panel == i and self.shown(l):
                    self.draw_layer(l, pr, lo, hi)
            self.draw_injury_labels(injuries, pr)
            if self.sel_drag and self.sel_drag["panel"] == i:
                a, b = sorted((self.sel_drag["x0"], self.sel_drag["x1"]))
                xa, xb = float(self.sx(a, pr)), float(self.sx(b, pr))
                band = pygame.Surface((max(1, int(xb - xa)), pr.height), pygame.SRCALPHA)
                band.fill((37, 99, 235, 50))
                self.screen.blit(band, (xa, pr.top))
                self.text(f"{from_days(a):%d %b} - {from_days(b):%d %b %Y}  (release to add an injury)",
                          (xa + 4, pr.top + 4), self.f_small, BLUE)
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
        if c.note:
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
        what = "days" if self.sport == HEALTH else "activities"
        return f"{count} {what} on screen" if count else ""

    def draw_sport_legend(self) -> None:
        """Clickable chip per sport (click to hide/show it)."""
        chips, _ = self.legend_layout()
        mouse = pygame.mouse.get_pos()
        for g, col, chip in chips:
            off = g in self.hidden
            pygame.draw.rect(self.screen, HILITE if chip.collidepoint(mouse) else PANEL, chip, border_radius=11)
            pygame.draw.rect(self.screen, BORDER if off else col, chip, 1, border_radius=11)
            dot = (chip.left + 12, chip.centery)
            if off:
                pygame.draw.circle(self.screen, BORDER, dot, 5, 2)
            else:
                pygame.draw.circle(self.screen, col, dot, 5)
            self.text(g, (chip.left + 22, chip.centery), self.f_small, BORDER if off else INK, "midleft")
            self.buttons.append((chip, g, ("toggle", g)))  # handled by toggle_hidden (saved)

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
                col = BLUE if xd == current_week and l.width >= 5 else l.color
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
        kind = row["sport"] if row.get("garmin_sport", row["sport"]) == row["sport"] else \
            f"{row['garmin_sport']} ({row['sport']})"
        lines = [f"{row['name']}", f"{who}{row['date']:%a %d %b %Y, %H:%M}  ·  {kind}"]
        parts = []
        if row["km"] > 0.05:
            parts.append(f"{row['km']:.2f} km")
        parts.append(ga.fmt_dur(row["hours"]))
        if row["km"] > 0.05 and row["average_speed"] > 0:
            parts.append(ga.fmt_pace(row["pace"]) if row["sport"] in ga.PACE_SPORTS else f"{row['kmh']:.1f} km/h")
        lines.append("   ".join(parts))
        extra = []
        for col, f in (("average_heartrate", "HR {:.0f} avg"), ("max_heartrate", "{:.0f} max"),
                       ("training_load", "Load {:.0f}"),
                       ("aerobic_te", "TE {:.1f}"), ("weighted_average_watts", "{:.0f} W"),
                       ("total_elevation_gain", "Elev {:.0f} m")):
            v = row[col]
            if pd.notna(v) and v:
                extra.append(f.format(v))
        if extra:
            lines.append("   ".join(extra))
        zones = ga.zone_split(row)
        if zones:
            lines.append("Zones  " + zones)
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
            self.text("Hover over a day to see its values." if self.sport == HEALTH else
                      "Click an activity on the chart to pin its details here.",
                      (r.left + 14, r.centery), self.f_med, MUTED, "midleft")
            return
        lines = self.activity_lines(self.pinned)
        zones = next((l for l in lines if l.startswith("Zones  ")), "")
        details = [l for l in lines[1:] if l != zones]
        self.text(lines[0], (r.left + 14, r.top + 9), self.f_bold)
        self.text("   ·   ".join(details), (r.left + 14, r.top + 33), self.f_med, MUTED)
        if zones:
            self.text("HR zones:  " + zones[len("Zones  "):], (r.left + 14, r.top + 55), self.f_med, MUTED)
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
                best = (dist[k], pts.rows[m][k] if pts.rows is not None else None, pts.y[m][k],
                        (float(xs[k]), float(ys[k])))
        if best is not None and best[1] is None:  # a daily health value
            _, _, val, xy = best
            day = from_days(self.x0 + (xy[0] - r.left) / r.width * (self.x1 - self.x0))
            who = f"{c.panels[pi]}  ·  " if c.panels and len(c.panels) > 1 else ""
            lines = [f"{who}{day:%a %d %b %Y}", f"{tab_label(c.title)}: {c.fmt(val)}"]
            lines += self.injury_hover_lines(pi, self.x0 + (xy[0] - r.left) / r.width * (self.x1 - self.x0))
            self.hover = (pos, lines, xy, None)
            return
        if best is not None:
            _, idx, val, xy = best
            lines = self.activity_lines(idx)
            lines.insert(1, f"{tab_label(c.title)}: {c.fmt(val)}")
            lines += self.injury_hover_lines(pi, self.x0 + (xy[0] - r.left) / r.width * (self.x1 - self.x0))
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
                lines[0] = (f"{who}Week of {from_days(l.x[k] - 3.5):%d %b %Y}" if l.width >= 5
                            else f"{who}{from_days(l.x[k] - 0.5):%a %d %b %Y}")
                snap_x = float(self.sx(l.x[k], r))
                cols = self.stack_cols(l)
                for j in cols:
                    if l.stack[k, j] > 0:
                        lines.append(f"{l.labels[j]}: {c.fmt(l.stack[k, j])}")
                lines.append(f"Total: {c.fmt(l.stack[k, cols].sum() if cols else 0)}")
                continue
            if l.kind == "bars":
                lines[0] = (f"{who}Week of {from_days(l.x[k] - 3.5):%d %b %Y}" if l.width >= 5
                            else f"{who}{from_days(l.x[k] - 0.5):%a %d %b %Y}")
                snap_x = float(self.sx(l.x[k], r))
            name = l.label or "value"
            lines.append(f"{name}: {c.fmt(l.y[k])}")
        inj = self.injury_hover_lines(pi, xd)
        if len(lines) > 1 or inj:
            self.hover = (pos, lines + inj, (snap_x if snap_x is not None else pos[0], None), None)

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
        if self.editor is not None:
            return self.editor_event(ev)
        if self.inj_editor is not None:
            return self.injury_event(ev)
        if self.show_help and ev.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
            self.show_help = False
            return True  # any key or click closes the help
        if ev.type == pygame.KEYDOWN:
            k = ev.key
            if k in (pygame.K_ESCAPE, pygame.K_q):
                return False
            if k == pygame.K_h:
                self.show_help = True
                return True
            if k == pygame.K_DOWN:
                self.select(sport_i=self.sport_i + 1)
                self.scroll_to_sport()
            elif k == pygame.K_UP:
                self.select(sport_i=self.sport_i - 1)
                self.scroll_to_sport()
            elif k == pygame.K_RIGHT:
                self.select(chart_i=self.chart_i + 1)
            elif k == pygame.K_LEFT:
                self.select(chart_i=self.chart_i - 1)
            elif k == pygame.K_s:
                self.screenshot()
            elif k == pygame.K_a:
                self.hidden.clear()
                self.save_hidden()
            elif k == pygame.K_g:
                self.open_editor()
            elif k == pygame.K_i:
                self.open_injuries()
            elif k == pygame.K_c and len(self.athletes) > 1:
                self.selected = self.athletes[:1] if len(self.selected) > 1 else list(self.athletes)
                self.apply_selection()
            elif pygame.K_1 <= k <= pygame.K_5:
                self.set_range(k - pygame.K_1)
        elif ev.type == pygame.MOUSEWHEEL and pygame.mouse.get_pos()[0] < SIDEBAR_W:
            self.side_scroll = max(0, self.side_scroll - ev.y * 28)  # scroll the sports list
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
                        self.toggle_hidden(val)
                    elif kind == "editor":
                        self.open_editor()
                    elif kind == "injuries":
                        self.open_injuries()
                    elif kind == "athlete":
                        self.toggle_athlete(val)
                    return True
            if self.plot_rect().collidepoint(ev.pos) and pygame.key.get_mods() & pygame.KMOD_SHIFT:
                pi = self.panel_at(ev.pos)
                if pi is not None:
                    d = self.x_at(ev.pos[0])
                    self.sel_drag = {"panel": pi, "x0": d, "x1": d}
                return True
            if self.plot_rect().collidepoint(ev.pos):
                now = time.time()
                if now - self.last_click < 0.35:
                    self.set_range(len(RANGES) - 1)
                self.last_click = now
                self.dragging, self.drag_moved = True, 0
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3:
            for rect, _, action in self.buttons:
                if rect.collidepoint(ev.pos) and action[0] == "athlete":
                    self.toggle_athlete(action[1], solo=True)
                    break
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.sel_drag:
            sd, self.sel_drag = self.sel_drag, None
            a, b = sorted((sd["x0"], sd["x1"]))
            person = self.panel_person(sd["panel"])
            self.open_injuries(new={"person": person or self.selected[0],
                                    "start": f"{from_days(a):%Y-%m-%d}",
                                    "end": f"{from_days(max(a, b - 0.5)):%Y-%m-%d}" if b - a >= 1 else ""})
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            if self.dragging and self.drag_moved < 4 and self.hover and self.hover[2] and self.hover[2][1] is not None:
                # it was a click on a point -> pin it
                self.pin_hovered(ev.pos)
            self.dragging = False
        elif ev.type == pygame.MOUSEMOTION and self.sel_drag:
            self.sel_drag["x1"] = self.x_at(ev.pos[0])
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

    def scroll_to_sport(self) -> None:
        top, bottom = self._sports_view
        y = self.sport_i * 28
        if y < self.side_scroll:
            self.side_scroll = y
        elif y + 28 > self.side_scroll + (bottom - top):
            self.side_scroll = y + 28 - (bottom - top)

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
    ap.add_argument("--person", help="start with one athlete selected, e.g. --person alice")
    ap.add_argument("--compare", nargs="*", metavar="NAME",
                    help="start comparing these athletes (no names = everyone)")
    args = ap.parse_args()
    # Load every athlete with downloaded data; the sidebar switches between them.
    df, athletes = ga.load_people(None, min_people=1)
    health = ga.load_health_people(athletes)  # sleep, HRV, steps... (empty if never synced)
    if args.compare is not None:
        names = args.compare or athletes
        start = [a for a in athletes if any(ga.slug(n) in (ga.slug(a), "me" if a == ga.display_name(None) else "")
                                            for n in names)] or athletes
    elif args.person:
        start = [a for a in athletes if ga.slug(args.person) in
                 (ga.slug(a), "me" if a == ga.display_name(None) else "")]
        if not start:
            sys.exit(f"No data for {args.person}. Athletes with data: {', '.join(athletes)}")
    else:
        start = athletes[:1]  # you first; tick others in the sidebar (or press C to compare everyone)
    Viewer(df, athletes, start, health).run()


if __name__ == "__main__":
    main()
