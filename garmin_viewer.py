#!/usr/bin/env python3
"""
Garmin Stats Viewer - interactive pygame graphs
===============================================

Reads the activities downloaded by garmin_analyser.py (data/activities.json)
and shows them as interactive charts.

    python garmin_viewer.py            (run `python garmin_analyser.py sync` first)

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


TAB_LABELS = {
    "Fitness & fatigue": "Fitness", "Weekly training time - all sports": "Time / week",
    "Weekly distance - all sports": "Distance / week", "Weekly distance": "Distance / week",
    "Weekly training time": "Time / week", "Pace (faster = higher)": "Pace", "Average speed": "Speed",
    "Distance per activity": "Distance", "Aerobic efficiency (higher is better)": "Efficiency",
    "Session length": "Duration", "Average heart rate": "Heart rate",
    "Training load per activity": "Load", "Power": "Power", "VO2 max estimate": "VO2 max",
}


def tab_label(title: str) -> str:
    return TAB_LABELS.get(title, title.split(" (")[0])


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
        charts.append(weekly_chart(df, "hours", "Weekly training time - all sports", "h", ga.fmt_dur))
        charts.append(weekly_chart(df, "km", "Weekly distance - all sports", "km", lambda v: f"{v:.1f} km"))
        return charts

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
    def __init__(self, df: pd.DataFrame):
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
        self.sport_i = 1 if len(self.sports) > 1 else 0
        self.chart_i = 0
        self.range_i = 2
        self.cache: dict[str, list[Chart]] = {}
        self.hover = None        # (screen_pos, lines, highlight_xy)
        self.pinned = None       # frame row index of a clicked activity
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
            self.cache[self.sport] = build_charts(self.df, self.sport)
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

    def y_range(self) -> tuple[float, float]:
        ys = []
        for l in self.chart.layers:
            m = (l.x >= self.x0) & (l.x <= self.x1)
            ys.append(l.y[m])
            if l.y2 is not None:
                ys.append(l.y2[m])
        ys = np.concatenate(ys) if ys else np.array([])
        ys = ys[np.isfinite(ys)]
        if not len(ys):
            return 0.0, 1.0
        if len(ys) > 20 and self.chart.layers[0].kind == "points":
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
        self.text(f"{len(self.df)} activities", (PAD, 46), self.f_small, MUTED)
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
            if y > h - 150:
                break
        tips = ["wheel: zoom   drag: pan", "click point: details", "Left/Right: chart",
                "Up/Down: sport",
                "1-5 range   S screenshot"]
        for j, t in enumerate(tips):
            self.text(t, (PAD, h - 20 - (len(tips) - j) * 19), self.f_small, MUTED)

    def visible_stats(self) -> list[tuple[str, str, str]]:
        """Stats for the visible window, with change vs the previous window of equal length."""
        df = self.df if self.sport == "All sports" else self.df[self.df["sport"] == self.sport]
        d = to_days(df["date"])
        span = self.x1 - self.x0
        cur = df[(d >= self.x0) & (d <= self.x1)]
        prev = df[(d >= self.x0 - span) & (d < self.x0)]

        def chg(a, b):
            if not b:
                return ""
            return f"{(a - b) / b * 100:+.0f}%"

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
            self.text(k.upper(), (r.left + 10, r.top + 8), self.f_small, MUTED)
            self.text(v, (r.left + 10, r.top + 26), self.f_big)
            if c:
                good = c.startswith("+")
                self.text(c, (r.right - 8, r.top + 8), self.f_small, GREEN if good else RED, "topright")
        self.text("Change vs the previous period of the same length", (x, 78), self.f_small, MUTED)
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

    def draw_plot(self) -> None:
        c = self.chart
        r = self.plot_rect()
        frame = r.inflate(72, 78).move(-28, 4)
        pygame.draw.rect(self.screen, PANEL, frame, border_radius=10)
        pygame.draw.rect(self.screen, BORDER, frame, 1, border_radius=10)
        self.text(c.title, (r.left, r.top - 30), self.f_title)
        # legend
        lx = r.right
        for l in reversed(c.layers):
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

        lo, hi = self.y_range()
        # grid + y labels
        for v in nice_ticks(lo, hi):
            y = float(self.sy(v, r, lo, hi))
            if r.top - 1 <= y <= r.bottom + 1:
                pygame.draw.line(self.screen, GRID, (r.left, y), (r.right, y))
                self.text(c.fmt(v).replace("/km", ""), (r.left - 8, y), self.f_small, MUTED, "midright")
        # x labels
        ticks, fmt = date_ticks(self.x0, self.x1)
        for t in ticks:
            x = float(self.sx(t, r))
            if r.left <= x <= r.right:
                pygame.draw.line(self.screen, GRID, (x, r.bottom), (x, r.bottom + 5))
                self.text(from_days(t).strftime(fmt), (x, r.bottom + 8), self.f_small, MUTED, "midtop")
        pygame.draw.line(self.screen, BORDER, r.bottomleft, r.bottomright)
        if c.unit:
            self.text(c.unit, (r.left - 8, r.top - 8), self.f_small, MUTED, "bottomright")

        self.screen.set_clip(r.inflate(10, 10))
        for l in c.layers:
            self.draw_layer(l, r, lo, hi)
        # pinned activity marker
        if self.pinned is not None and self.pinned in c.frame.index:
            for l in c.layers:
                if l.kind == "points" and l.rows is not None and self.pinned in l.rows:
                    k = int(np.where(l.rows == self.pinned)[0][0])
                    p = (float(self.sx(l.x[k], r)), float(self.sy(l.y[k], r, lo, hi)))
                    pygame.draw.circle(self.screen, ORANGE, p, 8, 2)
        if self.hover and self.hover[2]:
            hx, hy = self.hover[2]
            pygame.draw.line(self.screen, BORDER, (hx, r.top), (hx, r.bottom))
            if hy is not None:
                pygame.draw.circle(self.screen, ORANGE, (hx, hy), 6)
                pygame.draw.circle(self.screen, PANEL, (hx, hy), 6, 2)
        self.screen.set_clip(None)
        if c.note:
            self.text(c.note, (r.left, r.bottom + 28), self.f_small, MUTED)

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
        elif l.kind == "band" and l.y2 is not None:
            y2 = self.sy(l.y2[m], r, lo, hi)
            pts = list(zip(xs.tolist(), ys.tolist())) + list(zip(xs[::-1].tolist(), y2[::-1].tolist()))
            if len(pts) >= 3:
                surf = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
                pygame.draw.polygon(surf, (*l.color, 28), pts)
                self.screen.blit(surf, (0, 0))

    def activity_lines(self, idx) -> list[str]:
        row = self.df.loc[idx]
        lines = [f"{row['name']}", f"{row['date']:%a %d %b %Y, %H:%M}  ·  {row['sport']}"]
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
        r = self.plot_rect()
        if not r.collidepoint(pos):
            return
        c = self.chart
        lo, hi = self.y_range()
        xd = self.x0 + (pos[0] - r.left) / r.width * (self.x1 - self.x0)
        pts = next((l for l in c.layers if l.kind == "points"), None)
        if pts is not None:
            m = (pts.x >= self.x0) & (pts.x <= self.x1)
            if m.any():
                xs, ys = self.sx(pts.x[m], r), self.sy(pts.y[m], r, lo, hi)
                dist = np.hypot(xs - pos[0], ys - pos[1])
                k = int(np.argmin(dist))
                if dist[k] < 14:
                    idx = pts.rows[m][k]
                    lines = self.activity_lines(idx)
                    lines.insert(1, f"{c.title.split(' (')[0]}: {c.fmt(pts.y[m][k])}")
                    self.hover = (pos, lines, (float(xs[k]), float(ys[k])))
                    return
        # bars / lines: read values at the cursor date
        lines = [from_days(xd).strftime("%a %d %b %Y")]
        snap_x = None
        for l in c.layers:
            if l.kind not in ("bars", "line") or not len(l.x):
                continue
            k = int(np.argmin(np.abs(l.x - xd)))
            if abs(l.x[k] - xd) > max(l.width, 4):
                continue
            if l.kind == "bars":
                lines[0] = f"Week of {from_days(l.x[k] - 3.5):%d %b %Y}"
                snap_x = float(self.sx(l.x[k], r))
            name = l.label or "value"
            lines.append(f"{name}: {c.fmt(l.y[k])}")
        if len(lines) > 1:
            self.hover = (pos, lines, (snap_x if snap_x is not None else pos[0], None))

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
        r = self.plot_rect()
        lo, hi = self.y_range()
        pts = next((l for l in self.chart.layers if l.kind == "points"), None)
        if pts is None:
            return
        m = (pts.x >= self.x0) & (pts.x <= self.x1)
        xs, ys = self.sx(pts.x[m], r), self.sy(pts.y[m], r, lo, hi)
        k = int(np.argmin(np.hypot(xs - pos[0], ys - pos[1])))
        self.pinned = pts.rows[m][k]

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
    ga.load_dotenv()
    acts = ga.load_cache()
    if not acts:
        sys.exit("No activities found in data/activities.json.\n"
                 "Run `python garmin_analyser.py sync` first.")
    df = ga.to_frame(acts)
    Viewer(df).run()


if __name__ == "__main__":
    main()
