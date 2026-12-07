# Garmin Analysis

Analyse your own Garmin Connect training data in Python. The scripts download your activities through Garmin's official **Personal API**, compare your latest performance with your history, and present it two ways:

- **An HTML report:** latest activity compared with your 90-day and all-time medians, recent form, records, training load and trend charts.
- **An interactive pygame viewer** where you hover, click, zoom and pan through every stat.

![Interactive viewer: pace chart](docs/viewer-pace.png)
<sub>Screenshots use sample data.</sub>

---

## Features

**Latest vs history.** For each sport, your most recent activity is compared with your 90-day median and your all-time median, with a percentile rank. It covers:
- distance, time and pace or speed
- average and **max heart rate**, efficiency (metres per heartbeat) and elevation
- power, Garmin training load, aerobic training effect and VO2 max

**Health.** Sleep (with stages and score), HRV, resting HR, steps, pulse ox, VO2 max, body battery and stress, as daily charts in the viewer and summaries in the reports.

**Injuries.** Mark injury periods with notes in the viewer, and they're shaded on every chart and listed in the reports.

**Heart rate.** Average and max HR for every activity, plus weekly time in Garmin's five **heart-rate zones** (Z1 Warm up to Z5 Maximum) and each activity's own zone split.

**Recent form.** The last 4 weeks are compared with the previous 4 weeks and the same 4 weeks last year.

**Training load.** Fitness (42-day) against fatigue (7-day), with the acute:chronic ratio and a status from *recovering* to *spike*.

**Trends.** Charts of weekly volume, pace or speed, aerobic efficiency, heart rate, power and VO2 max, and how this year compares with previous years.

**Records.** Longest, most climbing, fastest over 5/10/21.1 km (runs) or 20/50/100 km (rides), and best efficiency.

**Every sport, as Garmin records it.** Custom activities like Dance, Wakeboarding, Handstands or Gym show up as their own sports, with the place name removed. Nothing is mapped or grouped.

**All sports on one chart.** In the viewer, every activity is colour-coded by sport, with a legend you can click to show or hide each one.

**Compare people.** Put two or more people's data side by side. You get a comparison report that highlights who's best on each metric, and the viewer can show everyone on the same charts, one colour per person.

**Sports without distance.** HIIT, strength and yoga are shown by time, heart rate and training load instead of pace.

**Incremental sync.** The first run downloads your full history. After that, only new activities are fetched.

![Interactive viewer: all sports colour-coded](docs/viewer-all-sports.png)

![Interactive viewer: fitness & fatigue](docs/viewer-fitness.png)

---

## Requirements

- Python 3.10 or later
- A Garmin Connect account
- A **Garmin Connect Personal API key**, which is free and needs no approval

## Installation

```bash
git clone https://github.com/johnstinson99/Garmin_analysis.git
cd Garmin_analysis

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

## Setup

1. **Create a Personal API key.** Sign in to Garmin Connect and open
   <https://connect.garmin.com/app/settings/personalApiToken>.
   Create a key, accept the terms and choose an expiry date.
   Copy the key straight away, because Garmin only shows it once.

2. **Add the key to a `.env` file** in the project folder, under your name:

   ```bash
   cp .env.example .env        # Windows: copy .env.example .env
   ```

   ```ini
   GARMIN_API_KEY_JOHN=your-key-here
   ```

3. **Check that it works:**

   ```bash
   python garmin_analyser.py check
   ```

   You should see your latest activity. The script swaps the key for a 24-hour access token and renews it automatically, so there's no OAuth step.

## Usage

### Download data and build the reports

```bash
python garmin_analyser.py               # everyone with a key: sync + report, then compare.html
python garmin_analyser.py run --open    # same, then open the comparison in your browser
python garmin_analyser.py --person alice   # just one person
```

With no `--person`, `check`, `sync` and `run` work through **everyone with a key in `.env`**, and `report` covers everyone with downloaded data. If one person's key fails, the others still run. Reports are `report.html` for you and `report_<name>.html` for everyone else. When two or more people have data, `run` also writes `compare.html`.

| Command | What it does |
|---|---|
| `check` | Tests your API key and shows your latest activity |
| `sync` | Downloads new activities to `data/activities.json` |
| `sync --full` | Downloads your whole history again |
| `report` | Builds `report.html` from the downloaded data, without an API call |
| `people` | Lists everyone with downloaded data |
| `sports` | Lists every sport (category) for each athlete, with activity counts and time |
| `health` | Downloads sleep, HRV, steps, resting HR, pulse ox, VO2 max, body battery and stress (`--probe` shows the raw fields) |
| `compare` | Writes `compare.html`, comparing two or more people |
| `run` | `sync` followed by `report`. This is the default when no command is given. |

Report options:

```bash
python garmin_analyser.py report --sport Run Ride    # choose sports (default: your 3 most frequent)
python garmin_analyser.py report --weeks 52          # weeks shown in the weekly chart
python garmin_analyser.py report --out my_report.html
```

Add `--debug` to any command to print every API request and response. Your key and token are masked.

### Interactive viewer

```bash
python garmin_viewer.py                    # every athlete with data, starting with you
python garmin_viewer.py --compare          # start by comparing everyone
python garmin_viewer.py --compare me alice # start by comparing just those two
python garmin_viewer.py --person alice     # start with Alice
```

![Viewer: athletes sidebar](docs/viewer-athletes.png)

If more than one athlete has data, the sidebar shows an **Athletes** list. Tick one athlete to see their own charts. Tick two or more to compare them, each in their own panel on the same scale. Right-click a name to show only that athlete, or press **C** to switch between comparing everyone and just you.

| Control | Action |
|---|---|
| `H` | Shows every mouse and keyboard shortcut |
| `G` | Opens the category editor |
| `I` | Opens the injuries list (add, edit, delete) |
| Shift + drag on a chart | Marks an injury period |
| Sidebar checkbox | Switches a category or sport on or off (saved) |
| Mouse wheel over the sidebar | Scrolls the sports list |
| Hover | Shows the value and activity under the cursor |
| Click a point | Pins the activity's full details |
| Mouse wheel | Zooms in or out around the cursor |
| Drag | Pans through time |
| Double-click | Shows all history |
| `1`–`5` | Sets the range: 3M / 6M / 1Y / 2Y / All |
| `↑` `↓` | Changes the sport |
| `←` `→` | Changes the chart |
| Click a sport in the legend | Hides or shows that sport (All sports charts) |
| `A` | Shows all sports again |
| Tick athletes | One shows their own charts; several shows a stacked comparison |
| Right-click an athlete | Shows only that athlete |
| `C` | Switches between comparing everyone and just you |
| `S` | Saves a screenshot |
| `Esc` | Quits |

**All sports** shows every activity on the same chart, colour-coded by sport. The weekly time and distance bars are stacked by sport, and duration, distance, heart rate, training load and efficiency are plotted per activity. Click a sport in the legend to hide it; the stat tiles then leave it out too.

The stat tiles at the top always describe the period on screen. Each tile also shows the change compared with the period of the same length just before it.

---

### Your own categories

Press **G**, or click **Edit categories** in the sidebar, to group Garmin sports into your own categories. For example, *Water sports* could hold Wakeboarding, Kayaking and Lap Swimming, and *Gym work* could hold Gym, Gymnastics, Handstands and Strength Training.

- **Create a category:** click **+ New**, type a name and press Enter. Then tick the sports that belong in it. Each sport can be in one category at a time; ticking it moves it there.
- **Change a category:** **Rename** or **Delete** it. Click its colour dot to change its colour.
- **Grouping on and off:** with **Charts by category: ON**, every chart, the legend and the sidebar use your categories. Sports you haven't put in a category are still shown on their own. Turn it **OFF** to see Garmin's sports again; your categories are kept.
- **Switch things off:** untick the checkbox next to any category or sport in the sidebar (or click it in a chart's legend) to hide it from the charts and totals.
- **Saved automatically** to `categories.json` next to the scripts, including what's switched off, and loaded every time the viewer opens.

Hovering over or pinning an activity shows both its Garmin sport and its category, for example *Wakeboarding (Water sports)*. The HTML reports still use Garmin's sports.

### Injuries

Mark injury periods so they show up on every chart. Each one appears as a red shaded band with its title, in the viewer and in the HTML reports.

- **Add one:** press **I**, or click **+ Add injury** / **Injuries (n)** in the sidebar, then **+ New**. Pick the athlete, then fill in a title, the start date, the end date (leave blank or click **Ongoing** if it isn't over) and any notes. Dates are `YYYY-MM-DD`. **Tab** moves between fields and **Enter** saves.
- **Quick way:** hold **Shift** and drag across a chart to select the period. The form opens with the athlete and dates filled in; just add a title and notes.
- **See the details:** hover over a band to see the injury, its dates and length, and your notes.
- **Edit or delete:** select an injury in the list. **Show on charts: ON/OFF** hides all the bands without deleting anything.
- **Where it appears:** each injury is only shown on its own athlete's charts. In compare mode that's their panel, and combined charts label it with their name.
- **Reports:** the HTML reports shade the same periods and list each athlete's injuries with your notes.

Injuries are saved in `injuries.json` next to the scripts and loaded every time. That file contains personal health notes, so it is listed in `.gitignore` and won't be pushed to GitHub.

## Health data: sleep, HRV, steps, pulse ox, VO2 max

Alongside activities, `sync` (and the plain `python garmin_analyser.py` run) also downloads each athlete's **daily health data**:

| Data | What you get |
|---|---|
| Sleep | Hours per night by stage (deep, light, REM, awake), and the sleep score |
| HRV | Overnight average, with Garmin's baseline range |
| Resting heart rate | Daily |
| Steps | Daily |
| Pulse ox (SpO2) | Overnight average and lowest |
| VO2 max | Garmin's daily estimate |
| Body battery, stress | Daily high/low, and average stress |

```bash
python garmin_analyser.py health              # health only, everyone with a key
python garmin_analyser.py health --days 730   # go further back (default 365 days)
python garmin_analyser.py sync --no-health    # activities only
```

- **Incremental:** the first run downloads the last year. After that, each sync only fetches the most recent days. Pulse ox needs one request per day, so it fills in 60 days per sync until it's complete.
- **Raw data is kept:** Garmin's raw responses are saved in `data/people/<name>/health_raw/`, so the app can be improved later without downloading again.
- **Viewer:** a **Health** entry appears in the sidebar under All sports, with tabs for Sleep, Sleep score, HRV, Resting HR, Steps, Body battery, Pulse ox, VO2 max and Stress.
  - Each tab shows daily values with a 7-day average.
  - The tiles show averages for the days on screen.
  - Compare mode gives each athlete their own panel, and injury bands show here too.
- **Reports:** each athlete's report gets a Health table (last 7 and 30 days compared with the 90 days before) and charts. The comparison report gets a side-by-side health table and overlaid 7-day trends.

**If a measure doesn't appear:** Garmin doesn't document the exact field names these endpoints return, so the app looks for each value under its likely names. Run

```bash
python garmin_analyser.py health --person john --probe
```

This fetches one request per data type and prints every field Garmin sent. Missing measures can then be matched from that output, and because the raw data is saved, nothing needs downloading again. A data type your watch or account doesn't support is simply skipped.

## Sports and custom activities

Sports are **Garmin's own categories, used exactly as recorded**. Nothing is renamed or merged:

- **Built-in activity types** keep Garmin's name: *Running*, *Walking*, *Hiking*, *Indoor Cycling*, *Lap Swimming*, *Badminton*, *HIIT* and so on.
- **Custom activities** (a profile you created on the watch, such as *Dance*, *Wakeboarding*, *Handstands*, *Gym* or *Gardening*) reach the API as type "Other", named after the profile. The sport is that name with Garmin's place prefix removed, using the activity's own `locationName`. For example *Windsor and Maidenhead Wakeboarding* becomes **Wakeboarding**, and *Dance* stays **Dance**.
- **Every sport is shown**, however few activities it has, and none are grouped. Each sport gets its own colour, the same in the viewer and the reports.
- **Time** is the activity's recorded duration. Non-GPS activities (dance, gym, handstands) report no "moving time", so duration is used for everything.

To list every sport for each athlete:

```bash
python garmin_analyser.py sports
```

## Comparing people

Each person needs their own data. The Personal API only gives access to the account that created the key, so there are two ways to add someone:

**A. They give you a Personal API key.** `.env` has one line per athlete, including you:

```ini
GARMIN_API_KEY_JOHN=johns-key        # JOHN becomes --person john
GARMIN_API_KEY_MATTHEW=matthews-key
GARMIN_NAME_MATTHEW=Matthew M        # optional display name
```

Each athlete's data is kept in `data/people/<name>/`. (A plain `GARMIN_API_KEY` is only used in a single-person setup with no named keys.)

Running `python garmin_analyser.py` then syncs and reports for all of them. Use `--person alice` to run for one person only.

**B. They send you their `activities.json` file.** They run `sync` on their own computer and send you `data/activities.json`. Save it as `data/people/alice/activities.json`. No key is needed for this.

Then:

```bash
python garmin_analyser.py people                     # who has data
python garmin_analyser.py compare --open             # everyone -> compare.html
python garmin_analyser.py compare --people me alice --sport Run
python garmin_viewer.py --compare                    # interactive, one colour per person
python garmin_viewer.py --compare me alice
python garmin_viewer.py --person alice               # view one other person on their own
```

`--person NAME` works with every command (`check`, `sync`, `report`, `run`).

**The comparison report** (`compare.html`) contains:
- a fitness chart for everyone, with each person's current load ratio
- weekly training time **stacked and coloured by sport, one panel per person, all on the same scale**
- for each sport, a table of last-4-weeks, 90-day and 12-month stats, with the best value in each row highlighted. This includes max HR and each person's share of time in every HR zone.
- weekly time in HR zones, one panel per person on the same scale
- the weekly distance panels, plus overlaid trend lines (one colour per person) for pace or speed, efficiency, heart rate and VO2 max

![Compare viewer: pace by person](docs/viewer-compare.png)

**The compare viewer** shows each person in **their own panel, stacked one above the other with the same axes**, so heights compare directly. Everything is **coloured by sport**: weekly bars are stacked by sport, and activity dots are in their sport's colour with a 90-day median line. The crosshair runs through every panel, so you can line up the same week. Click a sport in the legend to hide or show it in every panel. The tiles show each person's total for the period on screen.

> Only compare with people who've agreed to share their data. Everyone's files stay in `data/`, which is excluded from git.

## Project structure

```
Garmin_analysis/
├── garmin_analyser.py   # API client, sync, analysis and HTML report
├── garmin_viewer.py     # interactive pygame charts
├── requirements.txt
├── .env.example         # template for your API keys
├── categories.json      # your activity categories (created by the viewer)
├── injuries.json        # injury periods and notes (created by the viewer, not committed)
├── .gitignore
├── docs/                # README screenshots
└── data/                # created on first run (not committed)
    └── people/<name>/   # each athlete's activities.json, token.json and health_raw/ (sleep, HRV...)
```

## Privacy

Your API key, access token and activity data stay on your computer. `.gitignore` excludes `.env`, `data/`, `report.html` and `.venv/`, so they are never committed.

**Never commit your `.env` file.** If a key is ever pushed by mistake, revoke it in Garmin Connect and create a new one. Deleting the file afterwards isn't enough, because it stays in the git history.

## How the metrics work

| Metric | Definition |
|---|---|
| Efficiency | Average speed ÷ average heart rate, in metres per heartbeat. Rising efficiency at a similar effort means improving aerobic fitness. |
| Fitness / fatigue | Exponentially weighted averages of daily training load over 42 and 7 days |
| Load ratio | Fatigue ÷ fitness. Roughly 0.8–1.3 is a productive range; above 1.5 is a sharp spike. |
| Training load | Garmin's activity training load. When Garmin doesn't provide it, it is estimated from moving time. |
| Percentile | The share of your past activities of that sport that this one beats |

## Troubleshooting

| Problem | Fix |
|---|---|
| `Garmin rejected your API key (401)` | The key is mistyped, expired or revoked. Create a new one. |
| `No Garmin API key` | `.env` isn't in the project folder, or on Windows it's named `.env.txt` |
| A metric shows `–` | The activity didn't record it, for example HR without a strap or power without a meter |
| Network error | Check your internet, VPN or proxy, then re-run with `--debug` |
| A health measure is missing | Run `python garmin_analyser.py health --person <name> --probe` and check which fields Garmin returns |
| `pygame is not installed` | Run `pip install -r requirements.txt` |
| "…look like the same Garmin account" | Two keys in `.env` belong to the same account. Each Personal API key only reads the account that created it. |
| `garmin_analyser.py is out of date` | Replace both `.py` files from the same release |

## Disclaimer

This is a personal project. It is not affiliated with or endorsed by Garmin. It uses the official Garmin Connect Personal API, which only gives read access to your own account. The training-load figures are guides, not medical advice.
