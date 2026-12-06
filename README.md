# Garmin Analysis

Analyse your own Garmin Connect training data in Python. The scripts download your activities through Garmin's official **Personal API**, compare your latest performance with your history, and present it two ways:

- **An HTML report:** latest activity compared with your 90-day and all-time medians, recent form, records, training load and trend charts.
- **An interactive pygame viewer** where you hover, click, zoom and pan through every stat.

![Interactive viewer: pace chart](docs/viewer-pace.png)
<sub>Screenshots use sample data.</sub>

---

## Features

**Latest vs history.** For each sport, your most recent activity is compared with your 90-day median and your all-time median, with a percentile rank. It covers:
- distance, moving time and pace or speed
- heart rate, efficiency (metres per heartbeat) and elevation
- power, Garmin training load, aerobic training effect and VO2 max

**Recent form.** The last 4 weeks are compared with the previous 4 weeks and the same 4 weeks last year.

**Training load.** Fitness (42-day) against fatigue (7-day), with the acute:chronic ratio and a status from *recovering* to *spike*.

**Trends.** Charts of weekly volume, pace or speed, aerobic efficiency, heart rate, power and VO2 max, and how this year compares with previous years.

**Records.** Longest, most climbing, fastest over 5/10/21.1 km (runs) or 20/50/100 km (rides), and best efficiency.

**Sports without distance.** HIIT, strength and yoga are shown by time, heart rate and training load instead of pace.

**Incremental sync.** The first run downloads your full history. After that, only new activities are fetched.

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

2. **Add the key to a `.env` file** in the project folder:

   ```bash
   cp .env.example .env        # Windows: copy .env.example .env
   ```

   ```ini
   GARMIN_API_KEY=your-key-here
   ```

3. **Check that it works:**

   ```bash
   python garmin_analyser.py check
   ```

   You should see your latest activity. The script swaps the key for a 24-hour access token and renews it automatically, so there's no OAuth step.

## Usage

### Download data and build the report

```bash
python garmin_analyser.py               # sync new activities + write report.html
python garmin_analyser.py run --open    # same, then open the report in your browser
```

| Command | What it does |
|---|---|
| `check` | Tests your API key and shows your latest activity |
| `sync` | Downloads new activities to `data/activities.json` |
| `sync --full` | Downloads your whole history again |
| `report` | Builds `report.html` from the downloaded data, without an API call |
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
python garmin_viewer.py
```

| Control | Action |
|---|---|
| Hover | Shows the value and activity under the cursor |
| Click a point | Pins the activity's full details |
| Mouse wheel | Zooms in or out around the cursor |
| Drag | Pans through time |
| Double-click | Shows all history |
| `1`–`5` | Sets the range: 3M / 6M / 1Y / 2Y / All |
| `↑` `↓` | Changes the sport |
| `←` `→` | Changes the chart |
| `S` | Saves a screenshot |
| `Esc` | Quits |

The stat tiles at the top always describe the period on screen. Each tile also shows the change compared with the period of the same length just before it.

---

## Project structure

```
Garmin_analysis/
├── garmin_analyser.py   # API client, sync, analysis and HTML report
├── garmin_viewer.py     # interactive pygame charts
├── requirements.txt
├── .env.example         # template for your API key
├── .gitignore
├── docs/                # README screenshots
└── data/                # created on first run (not committed)
    ├── activities.json  # your downloaded activities
    └── token.json       # cached 24-hour access token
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
| `pygame is not installed` | Run `pip install -r requirements.txt` |

## Disclaimer

This is a personal project. It is not affiliated with or endorsed by Garmin. It uses the official Garmin Connect Personal API, which only gives read access to your own account. The training-load figures are guides, not medical advice.
