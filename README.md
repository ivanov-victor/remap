# remap

`remap` helps keep each repository's `AGENTS.md` and project skills concise, accurate, and genuinely useful by learning from your past **Codex CLI** and **Antigravity CLI** sessions.

Instead of guessing what rules to write or letting instruction files go stale, `remap` looks at what actually happened during your coding sessions and suggests small, focused edits backed by real examples. Nothing is ever changed without your approval.

## Why use it

- **No blank-page guesswork:** Start a repository with no `AGENTS.md` at all and grow it from recurring friction points in real sessions.
- **Less repetition:** Spot mistakes and corrections you keep making to agents and turn them into clear, one-line guidelines or reusable skills.
- **Cleaner instruction files:** Flag broken file references, duplicate rules, and outdated instructions that no longer pull their weight.
- **You stay in control:** Review every proposed change alongside the session quotes behind it in **Spotter**, approve only what you want, and reject the rest.
- **Works across your accounts:** Each macOS user profile stays completely independent with its own history and local storage.
- **No separate API keys:** Uses your existing Codex CLI or Antigravity CLI login.

## Requirements

- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- **Codex CLI** and/or **Antigravity CLI** (`agy`) installed and signed in
- [`spotter`](https://github.com/ivanov-victor/spotter) for visual review

## Installation

```bash
uv tool install -e /path/to/remap
```

## Usage

Run any command against the current directory or pass a path to another repository:

```bash
# Find recent Codex CLI and Antigravity CLI sessions for a repo
remap scan .

# Check instruction file health without running any analysis model
remap stats .

# Analyze recent sessions and generate a review report
remap analyze .

# Open the latest report in Spotter and apply approved changes
remap review .

# Do analysis and review in one step
remap run .

# Check what has already been analyzed for a repo
remap status .
```

### Common options

- `--since-days 30` — lookback window for sessions
- `--backend auto|agy|codex` — choose which CLI to use for analysis
- `--harnesses codex,antigravity` — choose which session logs to scan
- `--dry-run` — preview what would be applied without writing files
