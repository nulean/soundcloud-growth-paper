# Age, Attention and Momentum: A Quantitative Study of SoundCloud Growth in an Underground Rap Scene

**Author:** nulea · December 2026

📄 [Read the paper (PDF)](SoundCloud%20growth%20paper%20-%20nulea.pdf)

Lifetime play counts on SoundCloud mix two things: how good a release was at attracting listeners, and how long it has had to do so. Using 684 public tracks from twelve artist and label pages in one underground rap scene, this paper separates the two. Plays grow sublinearly with track age (exponent about 0.42), so every track can be rescaled to a common 180-day-equivalent play count. On that scale suban's recent releases out-perform Syy's by about 5x, while Syy's age-adjusted plays fall by about 29% per year. Follower count and posting gaps matter, ALL-CAPS titles and generic genre tags go with fewer plays, and pages that post more often have more momentum. A few releases dominate every catalog.

## What's in here

- `SoundCloud growth paper - nulea.pdf`: the paper
- `paper/`: LaTeX source, bibliography and figures
- `data/`: public track and profile data collected from SoundCloud pages (`raw/` as collected, `clean_tracks.csv` and `profiles.csv` after cleaning)
- `scripts/`: `prep.py` (cleaning), `analysis.py` (models and figures), `add_rows.py` (data entry helper)
- `results/`: model outputs

All data comes from public SoundCloud pages viewed without signing in on 14 and 15 December 2026.

## Reproduce

```
pip install pandas numpy scipy statsmodels matplotlib
python scripts/prep.py
python scripts/analysis.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
