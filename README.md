# Context-Adjusted Five-Role Scouting Pipeline for League of Legends Esports (ERL -> LEC)

A quantitative scouting and cross-tier evaluation framework for European Regional League (ERL) League of Legends players across all five roles (**Top, Jungle, Mid, Bot, Support**). Built on Oracle's Elixir match telemetry (2022–2026), the pipeline isolates individual player skill from champion picks, draft matchups, teammate states, and domestic league strength, then validates predictive power longitudinally against four seasons of Tier-1 (LEC) promotions.

---

## Key Empirical Findings

### 1. Internal Validity (2026 ERL Five-Role Psychometric Audit)
Across all five roles, the four-pillar composite achieves strong chronological split-half reliability ($r_{sb} = +0.813\text{ to }+0.928$), low inter-pillar redundancy, archetype neutrality (setup/tank vs. carry), and near-zero draft difficulty bias:

| Role | Eligible ERL ($n \ge 10\text{g}$) | Composite $r_{sb}$ | Pillar $r_{sb}$ Range | Draft Bias $r(\text{Comp}, \text{DRF})$ | Composite Skew | 2026 #1 Prospect (`OVR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Top Lane** | 179 | `+0.813` | `+0.592` – `+0.822` | `-0.226` | `+0.89` | Kryze (`79`) |
| **Jungle** | 174 | `+0.849` | `+0.707` – `+0.776` | `-0.031` | `+0.75` | Zicssi (`78`) |
| **Mid Lane** | 176 | `+0.899` | `+0.735` – `+0.914` | `-0.113` | `+0.69` | Kamiloo (`76`) |
| **Bot Lane** | 172 | `+0.921` | `+0.703` – `+0.941` | `-0.040` | `+0.75` | HARPOON (`76`) |
| **Support** | 166 | `+0.928` | `+0.780` – `+0.954` | `-0.166` | `+0.45` | Piero (`76`) |

### 2. External Validity (2022–2026 Longitudinal Backtest, $N = 3{,}185$ ERL Player-Seasons)
Backtested season by season across four annual transitions (`2022->2023`, `2023->2024`, `2024->2025`, `2025->2026`), with each season's ratings built from that season's data alone. The method itself was developed on data from the same seasons, so the backtest is a historical check and not a fully independent test (thesis Section 5.2). It covers **$n = 67$ LEC call-ups** ($n = 56$ new call-ups with no LEC games the year before):

* **Selection Validity (`0.921` ROC-AUC):** Ranks #1 outright for both all call-ups (`68.7%` Role Top-15 capture) and new call-ups (`71.4%` Top-15 capture), outperforming every naive box-score baseline with paired bootstrap significance ($p \le 0.0028$ vs. Raw Win Rate `0.869`, Naive 4-Stat Composite `0.846`, KDA `0.800`, GD@15 `0.766`, and DPM/VSPM `0.691`).
* **Consistency after promotion ($n = 56$ new call-ups):** With the LEC season rated by the same pipeline (all league weights set to 1), all four pillars correlate with the same pillar in the LEC ($p \le 0.024$). This shows that the ratings stay consistent across leagues. It is not an independent measure of ability (thesis Sections 3.7 and 5.4):
  * **P1 (Early / RAPM):** $r = +0.394\ (p = 0.0027)$, $\rho = +0.302$
  * **P2 (Combat / Vision):** $r = +0.328\ (p = 0.0137)$, $\rho = +0.357$
  * **P3 (Macro / Objectives / Playmaking):** $r = +0.328\ (p = 0.0134)$, $\rho = +0.315$
  * **P4 (Survivability):** $r = +0.577\ (p < 0.0001)$, $\rho = +0.489$
* **Selection vs. performance:** `League Strength Only` reaches `0.901` selection AUC but shows no relation to next-season LEC performance ($r = -0.021,\ p = 0.88$). Unweighted **Context Skill Only** has the strongest relation ($r = +0.343,\ p = 0.0097$ for new call-ups; $r = +0.337,\ p = 0.0053$ for all call-ups), but with 56 players its lead over League Strength Only is only a tendency ($p = 0.109$). The league-weighted score suits shortlisting, and Context Skill Only is worth a second look within a shortlist.

---

## Methodology & Pipeline Architecture

The pipeline executes sequentially across five modular stages controlled by `role_config.py`:

1. **Stage 1 — Bayesian LOTO League Weights (`calculate_league_weights.py`):** Computes domestic ERL strength multipliers from EMEA Masters (`EM` / `EUM`) win rates using a Bayesian prior ($C = 10$ at 50% WR) and **Leave-One-Team-Out (LOTO)** exclusion so a single superteam cannot inflate its own domestic league multiplier. Qualifier/promotion splits receive a `0.50x` relevance penalty.
2. **Stage 2 — Four Role-Adapted Contextual Skill Pillars (`stage2_*.py`):**
   * **P1 — Early Impact (`LAN` / `TMP` / `RME`):** 10-champion role-encoded `RidgeCV` RAPM conditioned on Global Pro Leave-Two-Players-Out (LTPO) matchup baselines (plus 4-laner GD@15 priority control for Jungle; `75/25` `GD/XPD@15` + `K+A@15` diff for Support).
   * **P2 — Combat / Vision Efficiency (`EFF` / `VIS`):** Global Pro LOPO champion-adjusted residuals for DPM vs. Gold Share (blended with `Mitigated/Taken` ratio in Top `75/25` and Jungle `80/20`, and replaced by Topside-3 adjusted `VSPM` for Support).
   * **P3 — Macro / Objective / Playmaking (`MAC` / `OBJ` / `PLY`):** Expected Team (or Neutral) Objectives-Per-Minute residuals gated by individual execution (`KP/xKP` and farm/vision), blended with role-specific secondary impact (Side-Lane/Tower Siege for Top/Bot, Vision for Jungle, `APM` for Support).
   * **P4 — Survivability (`SUR`):** Expected death residuals split into Early (0–15m, matchup-conditioned) and Post-15m phases, conditioned on game length, Global Pro LOPO champion death baselines, and allied deaths.
3. **Stage 3 — Zero-Weight Risk Audits (`stage3_*.py`):**
   * **Draft Setup Difficulty (`DRF`):** Global Pro LOPO expected 15-minute matchup difficulty (`Weak-Side Burden` vs. `Counter-Pick Luxury`).
   * **Champion Pool Entropy (`DPT`, `FLX`, `CON%`):** Effective viable pool size ($\exp(H)$) adjusted for teammate early state and $\log(\text{Games})$, plus shrunk comfort drop-off outside a player's top two picks.
4. **Stage 4 — Aggregation & Validation (`stage4_*.py`):** Unified per-game inner join, asymmetric league weighting, robust scaling ($\text{IQR}/1.349$), Empirical Bayes shrinkage ($C = 18$), and smooth monotonic tail compression ($2.5 \cdot \tanh(z / 2.5)$) before equal-weighted 4-pillar aggregation.
5. **Stage 5 — Prospect-Calibrated Scouting Cards (`stage5_scouting_cards.py`):** Hybrid FIFA-style scaling (linear Z-scaling for `OVR` centered at `62`, Rankit inverse-normal scaling for sub-attributes) exported as CSV boards and 6-axis Bar+Radar PNG cards.

---

## Repository Structure

```text
.
├── role_config.py                 # Central role definitions, pillar weights, LOTO helpers
├── calculate_league_weights.py    # Stage 1: Bayesian LOTO EMEA Masters league strength weights
├── stage3_setup_difficulty.py     # Stage 3A: Global Pro LOPO/LTPO matchup baselines & DRF
├── stage2_laning_rapm.py          # Stage 2A: Role-encoded RidgeCV Early RAPM
├── stage2_combat_efficiency.py    # Stage 2B: Combat Value (DPM/Mitigation) & Support Vision
├── stage2_macro_impact.py         # Stage 2C: Execution-gated OPM, Siege, & Support Playmaking
├── stage2_survivability.py        # Stage 2D: Split-phase Expected Deaths survivability
├── stage3_champion_pool.py        # Stage 3B: Teammate-adjusted Shannon Entropy pool audits
├── stage4_master_pipeline.py      # Stage 4A: Shrinkage, tanh compression, & master compilation
├── stage4_validation.py           # Stage 4B: Independence, split-half r_sb, & draft audit
├── stage5_scouting_cards.py       # Stage 5: Hybrid FIFA ratings & landscape PNG cards
├── run_role_pipeline.py           # Orchestrator for single/multi-role execution
├── run_multiyear_backtest.py      # 2022-2026 pooled 4-transition backtest & baseline benchmark
├── generate_thesis_assets.py      # Exports 300-DPI thesis figures + Markdown/LaTeX tables
├── outputs/                       # 2026 ERL role boards, CSVs, and scouting_cards/
├── outputs_multiyear/             # 2022-2026 backtest artifacts & summary CSVs
├── thesis_assets/                 # Publication-ready figures/ and tables/ (.md & .tex)
├── archive/                       # Early single-role prototype and exploratory scripts
└── requirements.txt               # Python environment dependencies
```

---

## Quickstart & Reproducibility

### 1. Environment & Data Setup
Tested with Python 3.8.10 and the package versions in requirements.txt.

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the yearly match data CSVs (`2022`–`2026`) from [Oracle's Elixir](https://oracleselixir.com/) and place them in the repository root using the standard filenames (`YYYY_LoL_esports_match_data_from_OraclesElixir.csv`).

### 2. Run the 2026 Five-Role Scouting Pipeline
```bash
python calculate_league_weights.py --data-file 2026_LoL_esports_match_data_from_OraclesElixir.csv --out-file dynamic_league_weights.csv
python run_role_pipeline.py --roles top jng mid bot sup
```
Outputs are written per role to `outputs/<role>/master_evaluation.csv`, `outputs/<role>/Scouting_Ratings_FIFA.csv`, and `outputs/<role>/scouting_cards/`.

### 3. Run the 2022–2026 Longitudinal Backtest & Export Thesis Assets
```bash
python run_multiyear_backtest.py
python generate_thesis_assets.py
```
Use `--skip-existing` on `run_multiyear_backtest.py` to re-run summary analytics without refitting cached seasons. Final charts and Markdown/LaTeX tables are written to `thesis_assets/figures/` and `thesis_assets/tables/`.

### 4. Reproduce the Supplementary Statistics & Logs
Run after steps 2 and 3, from the repository root:
```bash
python supplementary_analyses.py | tee logs/supplementary.log
python chapter5_analyses.py | tee logs/chapter5_analyses.log
```
The console output of step 2 can be saved the same way (`| tee logs/2026_pipeline.log`). The results in the thesis come from commit `144d516`.

---

## Known Limitations
* **Missing Utility Telemetry:** Oracle's Elixir match CSVs do not include crowd-control duration, healing, or shielding totals; pure utility impact in Mid/Bot is captured indirectly via Macro (`MAC`) and Survivability (`SUR`) rather than directly inside Combat Efficiency (`EFF`).
* **Upper-Tail Range Restriction:** High selection accuracy (`0.921` AUC; `0.957` Context Skill AUC in Bot) concentrates promoted call-ups inside a narrow upper-tail talent band, mathematically attenuating within-role linear correlations on small per-role promotion samples ($n = 10\text{--}16$).
* **Single-League RAPM Sample Size:** Fitting 10-champion RidgeCV RAPM inside a single Tier-1 league (~380 games/year) increases regularization shrinkage compared to multi-league ERL pools (~3,650 games/year).
