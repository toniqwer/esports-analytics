import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATA & IDENTIFY ERL LEAGUES
# ==========================================
raw = pd.read_csv('2026_LoL_esports_match_data_from_OraclesElixir.csv', low_memory=False)

try:
    lw = pd.read_csv('dynamic_league_weights.csv')
    league_col = 'league' if 'league' in lw.columns else lw.columns[0]
    erl_leagues = set(lw[league_col].dropna().unique()) | {'EM'}
except FileNotFoundError:
    erl_leagues = {
        'AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT',
        'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM'
    }

# ==========================================
# 2. BUILD GLOBAL PRO MID-LANE MATCHUP PAIRS
# ==========================================
mids = raw[raw['position'] == 'mid'][
    ['gameid', 'league', 'side', 'playername', 'champion', 'golddiffat15']
].dropna().copy()

opp = mids[['gameid', 'side', 'champion']].rename(
    columns={'side': 'opp_side', 'champion': 'opp_champ'}
)

pairs = mids.merge(opp, on='gameid')
pairs = pairs[pairs['side'] != pairs['opp_side']].copy()
pairs['matchup'] = pairs['champion'] + '_vs_' + pairs['opp_champ']

# ==========================================
# 3. GLOBAL LEAVE-ONE-PLAYER-OUT (LOPO) BASELINES
# ==========================================
# Aggregate matchup totals across ALL 2026 global pro games
C = 5.0  # Bayesian shrinkage prior for rare matchups
global_tot = pairs.groupby('matchup')['golddiffat15'].agg(
    t_sum='sum', t_cnt='count'
)
# Track each player's own games in each matchup (globally) to subtract them out
player_tot = pairs.groupby(['playername', 'matchup'])['golddiffat15'].agg(
    p_sum='sum', p_cnt='count'
)

erl_pairs = pairs[pairs['league'].isin(erl_leagues)].copy()
erl_pairs = (
    erl_pairs
    .merge(global_tot, on='matchup', how='left')
    .merge(player_tot, on=['playername', 'matchup'], how='left')
)

erl_pairs[['t_sum', 't_cnt', 'p_sum', 'p_cnt']] = erl_pairs[
    ['t_sum', 't_cnt', 'p_sum', 'p_cnt']
].fillna(0.0)

# Strictly out-of-sample expected GD@15 for every game
erl_pairs['lopo_expected_gd15'] = (
    (erl_pairs['t_sum'] - erl_pairs['p_sum']) /
    ((erl_pairs['t_cnt'] - erl_pairs['p_cnt']) + C)
)

# ==========================================
# 4. AGGREGATE & STANDARDIZE (MIN 10 GAMES)
# ==========================================
player_setup = erl_pairs.groupby('playername').agg(
    games=('gameid', 'count'),
    avg_expected_gd15=('lopo_expected_gd15', 'mean')
).reset_index()

player_setup = player_setup[player_setup['games'] >= 10].copy()

# Positive Z = Harder matchups (lower expected GD@15); Negative Z = Easier matchups
raw_difficulty = -player_setup['avg_expected_gd15']
player_setup['Z_Setup_Difficulty'] = (
    (raw_difficulty - raw_difficulty.mean()) / raw_difficulty.std()
)

out = player_setup[['playername', 'avg_expected_gd15', 'Z_Setup_Difficulty']].sort_values(
    'Z_Setup_Difficulty', ascending=False
)
out.to_csv('setup_difficulty_results.csv', index=False)

print(f"[SUCCESS] Global Pro LOPO Setup Difficulty saved for {len(out)} ERL mid laners.")
print("\n--- Top 5 Toughest Drafts (Weak-Side Burden) ---")
print(out.head(5).to_string(index=False))
print("\n--- Top 5 Easiest Drafts (Counter-Pick Luxury) ---")
print(out.tail(5).to_string(index=False))