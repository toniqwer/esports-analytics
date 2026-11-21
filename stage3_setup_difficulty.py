import argparse
import os
import pandas as pd
import numpy as np

from role_config import DATA_FILE, get_role_config, get_role_output_dir, load_league_weights


def run_setup_difficulty(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    _, erl_leagues = load_league_weights()

    if pos not in {'top', 'mid'}:
        raise NotImplementedError(f"1v1 LOPO setup difficulty currently supports 'top' and 'mid' (got '{pos}').")

    cols = ['gameid', 'league', 'side', 'playername', 'champion', 'golddiffat15', 'xpdiffat15', 'csdiffat15']
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)

    role_df = raw[raw['position'] == pos].dropna(subset=cols).copy() if 'position' in raw.columns else None
    if role_df is None:
        raw = pd.read_csv(DATA_FILE, usecols=cols + ['position'], low_memory=False)
        role_df = raw[raw['position'] == pos].dropna(subset=cols).copy()

    # Global standardized 15-minute lane composite (mean=0 by symmetry across opposing sides)
    for col in ['golddiffat15', 'xpdiffat15', 'csdiffat15']:
        role_df[f'z_{col}'] = role_df[col] / role_df[col].std()
    role_df['lane_comp'] = (
        role_df['z_golddiffat15'] + role_df['z_xpdiffat15'] + role_df['z_csdiffat15']
    ) / 3.0

    # Pair each player with their exact lane opponent in the same game
    opp = role_df[['gameid', 'side', 'playername', 'champion']].rename(
        columns={'side': 'opp_side', 'playername': 'opp_player', 'champion': 'opp_champ'}
    )
    pairs = role_df.merge(opp, on='gameid')
    pairs = pairs[pairs['side'] != pairs['opp_side']].copy()
    pairs['matchup'] = pairs['champion'] + '_vs_' + pairs['opp_champ']

    # ==========================================
    # GLOBAL PRO AGGREGATES FOR EXACT LOPO / LTPO
    # ==========================================
    C = 5.0  # Bayesian shrinkage prior toward 0 for rare matchups

    global_tot = pairs.groupby('matchup').agg(
        t_gd=('golddiffat15', 'sum'),
        t_lc=('lane_comp', 'sum'),
        t_cnt=('gameid', 'count'),
    )
    p1_tot = pairs.groupby(['playername', 'matchup']).agg(
        p1_gd=('golddiffat15', 'sum'),
        p1_lc=('lane_comp', 'sum'),
        p1_cnt=('gameid', 'count'),
    )
    p2_tot = pairs.groupby(['opp_player', 'matchup']).agg(
        p2_gd=('golddiffat15', 'sum'),
        p2_lc=('lane_comp', 'sum'),
        p2_cnt=('gameid', 'count'),
    )
    exact_pair = pairs.groupby(['playername', 'opp_player', 'matchup']).agg(
        ep_gd=('golddiffat15', 'sum'),
        ep_lc=('lane_comp', 'sum'),
        ep_cnt=('gameid', 'count'),
    )

    erl_pairs = pairs[pairs['league'].isin(erl_leagues)].copy()
    erl_pairs = (
        erl_pairs
        .merge(global_tot, on='matchup', how='left')
        .merge(p1_tot, on=['playername', 'matchup'], how='left')
        .merge(p2_tot, on=['opp_player', 'matchup'], how='left')
        .merge(exact_pair, on=['playername', 'opp_player', 'matchup'], how='left')
    )

    fill_cols = ['t_gd', 't_lc', 't_cnt', 'p1_gd', 'p1_lc', 'p1_cnt',
                 'p2_gd', 'p2_lc', 'p2_cnt', 'ep_gd', 'ep_lc', 'ep_cnt']
    erl_pairs[fill_cols] = erl_pairs[fill_cols].fillna(0.0)

    # 1. Player-level LOPO (excludes player's own games in matchup) -> DRF audit
    erl_pairs['lopo_expected_gd15'] = (
        (erl_pairs['t_gd'] - erl_pairs['p1_gd']) / ((erl_pairs['t_cnt'] - erl_pairs['p1_cnt']) + C)
    )

    # 2. Game-level LTPO (excludes BOTH players' games in matchup via inclusion-exclusion) -> RAPM feature
    clean_cnt = (erl_pairs['t_cnt'] - erl_pairs['p1_cnt'] - erl_pairs['p2_cnt'] + erl_pairs['ep_cnt']).clip(lower=0.0)
    clean_gd = erl_pairs['t_gd'] - erl_pairs['p1_gd'] - erl_pairs['p2_gd'] + erl_pairs['ep_gd']
    clean_lc = erl_pairs['t_lc'] - erl_pairs['p1_lc'] - erl_pairs['p2_lc'] + erl_pairs['ep_lc']

    erl_pairs['ltpo_expected_gd15'] = clean_gd / (clean_cnt + C)
    erl_pairs['ltpo_expected_lane_comp'] = clean_lc / (clean_cnt + C)

    # Export per-game LTPO matchup baseline for Stage 2 Laning RAPM
    game_out_cols = [
        'gameid', 'side', 'playername', 'opp_player', 'champion', 'opp_champ',
        'matchup', 'lopo_expected_gd15', 'ltpo_expected_gd15', 'ltpo_expected_lane_comp'
    ]
    game_out_path = os.path.join(out_dir, 'game_lopo_matchups.csv')
    erl_pairs[game_out_cols].to_csv(game_out_path, index=False)

    # Export player-level Setup Difficulty (min 10 games)
    player_setup = erl_pairs.groupby('playername').agg(
        games=('gameid', 'count'),
        avg_expected_gd15=('lopo_expected_gd15', 'mean'),
    ).reset_index()
    player_setup = player_setup[player_setup['games'] >= cfg['min_games']].copy()

    raw_diff = -player_setup['avg_expected_gd15']
    player_setup['Z_Setup_Difficulty'] = (raw_diff - raw_diff.mean()) / raw_diff.std()

    out = player_setup[['playername', 'games', 'avg_expected_gd15', 'Z_Setup_Difficulty']].sort_values(
        'Z_Setup_Difficulty', ascending=False
    )
    player_out_path = os.path.join(out_dir, 'setup_difficulty_results.csv')
    out.to_csv(player_out_path, index=False)

    print(f"[SUCCESS] {cfg['display_name']} Global Pro LOPO/LTPO built from {len(pairs)//2:,} global pro games.")
    print(f"          Eligible ERL players (>={cfg['min_games']}g): {len(out)} | Saved to {out_dir}/")
    print("\n--- Top 5 Toughest Drafts (Weak-Side Burden) ---")
    print(out.head(5).to_string(index=False))
    print("\n--- Top 5 Easiest Drafts (Counter-Pick Luxury) ---")
    print(out.tail(5).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_setup_difficulty(args.role)