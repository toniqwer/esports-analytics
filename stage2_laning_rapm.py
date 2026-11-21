import argparse
import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import RidgeCV

from role_config import (
    DATA_FILE,
    compute_effective_weights,
    get_role_config,
    get_role_output_dir,
    load_league_weights,
)


def run_laning_rapm(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    weights, erl_leagues = load_league_weights()

    if pos not in {'top', 'mid'}:
        raise NotImplementedError(f"1v1 Laning RAPM currently supports 'top' and 'mid' (got '{pos}').")

    lopo_path = os.path.join(out_dir, 'game_lopo_matchups.csv')
    if not os.path.exists(lopo_path):
        raise FileNotFoundError(f"Missing {lopo_path}. Run stage3_setup_difficulty.py --role {role} first.")

    cols = [
        'gameid', 'league', 'split', 'side', 'position', 'playername', 'champion',
        'golddiffat15', 'xpdiffat15', 'csdiffat15'
    ]
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)
    erl_all = raw[
        raw['league'].isin(erl_leagues) &
        raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])
    ].dropna(subset=['gameid', 'side', 'position', 'champion']).copy()

    erl_all['side_norm'] = erl_all['side'].str.lower()

    # Build 5-champion team composition token lists per (gameid, side)
    erl_all['role_champ'] = erl_all['position'] + '_' + erl_all['champion']
    comp_df = (
        erl_all.groupby(['gameid', 'side_norm'])['role_champ']
        .apply(list)
        .reset_index()
    )
    comp_df = comp_df[comp_df['role_champ'].apply(len) == 5]

    blue_comps = comp_df[comp_df['side_norm'] == 'blue'].rename(columns={'role_champ': 'blue_champs'})[['gameid', 'blue_champs']]
    red_comps = comp_df[comp_df['side_norm'] == 'red'].rename(columns={'role_champ': 'red_champs'})[['gameid', 'red_champs']]

    # Filter to target role rows and attach strictly out-of-sample LTPO pairwise matchup baseline
    role_df = erl_all[erl_all['position'] == pos].dropna(
        subset=['playername', 'golddiffat15', 'xpdiffat15', 'csdiffat15']
    ).copy()

    lopo_df = pd.read_csv(lopo_path)[['gameid', 'side', 'playername', 'ltpo_expected_lane_comp']]
    lopo_df['side_norm'] = lopo_df['side'].str.lower()
    role_df = role_df.merge(
        lopo_df[['gameid', 'side_norm', 'playername', 'ltpo_expected_lane_comp']],
        on=['gameid', 'side_norm', 'playername'],
        how='inner',
    )

    # Standardize target lane differentials across ERL games for this role
    for c in ['golddiffat15', 'xpdiffat15', 'csdiffat15']:
        role_df[f'z_{c}'] = role_df[c] / role_df[c].std()
    role_df['lane_comp'] = (
        role_df['z_golddiffat15'] + role_df['z_xpdiffat15'] + role_df['z_csdiffat15']
    ) / 3.0

    # Assemble 1-row-per-game (Blue vs Red) symmetric matchup table
    blue_rows = role_df[role_df['side_norm'] == 'blue'].rename(
        columns={'playername': 'blue_player', 'champion': 'blue_champ'}
    )
    red_rows = role_df[role_df['side_norm'] == 'red'][
        ['gameid', 'playername', 'champion']
    ].rename(columns={'playername': 'red_player', 'champion': 'red_champ'})

    games = (
        blue_rows.merge(red_rows, on='gameid', how='inner')
        .merge(blue_comps, on='gameid', how='inner')
        .merge(red_comps, on='gameid', how='inner')
        .reset_index(drop=True)
    )
    games['effective_weight'] = compute_effective_weights(games, weights)

    # ==========================================
    # BUILD SPARSE DESIGN MATRIX & FIT RIDGECV
    # ==========================================
    players = sorted(set(games['blue_player']) | set(games['red_player']))
    p_idx = {p: i for i, p in enumerate(players)}

    all_champs = sorted(
        {c for lst in games['blue_champs'] for c in lst} |
        {c for lst in games['red_champs'] for c in lst}
    )
    c_idx = {c: i for i, c in enumerate(all_champs)}

    n_games = len(games)

    # Player matrix (+1 Blue, -1 Red)
    p_rows = np.concatenate([np.arange(n_games), np.arange(n_games)])
    p_cols = np.concatenate([
        games['blue_player'].map(p_idx).values,
        games['red_player'].map(p_idx).values,
    ])
    p_vals = np.concatenate([np.ones(n_games), -np.ones(n_games)])
    X_players = csr_matrix((p_vals, (p_rows, p_cols)), shape=(n_games, len(players)))

    # 10-champion matrix (+1 Blue 5, -1 Red 5)
    c_rows, c_cols, c_vals = [], [], []
    for i, (b_list, r_list) in enumerate(zip(games['blue_champs'], games['red_champs'])):
        for ch in b_list:
            c_rows.append(i); c_cols.append(c_idx[ch]); c_vals.append(1.0)
        for ch in r_list:
            c_rows.append(i); c_cols.append(c_idx[ch]); c_vals.append(-1.0)
    X_champs = csr_matrix((c_vals, (c_rows, c_cols)), shape=(n_games, len(all_champs)))

    # Dense LTPO pairwise hard-counter control (1 column)
    X_ltpo = csr_matrix(games['ltpo_expected_lane_comp'].values.reshape(-1, 1))

    X = hstack([X_players, X_champs, X_ltpo]).tocsr()
    y = games['lane_comp'].values
    w = games['effective_weight'].values

    alphas = np.logspace(0, 3, 25)
    model = RidgeCV(alphas=alphas, fit_intercept=True)
    model.fit(X, y, sample_weight=w)

    beta_players = model.coef_[:len(players)]
    beta_champs = model.coef_[len(players):len(players) + len(all_champs)]
    beta_ltpo = float(model.coef_[-1])

    # Context expectation for Blue (side intercept + 10-champ comp + pairwise LTPO counter)
    context_blue = (
        model.intercept_
        + X_champs.dot(beta_champs)
        + beta_ltpo * games['ltpo_expected_lane_comp'].values
    )

    blue_b = games['blue_player'].map(p_idx).map(lambda i: beta_players[i]).values
    red_b = games['red_player'].map(p_idx).map(lambda i: beta_players[i]).values

    # Unbiased per-game opponent-and-draft-adjusted laning performance
    raw_blue = y - context_blue + red_b
    raw_red = -y + context_blue + blue_b

    blue_out = pd.DataFrame({
        'gameid': games['gameid'],
        'league': games['league'],
        'split': games['split'],
        'side': 'Blue',
        'playername': games['blue_player'],
        'champion': games['blue_champ'],
        'opp_player': games['red_player'],
        'opp_champ': games['red_champ'],
        'effective_weight': w,
        'raw_laning_adj': raw_blue,
        'weighted_laning_score': raw_blue * w,
        'rapm_coef': blue_b,
    })
    red_out = pd.DataFrame({
        'gameid': games['gameid'],
        'league': games['league'],
        'split': games['split'],
        'side': 'Red',
        'playername': games['red_player'],
        'champion': games['red_champ'],
        'opp_player': games['blue_player'],
        'opp_champ': games['blue_champ'],
        'effective_weight': w,
        'raw_laning_adj': raw_red,
        'weighted_laning_score': raw_red * w,
        'rapm_coef': red_b,
    })

    out_df = pd.concat([blue_out, red_out], ignore_index=True)
    out_path = os.path.join(out_dir, 'early_laning_rapm.csv')
    out_df.to_csv(out_path, index=False)

    # ==========================================
    # DIAGNOSTIC SUMMARY & DRAFT BIAS CHECK
    # ==========================================
    r2 = model.score(X, y, sample_weight=w)
    print(f"[SUCCESS] {cfg['display_name']} Laning RAPM fitted on {n_games:,} ERL games ({len(players)} players).")
    print(f"          Best alpha={model.alpha_:.2f} | Blue-side intercept={model.intercept_:+.3f} | "
          f"LTPO Pairwise Beta={beta_ltpo:+.3f} | Weighted R^2={r2:.3f}")

    C = cfg['shrinkage_c']
    summary = out_df.groupby('playername').agg(
        games=('gameid', 'count'),
        avg_weight=('effective_weight', 'mean'),
        shrunk_laning=('weighted_laning_score', lambda s: s.sum() / (len(s) + C)),
    ).reset_index()
    summary = summary[summary['games'] >= cfg['min_games']].sort_values('shrunk_laning', ascending=False)

    print(f"\n--- Top 10 ERL {cfg['display_name']}rs (Shrunk Opponent & Matchup-Adjusted Laning) ---")
    print(summary.head(10).to_string(index=False))

    setup_path = os.path.join(out_dir, 'setup_difficulty_results.csv')
    if os.path.exists(setup_path):
        setup_df = pd.read_csv(setup_path)
        chk = summary.merge(setup_df[['playername', 'Z_Setup_Difficulty']], on='playername', how='inner')
        r_bias = chk['shrunk_laning'].corr(chk['Z_Setup_Difficulty'])
        print(f"\n[BIAS AUDIT] Pearson r(Shrunk Laning, Global Pro LOPO Setup Difficulty) = {r_bias:+.3f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_laning_rapm(args.role)