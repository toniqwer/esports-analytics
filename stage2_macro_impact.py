import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from role_config import (
    DATA_FILE,
    compute_effective_weights,
    get_role_config,
    get_role_output_dir,
    load_league_weights,
)


def compute_global_lopo_baseline(df: pd.DataFrame, col: str, c_prior: float = 10.0) -> pd.Series:
    prior = df[col].mean()
    c_sum = df.groupby('champion')[col].transform('sum')
    c_cnt = df.groupby('champion')[col].transform('count')
    p_sum = df.groupby(['playername', 'champion'])[col].transform('sum')
    p_cnt = df.groupby(['playername', 'champion'])[col].transform('count')
    clean_cnt = (c_cnt - p_cnt).clip(lower=0)
    return ((c_sum - p_sum) + c_prior * prior) / (clean_cnt + c_prior)


def run_macro_impact(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    weights, erl_leagues = load_league_weights()

    if pos not in {'top', 'mid'}:
        raise NotImplementedError(f"Macro impact currently supports 'top' and 'mid' (got '{pos}').")

    cols = [
        'gameid', 'league', 'split', 'side', 'position', 'playername', 'champion',
        'gamelength', 'kills', 'golddiffat15', 'damagetotowers',
        'towers', 'turretplates', 'void_grubs', 'heralds', 'dragons', 'barons', 'inhibitors'
    ]
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)
    raw['side_norm'] = raw['side'].str.lower()

    # 1. Extract Team-level 2026 Objective Score Per Minute (OPM)
    team_cols = ['towers', 'turretplates', 'void_grubs', 'heralds', 'dragons', 'barons', 'inhibitors']
    teams = raw[raw['position'] == 'team'].dropna(subset=['gameid', 'side_norm', 'gamelength'] + team_cols).copy()
    teams['game_min'] = teams['gamelength'] / 60.0
    teams['obj_score'] = (
        1.00 * teams['towers']
        + 0.10 * teams['turretplates']
        + 0.75 * teams['void_grubs']
        + 2.00 * teams['heralds']
        + 1.50 * teams['dragons']
        + 3.00 * teams['barons']
        + 2.00 * teams['inhibitors']
    )
    teams['team_opm'] = teams['obj_score'] / teams['game_min']

    # 2. Extract Player rows and compute Team KPM + Non-Role Teammates' GD@15
    players = raw[raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])].dropna(
        subset=['gameid', 'side_norm', 'position', 'playername', 'champion', 'gamelength', 'kills', 'golddiffat15', 'damagetotowers']
    ).copy()
    players['game_min'] = players['gamelength'] / 60.0

    # Attach Team OPM onto all player rows to build global champion-role OPM baselines
    players = players.merge(teams[['gameid', 'side_norm', 'team_opm']], on=['gameid', 'side_norm'], how='inner')

    team_kills = players.groupby(['gameid', 'side_norm'])['kills'].transform('sum')
    players['team_kpm'] = team_kills / players['game_min']

    team_gd15 = players.groupby(['gameid', 'side_norm'])['golddiffat15'].transform('sum')
    players['other_lanes_gd15'] = (team_gd15 - players['golddiffat15']) / 4.0

    # Team draft OPM expectation across all 5 allied champions
    players['champ_role_opm'] = players.groupby(['position', 'champion'])['team_opm'].transform('mean')
    players['team_draft_opm'] = players.groupby(['gameid', 'side_norm'])['champ_role_opm'].transform('sum')

    # Target role globally -> Global Pro LOPO champion tower-siege baseline
    role_global = players[players['position'] == pos].copy()
    role_global['tower_dpm'] = role_global['damagetotowers'] / role_global['game_min']
    role_global['champ_base_tower_dpm'] = compute_global_lopo_baseline(role_global, 'tower_dpm', c_prior=10.0)

    # Filter to ERL games
    erl = role_global[role_global['league'].isin(erl_leagues)].copy()
    erl['effective_weight'] = compute_effective_weights(erl, weights)

    # Model A: Expected Team OPM Residual (neutralizing KPM, team draft, own GD@15, and teammates' GD@15)
    X_opm = erl[['team_kpm', 'team_draft_opm', 'golddiffat15', 'other_lanes_gd15']].values
    reg_opm = LinearRegression()
    reg_opm.fit(X_opm, erl['team_opm'].values, sample_weight=erl['effective_weight'].values)
    opm_resid = erl['team_opm'].values - reg_opm.predict(X_opm)
    z_opm_resid = (opm_resid - opm_resid.mean()) / opm_resid.std()

    if pos == 'top':
        # Model B: Individual Side-Lane Siege Residual (Tower DPM vs champion baseline & game state)
        X_siege = erl[['game_min', 'golddiffat15', 'other_lanes_gd15', 'champ_base_tower_dpm']].values
        reg_siege = LinearRegression()
        reg_siege.fit(X_siege, erl['tower_dpm'].values, sample_weight=erl['effective_weight'].values)
        siege_resid = erl['tower_dpm'].values - reg_siege.predict(X_siege)
        z_siege_resid = (siege_resid - siege_resid.mean()) / siege_resid.std()

        raw_blend = 0.75 * z_opm_resid + 0.25 * z_siege_resid
        r2_siege = reg_siege.score(X_siege, erl['tower_dpm'].values, sample_weight=erl['effective_weight'].values)
    else:
        z_siege_resid = np.zeros_like(z_opm_resid)
        raw_blend = z_opm_resid
        r2_siege = np.nan

    erl['z_opm_resid'] = z_opm_resid
    erl['z_siege_resid'] = z_siege_resid
    erl['raw_macro_score'] = (raw_blend - raw_blend.mean()) / raw_blend.std()
    erl['weighted_macro_score'] = erl['raw_macro_score'] * erl['effective_weight']

    out_cols = [
        'gameid', 'league', 'split', 'side', 'playername', 'champion',
        'effective_weight', 'z_opm_resid', 'z_siege_resid',
        'raw_macro_score', 'weighted_macro_score'
    ]
    out_path = os.path.join(out_dir, 'macro_results.csv')
    erl[out_cols].to_csv(out_path, index=False)

    r2_opm = reg_opm.score(X_opm, erl['team_opm'].values, sample_weight=erl['effective_weight'].values)
    print(f"[SUCCESS] {cfg['display_name']} Macro Impact (MAC) fitted on {len(erl):,} ERL player-games.")
    print(f"          Team OPM R^2={r2_opm:.3f} | Side-Lane Siege R^2={r2_siege:.3f}")

    C = cfg['shrinkage_c']
    summary = erl.groupby('playername').agg(
        games=('gameid', 'count'),
        shrunk_macro=('weighted_macro_score', lambda s: s.sum() / (len(s) + C)),
    ).reset_index()
    summary = summary[summary['games'] >= cfg['min_games']].sort_values('shrunk_macro', ascending=False)
    print(f"\n--- Top 10 ERL {cfg['display_name']}rs (Macro MAC) ---")
    print(summary.head(10).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_macro_impact(args.role)