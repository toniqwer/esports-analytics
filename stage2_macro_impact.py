import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from role_config import (
    DATA_FILE,
    apply_asymmetric_weight,
    compute_weight_components,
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


def compute_global_lopo_role_baseline(df: pd.DataFrame, col: str, c_prior: float = 10.0) -> pd.Series:
    """Strictly LOPO champion-role baseline across all 5 positions (prevents team_draft_opm leakage)."""
    role_prior = df.groupby('position')[col].transform('mean')
    c_sum = df.groupby(['position', 'champion'])[col].transform('sum')
    c_cnt = df.groupby(['position', 'champion'])[col].transform('count')
    p_sum = df.groupby(['playername', 'position', 'champion'])[col].transform('sum')
    p_cnt = df.groupby(['playername', 'position', 'champion'])[col].transform('count')
    clean_cnt = (c_cnt - p_cnt).clip(lower=0)
    return ((c_sum - p_sum) + c_prior * role_prior) / (clean_cnt + c_prior)


def run_macro_impact(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    weights, erl_leagues = load_league_weights()

    if pos not in {'top', 'mid'}:
        raise NotImplementedError(f"Macro impact currently supports 'top' and 'mid' (got '{pos}').")

    cols = [
        'gameid', 'league', 'split', 'side', 'position', 'playername', 'champion',
        'gamelength', 'kills', 'assists', 'cspm', 'golddiffat15', 'damagetotowers',
        'towers', 'turretplates', 'void_grubs', 'heralds', 'dragons', 'barons', 'inhibitors'
    ]
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)
    raw['side_norm'] = raw['side'].str.lower()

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

    p_req = ['gameid', 'side_norm', 'position', 'playername', 'champion', 'gamelength',
             'kills', 'assists', 'cspm', 'golddiffat15', 'damagetotowers']
    players = raw[raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])].dropna(subset=p_req).copy()
    players['game_min'] = players['gamelength'] / 60.0
    players = players.merge(teams[['gameid', 'side_norm', 'team_opm']], on=['gameid', 'side_norm'], how='inner')

    team_kills = players.groupby(['gameid', 'side_norm'])['kills'].transform('sum')
    players['team_kpm'] = team_kills / players['game_min']
    players['kp'] = (players['kills'] + players['assists']) / team_kills.clip(lower=1.0)

    team_gd15 = players.groupby(['gameid', 'side_norm'])['golddiffat15'].transform('sum')
    players['other_lanes_gd15'] = (team_gd15 - players['golddiffat15']) / 4.0

    # Leak-free Global Pro LOPO champion-role OPM baselines summed across all 5 allied champions
    players['champ_role_opm'] = compute_global_lopo_role_baseline(players, 'team_opm', c_prior=10.0)
    players['team_draft_opm'] = players.groupby(['gameid', 'side_norm'])['champ_role_opm'].transform('sum')

    role_global = players[players['position'] == pos].copy()
    role_global['tower_dpm'] = role_global['damagetotowers'] / role_global['game_min']
    role_global['champ_base_tower_dpm'] = compute_global_lopo_baseline(role_global, 'tower_dpm', c_prior=10.0)
    role_global['champ_base_kp'] = compute_global_lopo_baseline(role_global, 'kp', c_prior=10.0)
    role_global['champ_base_cspm'] = compute_global_lopo_baseline(role_global, 'cspm', c_prior=10.0)

    erl = role_global[role_global['league'].isin(erl_leagues)].copy()
    league_w, split_rel, eff_w = compute_weight_components(erl, weights)
    erl['effective_weight'] = eff_w

    # Model A: Expected Team OPM Residual
    X_opm = erl[['team_kpm', 'team_draft_opm', 'golddiffat15', 'other_lanes_gd15']].values
    reg_opm = LinearRegression().fit(X_opm, erl['team_opm'].values, sample_weight=eff_w.values)
    opm_resid = erl['team_opm'].values - reg_opm.predict(X_opm)
    z_opm_resid = (opm_resid - opm_resid.mean()) / opm_resid.std()

    # Individual Execution Gating: max(KP/xKP, CSPM/xCSPM), centered at median=1.0, applied sign-safely
    reg_kp = LinearRegression().fit(erl[['game_min', 'champ_base_kp']].values, erl['kp'].values, sample_weight=eff_w.values)
    xkp = np.clip(reg_kp.predict(erl[['game_min', 'champ_base_kp']].values), 0.15, None)

    reg_cs = LinearRegression().fit(erl[['game_min', 'champ_base_cspm']].values, erl['cspm'].values, sample_weight=eff_w.values)
    xcs = np.clip(reg_cs.predict(erl[['game_min', 'champ_base_cspm']].values), 2.0, None)

    raw_exec = np.maximum(erl['kp'].values / xkp, erl['cspm'].values / xcs)
    exec_w = np.clip(raw_exec / np.median(raw_exec), 0.75, 1.25)

    # Sign-safe gating: active players earn more credit on positive macro & absorb less blame on negative macro
    z_opm_gated = np.where(z_opm_resid >= 0.0, z_opm_resid * exec_w, z_opm_resid / exec_w)
    z_opm_gated = (z_opm_gated - z_opm_gated.mean()) / z_opm_gated.std()

    if pos == 'top':
        X_siege = erl[['game_min', 'golddiffat15', 'other_lanes_gd15', 'champ_base_tower_dpm']].values
        reg_siege = LinearRegression().fit(X_siege, erl['tower_dpm'].values, sample_weight=eff_w.values)
        siege_resid = erl['tower_dpm'].values - reg_siege.predict(X_siege)
        z_siege_resid = (siege_resid - siege_resid.mean()) / siege_resid.std()
        raw_blend = 0.75 * z_opm_gated + 0.25 * z_siege_resid
        r2_siege = reg_siege.score(X_siege, erl['tower_dpm'].values, sample_weight=eff_w.values)
    else:
        z_siege_resid = np.zeros_like(z_opm_gated)
        raw_blend = z_opm_gated
        r2_siege = np.nan

    erl['exec_weight'] = exec_w
    erl['z_opm_resid'] = z_opm_gated
    erl['z_siege_resid'] = z_siege_resid
    erl['raw_macro_score'] = (raw_blend - raw_blend.mean()) / raw_blend.std()
    erl['weighted_macro_score'] = apply_asymmetric_weight(erl['raw_macro_score'], league_w, split_rel)

    out_cols = [
        'gameid', 'league', 'split', 'side', 'playername', 'champion',
        'effective_weight', 'exec_weight', 'z_opm_resid', 'z_siege_resid',
        'raw_macro_score', 'weighted_macro_score'
    ]
    erl[out_cols].to_csv(os.path.join(out_dir, 'macro_results.csv'), index=False)

    r2_opm = reg_opm.score(X_opm, erl['team_opm'].values, sample_weight=eff_w.values)
    print(f"[SUCCESS] {cfg['display_name']} Macro Impact (MAC) fitted on {len(erl):,} ERL player-games.")
    print(f"          Team OPM R^2={r2_opm:.3f} | Side-Lane Siege R^2={r2_siege:.3f} | Exec Weight std={exec_w.std():.3f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_macro_impact(args.role)