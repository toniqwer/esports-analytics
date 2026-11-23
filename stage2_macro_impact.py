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

    if pos not in {'top', 'mid', 'jng', 'bot', 'sup'}:
        raise NotImplementedError(f"Macro/Playmaking impact supports top, mid, jng, bot, sup (got '{pos}').")

    cols = [
        'gameid', 'league', 'split', 'side', 'position', 'playername', 'teamname', 'champion',
        'gamelength', 'kills', 'assists', 'cspm', 'golddiffat15', 'damagetotowers',
        'monsterkills', 'visionscore',
        'towers', 'turretplates', 'void_grubs', 'heralds', 'dragons', 'barons', 'inhibitors'
    ]
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)
    raw['side_norm'] = raw['side'].str.lower()

    req_team_cols = ['towers', 'turretplates', 'heralds', 'dragons', 'barons', 'inhibitors']
    teams = raw[raw['position'] == 'team'].copy()
    teams['void_grubs'] = teams['void_grubs'].fillna(0.0)
    teams = teams.dropna(subset=['gameid', 'side_norm', 'gamelength'] + req_team_cols).copy()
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
    teams['neutral_score'] = (
        0.75 * teams['void_grubs']
        + 2.00 * teams['heralds']
        + 1.50 * teams['dragons']
        + 3.00 * teams['barons']
    )
    teams['team_opm'] = teams['obj_score'] / teams['game_min']
    teams['team_neutral_opm'] = teams['neutral_score'] / teams['game_min']

    p_req = ['gameid', 'side_norm', 'position', 'playername', 'champion', 'gamelength',
             'kills', 'assists', 'cspm', 'golddiffat15', 'damagetotowers']
    if pos == 'jng':
        p_req += ['monsterkills', 'visionscore']
    elif pos == 'sup':
        p_req += ['visionscore']

    players = raw[raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])].dropna(subset=p_req).copy()
    players['game_min'] = players['gamelength'] / 60.0
    players = players.merge(
        teams[['gameid', 'side_norm', 'team_opm', 'team_neutral_opm']],
        on=['gameid', 'side_norm'],
        how='inner',
    )

    team_kills = players.groupby(['gameid', 'side_norm'])['kills'].transform('sum')
    players['team_kpm'] = team_kills / players['game_min']
    players['kp'] = (players['kills'] + players['assists']) / team_kills.clip(lower=1.0)

    if pos in {'bot', 'sup'}:
        topside_gd15 = (
            players[players['position'].isin(['top', 'jng', 'mid'])]
            .groupby(['gameid', 'side_norm'])['golddiffat15']
            .mean()
            .reset_index(name='other_lanes_gd15')
        )
        players = players.merge(topside_gd15, on=['gameid', 'side_norm'], how='inner')
    else:
        team_gd15 = players.groupby(['gameid', 'side_norm'])['golddiffat15'].transform('sum')
        players['other_lanes_gd15'] = (team_gd15 - players['golddiffat15']) / 4.0

    # Leak-free Global Pro LOPO champion-role OPM baselines summed across all 5 allied champions
    opm_target = 'team_neutral_opm' if pos == 'jng' else 'team_opm'
    players['champ_role_opm'] = compute_global_lopo_role_baseline(players, opm_target, c_prior=10.0)
    players['team_draft_opm'] = players.groupby(['gameid', 'side_norm'])['champ_role_opm'].transform('sum')

    role_global = players[players['position'] == pos].copy()
    role_global['champ_base_kp'] = compute_global_lopo_baseline(role_global, 'kp', c_prior=10.0)

    if pos == 'jng':
        role_global['mkpm'] = role_global['monsterkills'] / role_global['game_min']
        role_global['vspm_calc'] = role_global['visionscore'] / role_global['game_min']
        role_global['champ_base_mkpm'] = compute_global_lopo_baseline(role_global, 'mkpm', c_prior=10.0)
        role_global['champ_base_vspm'] = compute_global_lopo_baseline(role_global, 'vspm_calc', c_prior=10.0)
    elif pos == 'sup':
        role_global['apm'] = role_global['assists'] / role_global['game_min']
        role_global['vspm_calc'] = role_global['visionscore'] / role_global['game_min']
        role_global['champ_base_apm'] = compute_global_lopo_baseline(role_global, 'apm', c_prior=10.0)
        role_global['champ_base_vspm'] = compute_global_lopo_baseline(role_global, 'vspm_calc', c_prior=10.0)
    else:
        role_global['tower_dpm'] = role_global['damagetotowers'] / role_global['game_min']
        role_global['champ_base_tower_dpm'] = compute_global_lopo_baseline(role_global, 'tower_dpm', c_prior=10.0)
        role_global['champ_base_cspm'] = compute_global_lopo_baseline(role_global, 'cspm', c_prior=10.0)

    erl = role_global[role_global['league'].isin(erl_leagues)].copy()
    league_w, split_rel, eff_w = compute_weight_components(erl, weights)
    erl['effective_weight'] = eff_w

    # Model A: Expected Team (or Neutral) OPM Residual
    X_opm = erl[['team_kpm', 'team_draft_opm', 'golddiffat15', 'other_lanes_gd15']].values
    reg_opm = LinearRegression().fit(X_opm, erl[opm_target].values, sample_weight=eff_w.values)
    opm_resid = erl[opm_target].values - reg_opm.predict(X_opm)
    z_opm_resid = (opm_resid - opm_resid.mean()) / opm_resid.std()

    # Individual Execution Gating (sign-safe) centered at role median=1.0
    reg_kp = LinearRegression().fit(erl[['game_min', 'champ_base_kp']].values, erl['kp'].values, sample_weight=eff_w.values)
    xkp = np.clip(reg_kp.predict(erl[['game_min', 'champ_base_kp']].values), 0.15, None)

    if pos == 'jng':
        reg_farm = LinearRegression().fit(erl[['game_min', 'champ_base_mkpm']].values, erl['mkpm'].values, sample_weight=eff_w.values)
        xfarm = np.clip(reg_farm.predict(erl[['game_min', 'champ_base_mkpm']].values), 1.5, None)
        raw_exec = np.maximum(erl['kp'].values / xkp, erl['mkpm'].values / xfarm)
    elif pos == 'sup':
        reg_vis = LinearRegression().fit(
            erl[['game_min', 'other_lanes_gd15', 'champ_base_vspm']].values,
            erl['vspm_calc'].values,
            sample_weight=eff_w.values,
        )
        xvis = np.clip(reg_vis.predict(erl[['game_min', 'other_lanes_gd15', 'champ_base_vspm']].values), 0.5, None)
        raw_exec = np.maximum(erl['kp'].values / xkp, erl['vspm_calc'].values / xvis)
    else:
        reg_farm = LinearRegression().fit(erl[['game_min', 'champ_base_cspm']].values, erl['cspm'].values, sample_weight=eff_w.values)
        xfarm = np.clip(reg_farm.predict(erl[['game_min', 'champ_base_cspm']].values), 2.0, None)
        raw_exec = np.maximum(erl['kp'].values / xkp, erl['cspm'].values / xfarm)

    exec_w = np.clip(raw_exec / np.median(raw_exec), 0.75, 1.25)
    z_opm_gated = np.where(z_opm_resid >= 0.0, z_opm_resid * exec_w, z_opm_resid / exec_w)
    z_opm_gated = (z_opm_gated - z_opm_gated.mean()) / z_opm_gated.std()

    if pos in {'top', 'bot'}:
        X_sec = erl[['game_min', 'golddiffat15', 'other_lanes_gd15', 'champ_base_tower_dpm']].values
        reg_sec = LinearRegression().fit(X_sec, erl['tower_dpm'].values, sample_weight=eff_w.values)
        sec_resid = erl['tower_dpm'].values - reg_sec.predict(X_sec)
        z_sec_resid = (sec_resid - sec_resid.mean()) / sec_resid.std()
        w_opm, w_sec = (0.75, 0.25) if pos == 'top' else (0.55, 0.45)
        raw_blend = w_opm * z_opm_gated + w_sec * z_sec_resid
        r2_sec = reg_sec.score(X_sec, erl['tower_dpm'].values, sample_weight=eff_w.values)
        sec_label = 'Side-Lane Siege' if pos == 'top' else 'Tower Siege'
    elif pos == 'jng':
        X_sec = erl[['game_min', 'other_lanes_gd15', 'champ_base_vspm']].values
        reg_sec = LinearRegression().fit(X_sec, erl['vspm_calc'].values, sample_weight=eff_w.values)
        sec_resid = erl['vspm_calc'].values - reg_sec.predict(X_sec)
        z_sec_resid = (sec_resid - sec_resid.mean()) / sec_resid.std()
        raw_blend = 0.85 * z_opm_gated + 0.15 * z_sec_resid
        r2_sec = reg_sec.score(X_sec, erl['vspm_calc'].values, sample_weight=eff_w.values)
        sec_label = 'Vision VSPM'
    elif pos == 'sup':
        X_sec = erl[['team_kpm', 'game_min', 'champ_base_apm']].values
        reg_sec = LinearRegression().fit(X_sec, erl['apm'].values, sample_weight=eff_w.values)
        sec_resid = erl['apm'].values - reg_sec.predict(X_sec)
        z_sec_resid = (sec_resid - sec_resid.mean()) / sec_resid.std()
        raw_blend = 0.85 * z_opm_gated + 0.15 * z_sec_resid
        r2_sec = reg_sec.score(X_sec, erl['apm'].values, sample_weight=eff_w.values)
        sec_label = 'Playmaking APM'
    else:
        z_sec_resid = np.zeros_like(z_opm_gated)
        raw_blend = z_opm_gated
        r2_sec = np.nan
        sec_label = 'Secondary'

    erl['exec_weight'] = exec_w
    erl['z_opm_resid'] = z_opm_gated
    erl['z_secondary_resid'] = z_sec_resid
    erl['raw_macro_score'] = (raw_blend - raw_blend.mean()) / raw_blend.std()
    erl['weighted_macro_score'] = apply_asymmetric_weight(erl['raw_macro_score'], league_w, split_rel)

    out_cols = [
        'gameid', 'league', 'split', 'side', 'playername', 'champion',
        'effective_weight', 'exec_weight', 'z_opm_resid', 'z_secondary_resid',
        'raw_macro_score', 'weighted_macro_score'
    ]
    erl[out_cols].to_csv(os.path.join(out_dir, 'macro_results.csv'), index=False)

    r2_opm = reg_opm.score(X_opm, erl[opm_target].values, sample_weight=eff_w.values)
    opm_label = 'Neutral OPM' if pos == 'jng' else 'Team OPM'
    print(f"[SUCCESS] {cfg['display_name']} Macro/Playmaking fitted on {len(erl):,} ERL player-games.")
    print(f"          {opm_label} R^2={r2_opm:.3f} | {sec_label} R^2={r2_sec:.3f} | Exec Weight std={exec_w.std():.3f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_macro_impact(args.role)