import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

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


def run_combat_efficiency(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    weights, erl_leagues = load_league_weights()

    if pos not in {'top', 'mid', 'jng', 'bot', 'sup'}:
        raise NotImplementedError(f"Combat/Vision efficiency supports top, mid, jng, bot, sup (got '{pos}').")

    cols = [
        'gameid', 'league', 'split', 'side', 'position', 'playername', 'teamname', 'champion',
        'gamelength', 'result', 'golddiffat15', 'dpm', 'earned gpm', 'earnedgoldshare',
        'damagemitigatedperminute', 'damagetakenperminute', 'visionscore'
    ]
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)
    req_cols = [c for c in cols if c not in {'split', 'teamname', 'visionscore'}] + (['visionscore'] if pos == 'sup' else [])
    players_all = raw[raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])].dropna(subset=req_cols).copy()
    players_all['side_norm'] = players_all['side'].str.lower()
    players_all['game_min'] = players_all['gamelength'] / 60.0

    if pos in {'bot', 'sup'}:
        topside_gd15 = (
            players_all[players_all['position'].isin(['top', 'jng', 'mid'])]
            .groupby(['gameid', 'side_norm'])['golddiffat15']
            .mean()
            .reset_index(name='ally_gd15')
        )
        players_all = players_all.merge(topside_gd15, on=['gameid', 'side_norm'], how='inner')
    else:
        players_all['ally_gd15'] = (
            players_all.groupby(['gameid', 'side_norm'])['golddiffat15'].transform('sum') - players_all['golddiffat15']
        ) / 4.0

    role_global = players_all[players_all['position'] == pos].copy()
    role_global['mit_to_taken'] = role_global['damagemitigatedperminute'] / (role_global['damagetakenperminute'] + 1.0)

    if pos == 'sup':
        role_global['vspm_calc'] = role_global['visionscore'] / role_global['game_min']
        role_global['champ_base_vspm'] = compute_global_lopo_baseline(role_global, 'vspm_calc', c_prior=10.0)
        role_global['champ_base_mit_ratio'] = compute_global_lopo_baseline(role_global, 'mit_to_taken', c_prior=10.0)

        erl = role_global[role_global['league'].isin(erl_leagues)].copy()
        league_w, split_rel, eff_w = compute_weight_components(erl, weights)
        erl['effective_weight'] = eff_w

        X_vis = erl[['game_min', 'ally_gd15', 'champ_base_vspm']].values
        reg_vis = LinearRegression().fit(X_vis, erl['vspm_calc'].values, sample_weight=eff_w.values)
        vis_resid = erl['vspm_calc'].values - reg_vis.predict(X_vis)
        z_vis = (vis_resid - vis_resid.mean()) / vis_resid.std()

        erl['z_dpm_resid'] = z_vis
        erl['z_mit_ratio_resid'] = 0.0
        erl['raw_eff_score'] = z_vis
        erl['weighted_eff_score'] = apply_asymmetric_weight(erl['raw_eff_score'], league_w, split_rel)

        out_cols = [
            'gameid', 'league', 'split', 'side', 'playername', 'champion',
            'effective_weight', 'z_dpm_resid', 'z_mit_ratio_resid',
            'raw_eff_score', 'weighted_eff_score'
        ]
        erl[out_cols].to_csv(os.path.join(out_dir, 'efficiency_results.csv'), index=False)

        r2_vis = reg_vis.score(X_vis, erl['vspm_calc'].values, sample_weight=eff_w.values)
        q75_mit = erl['champ_base_mit_ratio'].quantile(0.75)
        q25_mit = erl['champ_base_mit_ratio'].quantile(0.25)
        print(f"[SUCCESS] {cfg['display_name']} Vision Control (VIS) fitted on {len(erl):,} ERL player-games.")
        print(f"          VSPM (vs GameMin + Topside + LOPO Champ) R^2={r2_vis:.3f}")
        print(f"          [ARCHETYPE] Engage/Tank Q4 mean VIS={erl[erl['champ_base_mit_ratio'] >= q75_mit]['raw_eff_score'].mean():+.3f} | "
              f"Enchanter/Ranged Q1 mean VIS={erl[erl['champ_base_mit_ratio'] <= q25_mit]['raw_eff_score'].mean():+.3f}")
        return

    role_global['champ_base_dpm'] = compute_global_lopo_baseline(role_global, 'dpm', c_prior=10.0)
    role_global['champ_base_mit_ratio'] = compute_global_lopo_baseline(role_global, 'mit_to_taken', c_prior=10.0)

    erl = role_global[role_global['league'].isin(erl_leagues)].copy()
    league_w, split_rel, eff_w = compute_weight_components(erl, weights)
    erl['effective_weight'] = eff_w

    X_dpm = erl[['earnedgoldshare', 'game_min', 'champ_base_dpm']].values
    reg_dpm = LinearRegression().fit(X_dpm, erl['dpm'].values, sample_weight=eff_w.values)
    dpm_resid = erl['dpm'].values - reg_dpm.predict(X_dpm)
    z_dpm_resid = (dpm_resid - dpm_resid.mean()) / dpm_resid.std()

    if pos in {'top', 'jng'}:
        X_mit = erl[['earned gpm', 'game_min', 'champ_base_mit_ratio']].values
        reg_mit = LinearRegression().fit(X_mit, erl['mit_to_taken'].values, sample_weight=eff_w.values)
        mit_resid = erl['mit_to_taken'].values - reg_mit.predict(X_mit)
        z_mit_resid = (mit_resid - mit_resid.mean()) / mit_resid.std()

        w_dpm, w_mit = (0.75, 0.25) if pos == 'top' else (0.80, 0.20)
        raw_blend = w_dpm * z_dpm_resid + w_mit * z_mit_resid
        r2_mit = reg_mit.score(X_mit, erl['mit_to_taken'].values, sample_weight=eff_w.values)
    else:
        z_mit_resid = np.zeros_like(z_dpm_resid)
        raw_blend = z_dpm_resid
        r2_mit = np.nan

    erl['z_dpm_resid'] = z_dpm_resid
    erl['z_mit_ratio_resid'] = z_mit_resid
    erl['raw_eff_score'] = (raw_blend - raw_blend.mean()) / raw_blend.std()
    erl['weighted_eff_score'] = apply_asymmetric_weight(erl['raw_eff_score'], league_w, split_rel)

    out_cols = [
        'gameid', 'league', 'split', 'side', 'playername', 'champion',
        'effective_weight', 'z_dpm_resid', 'z_mit_ratio_resid',
        'raw_eff_score', 'weighted_eff_score'
    ]
    erl[out_cols].to_csv(os.path.join(out_dir, 'efficiency_results.csv'), index=False)

    r2_dpm = reg_dpm.score(X_dpm, erl['dpm'].values, sample_weight=eff_w.values)
    print(f"[SUCCESS] {cfg['display_name']} Combat Value (EFF) fitted on {len(erl):,} ERL player-games.")
    print(f"          DPM (vs GoldShare) R^2={r2_dpm:.3f} | Mit-to-Taken (vs eGPM) R^2={r2_mit:.3f}")

    if pos in {'top', 'jng'}:
        X_joint = np.column_stack([z_dpm_resid, z_mit_resid, erl['ally_gd15'].values / 1000.0])
        lj = LogisticRegression().fit(X_joint, erl['result'].values, sample_weight=eff_w.values)
        b_d, b_m = lj.coef_[0][0], lj.coef_[0][1]
        print(f"          [EMPIRICAL] Joint Win Betas -> DPM: {b_d:+.3f} | Mit-Ratio: {b_m:+.3f} "
              f"({100*b_d/(b_d+b_m):.1f}% / {100*b_m/(b_d+b_m):.1f}%)")
        q75_mit = erl['champ_base_mit_ratio'].quantile(0.75)
        q75_dpm = erl['champ_base_dpm'].quantile(0.75)
        print(f"          [ARCHETYPE] Tank Q4 mean EFF={erl[erl['champ_base_mit_ratio'] >= q75_mit]['raw_eff_score'].mean():+.3f} | "
              f"Carry Q4 mean EFF={erl[erl['champ_base_dpm'] >= q75_dpm]['raw_eff_score'].mean():+.3f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_combat_efficiency(args.role)