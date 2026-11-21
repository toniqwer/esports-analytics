import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from role_config import (
    DATA_FILE,
    compute_effective_weights,
    get_role_config,
    get_role_output_dir,
    load_league_weights,
)


def compute_global_lopo_baseline(df: pd.DataFrame, col: str, c_prior: float = 10.0) -> pd.Series:
    """Strictly Leave-One-Player-Out champion mean shrunk toward role global mean."""
    prior = df[col].mean()
    c_sum = df.groupby('champion')[col].transform('sum')
    c_cnt = df.groupby('champion')[col].transform('count')
    p_sum = df.groupby(['playername', 'champion'])[col].transform('sum')
    p_cnt = df.groupby(['playername', 'champion'])[col].transform('count')

    clean_sum = c_sum - p_sum
    clean_cnt = (c_cnt - p_cnt).clip(lower=0)
    return (clean_sum + c_prior * prior) / (clean_cnt + c_prior)


def run_combat_efficiency(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    weights, erl_leagues = load_league_weights()

    if pos not in {'top', 'mid'}:
        raise NotImplementedError(f"Combat efficiency currently supports 'top' and 'mid' (got '{pos}').")

    cols = [
        'gameid', 'league', 'split', 'side', 'position', 'playername', 'champion',
        'gamelength', 'result', 'golddiffat15', 'dpm', 'earned gpm', 'earnedgoldshare',
        'damagemitigatedperminute', 'damagetakenperminute'
    ]
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)
    req_cols = [c for c in cols if c != 'split']
    players_all = raw[raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])].dropna(
        subset=req_cols
    ).copy()
    players_all['side_norm'] = players_all['side'].str.lower()
    players_all['game_min'] = players_all['gamelength'] / 60.0
    players_all['ally_gd15'] = (
        players_all.groupby(['gameid', 'side_norm'])['golddiffat15'].transform('sum')
        - players_all['golddiffat15']
    ) / 4.0

    # Target role globally -> leak-free Global Pro LOPO champion baselines
    role_global = players_all[players_all['position'] == pos].copy()
    role_global['mit_to_taken'] = (
        role_global['damagemitigatedperminute'] / (role_global['damagetakenperminute'] + 1.0)
    )
    role_global['champ_base_dpm'] = compute_global_lopo_baseline(role_global, 'dpm', c_prior=10.0)
    role_global['champ_base_mit_ratio'] = compute_global_lopo_baseline(role_global, 'mit_to_taken', c_prior=10.0)

    # Filter to ERL games
    erl = role_global[role_global['league'].isin(erl_leagues)].copy()
    erl['effective_weight'] = compute_effective_weights(erl, weights)

    # 1. Offensive Output Residual: DPM conditioned on economic share, game length & LOPO champ baseline
    X_dpm = erl[['earnedgoldshare', 'game_min', 'champ_base_dpm']].values
    reg_dpm = LinearRegression()
    reg_dpm.fit(X_dpm, erl['dpm'].values, sample_weight=erl['effective_weight'].values)
    dpm_resid = erl['dpm'].values - reg_dpm.predict(X_dpm)
    z_dpm_resid = (dpm_resid - dpm_resid.mean()) / dpm_resid.std()

    if pos == 'top':
        # 2. Frontline Mitigation Efficiency: mitigated/taken conditioned on earned gpm, game length & LOPO baseline
        X_mit = erl[['earned gpm', 'game_min', 'champ_base_mit_ratio']].values
        reg_mit = LinearRegression()
        reg_mit.fit(X_mit, erl['mit_to_taken'].values, sample_weight=erl['effective_weight'].values)
        mit_resid = erl['mit_to_taken'].values - reg_mit.predict(X_mit)
        z_mit_resid = (mit_resid - mit_resid.mean()) / mit_resid.std()

        # Empirically validated 75/25 blend (proportional to win-impact betas)
        raw_blend = 0.75 * z_dpm_resid + 0.25 * z_mit_resid
        r2_mit = reg_mit.score(X_mit, erl['mit_to_taken'].values, sample_weight=erl['effective_weight'].values)
    else:
        z_mit_resid = np.zeros_like(z_dpm_resid)
        raw_blend = z_dpm_resid
        r2_mit = np.nan

    erl['z_dpm_resid'] = z_dpm_resid
    erl['z_mit_ratio_resid'] = z_mit_resid
    erl['raw_eff_score'] = (raw_blend - raw_blend.mean()) / raw_blend.std()
    erl['weighted_eff_score'] = erl['raw_eff_score'] * erl['effective_weight']

    out_cols = [
        'gameid', 'league', 'split', 'side', 'playername', 'champion',
        'effective_weight', 'z_dpm_resid', 'z_mit_ratio_resid',
        'raw_eff_score', 'weighted_eff_score'
    ]
    out_path = os.path.join(out_dir, 'efficiency_results.csv')
    erl[out_cols].to_csv(out_path, index=False)

    r2_dpm = reg_dpm.score(X_dpm, erl['dpm'].values, sample_weight=erl['effective_weight'].values)
    print(f"[SUCCESS] {cfg['display_name']} Combat Value (EFF) fitted on {len(erl):,} ERL player-games.")
    print(f"          DPM (vs GoldShare) R^2={r2_dpm:.3f} | Mit-to-Taken (vs eGPM) R^2={r2_mit:.3f}")

    if pos == 'top':
        X_joint = np.column_stack([z_dpm_resid, z_mit_resid, erl['ally_gd15'].values / 1000.0])
        lj = LogisticRegression().fit(X_joint, erl['result'].values, sample_weight=erl['effective_weight'].values)
        b_d, b_m = lj.coef_[0][0], lj.coef_[0][1]
        print(f"[EMPIRICAL CHECK] Joint Win Betas -> DPM: {b_d:+.3f} | Mit-Ratio: {b_m:+.3f} "
              f"(Implied: {100*b_d/(b_d+b_m):.1f}% / {100*b_m/(b_d+b_m):.1f}%)")

        q75_mit = erl['champ_base_mit_ratio'].quantile(0.75)
        q75_dpm = erl['champ_base_dpm'].quantile(0.75)
        tank_mean = erl[erl['champ_base_mit_ratio'] >= q75_mit]['raw_eff_score'].mean()
        carry_mean = erl[erl['champ_base_dpm'] >= q75_dpm]['raw_eff_score'].mean()
        print(f"[ARCHETYPE AUDIT] Top-Quartile Tank Champs mean EFF={tank_mean:+.3f} | Top-Quartile Carry Champs mean EFF={carry_mean:+.3f}")

    C = cfg['shrinkage_c']
    summary = erl.groupby('playername').agg(
        games=('gameid', 'count'),
        shrunk_eff=('weighted_eff_score', lambda s: s.sum() / (len(s) + C)),
    ).reset_index()
    summary = summary[summary['games'] >= cfg['min_games']].sort_values('shrunk_eff', ascending=False)
    print(f"\n--- Top 10 ERL {cfg['display_name']}rs (Combat Value EFF) ---")
    print(summary.head(10).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_combat_efficiency(args.role)