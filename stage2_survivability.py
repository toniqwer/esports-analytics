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


def run_survivability(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    weights, erl_leagues = load_league_weights()

    if pos not in {'top', 'mid'}:
        raise NotImplementedError(f"Survivability currently supports 'top' and 'mid' (got '{pos}').")

    cols = [
        'gameid', 'league', 'split', 'side', 'position', 'playername', 'champion',
        'gamelength', 'deaths', 'deathsat15'
    ]
    req_cols = [c for c in cols if c != 'split']
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)
    players = raw[raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])].dropna(
        subset=req_cols
    ).copy()
    players['side_norm'] = players['side'].str.lower()
    players['game_min'] = players['gamelength'] / 60.0
    players['post15_min'] = (players['game_min'] - 15.0).clip(lower=0.0)

    # Non-overlapping death phases: 0-15m vs 15m+ (eliminates double-counting)
    players['deaths_post15'] = (players['deaths'] - players['deathsat15']).clip(lower=0.0)

    team_deaths = players.groupby(['gameid', 'side_norm'])['deaths'].transform('sum')
    players['ally_deaths'] = team_deaths - players['deaths']

    team_deaths15 = players.groupby(['gameid', 'side_norm'])['deathsat15'].transform('sum')
    players['ally_deaths15'] = team_deaths15 - players['deathsat15']

    team_deaths_p15 = players.groupby(['gameid', 'side_norm'])['deaths_post15'].transform('sum')
    players['ally_deaths_post15'] = team_deaths_p15 - players['deaths_post15']

    # Target role globally -> Global Pro LOPO champion death baselines
    role_global = players[players['position'] == pos].copy()
    role_global['champ_base_deaths'] = compute_global_lopo_baseline(role_global, 'deaths', c_prior=10.0)
    role_global['champ_base_deaths15'] = compute_global_lopo_baseline(role_global, 'deathsat15', c_prior=10.0)
    role_global['champ_base_deaths_post15'] = compute_global_lopo_baseline(role_global, 'deaths_post15', c_prior=10.0)

    erl = role_global[role_global['league'].isin(erl_leagues)].copy()
    erl['effective_weight'] = compute_effective_weights(erl, weights)

    # Attach pre-game LTPO matchup expectation (avoids post-treatment bias from realized GD@15)
    lopo_path = os.path.join(out_dir, 'game_lopo_matchups.csv')
    if os.path.exists(lopo_path):
        lopo = pd.read_csv(lopo_path)[['gameid', 'side', 'playername', 'ltpo_expected_gd15']]
        lopo['side_norm'] = lopo['side'].str.lower()
        erl = erl.merge(
            lopo[['gameid', 'side_norm', 'playername', 'ltpo_expected_gd15']],
            on=['gameid', 'side_norm', 'playername'],
            how='left',
        )
        erl['ltpo_expected_gd15'] = erl['ltpo_expected_gd15'].fillna(0.0)
    else:
        erl['ltpo_expected_gd15'] = 0.0

    if pos == 'top':
        # Model A: Post-15m Teamfight & Side-Lane Survival (15m+ deaths)
        X_p15 = erl[['post15_min', 'champ_base_deaths_post15', 'ally_deaths_post15']].values
        reg_p15 = LinearRegression().fit(X_p15, erl['deaths_post15'].values, sample_weight=erl['effective_weight'].values)
        p15_resid = reg_p15.predict(X_p15) - erl['deaths_post15'].values
        z_p15 = (p15_resid - p15_resid.mean()) / p15_resid.std()

        # Model B: Early Anti-Gank Discipline (0-15m deaths)
        X_early = erl[['champ_base_deaths15', 'ally_deaths15', 'ltpo_expected_gd15']].values
        reg_early = LinearRegression().fit(X_early, erl['deathsat15'].values, sample_weight=erl['effective_weight'].values)
        early_resid = reg_early.predict(X_early) - erl['deathsat15'].values
        z_early = (early_resid - early_resid.mean()) / early_resid.std()

        # Empirically validated 65/35 non-overlapping split (r = 0.107)
        raw_blend = 0.65 * z_p15 + 0.35 * z_early
        r2_main = reg_p15.score(X_p15, erl['deaths_post15'].values, sample_weight=erl['effective_weight'].values)
        r2_early = reg_early.score(X_early, erl['deathsat15'].values, sample_weight=erl['effective_weight'].values)
    else:
        X_full = erl[['game_min', 'champ_base_deaths', 'ally_deaths']].values
        reg_full = LinearRegression().fit(X_full, erl['deaths'].values, sample_weight=erl['effective_weight'].values)
        full_resid = reg_full.predict(X_full) - erl['deaths'].values
        z_p15 = (full_resid - full_resid.mean()) / full_resid.std()
        z_early = np.zeros_like(z_p15)
        raw_blend = z_p15
        r2_main = reg_full.score(X_full, erl['deaths'].values, sample_weight=erl['effective_weight'].values)
        r2_early = np.nan

    erl['z_post15_surv'] = z_p15
    erl['z_early_surv'] = z_early
    erl['raw_surv_score'] = (raw_blend - raw_blend.mean()) / raw_blend.std()
    erl['weighted_surv_score'] = erl['raw_surv_score'] * erl['effective_weight']

    out_cols = [
        'gameid', 'league', 'split', 'side', 'playername', 'champion',
        'effective_weight', 'z_post15_surv', 'z_early_surv',
        'raw_surv_score', 'weighted_surv_score'
    ]
    out_path = os.path.join(out_dir, 'survivability_results.csv')
    erl[out_cols].to_csv(out_path, index=False)

    print(f"[SUCCESS] {cfg['display_name']} Survivability (SUR) fitted on {len(erl):,} ERL player-games.")
    print(f"          Post-15m Deaths R^2={r2_main:.3f} | Early 0-15m Anti-Gank R^2={r2_early:.3f}")

    C = cfg['shrinkage_c']
    summary = erl.groupby('playername').agg(
        games=('gameid', 'count'),
        shrunk_surv=('weighted_surv_score', lambda s: s.sum() / (len(s) + C)),
    ).reset_index()
    summary = summary[summary['games'] >= cfg['min_games']].sort_values('shrunk_surv', ascending=False)
    print(f"\n--- Top 10 ERL {cfg['display_name']}rs (Survivability SUR) ---")
    print(summary.head(10).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_survivability(args.role)