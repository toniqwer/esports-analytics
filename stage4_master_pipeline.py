import argparse
import os
import numpy as np
import pandas as pd

from role_config import DATA_FILE, get_role_config, get_role_output_dir, load_league_weights


def robust_scale(series: pd.Series) -> pd.Series:
    med = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)
    robust_std = iqr / 1.349
    if robust_std == 0 or pd.isna(robust_std):
        std = series.std()
        return (series - series.mean()) / (std if std > 0 else 1.0)
    return (series - med) / robust_std


def run_master_pipeline(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    _, erl_leagues = load_league_weights()
    C = cfg['shrinkage_c']
    min_g = cfg['min_games']

    # 1. Unified per-game inner merge across all 4 pillars (guarantees identical game set)
    pillar_files = {
        'weighted_laning_score': os.path.join(out_dir, 'early_laning_rapm.csv'),
        'weighted_eff_score':    os.path.join(out_dir, 'efficiency_results.csv'),
        'weighted_macro_score':  os.path.join(out_dir, 'macro_results.csv'),
        'weighted_surv_score':   os.path.join(out_dir, 'survivability_results.csv'),
    }

    pillar_codes = list(cfg['pillars'].keys())
    merged_games = None
    for idx, code in enumerate(pillar_codes):
        col = cfg['pillars'][code]['col']
        d = pd.read_csv(pillar_files[col])
        d['side_norm'] = d['side'].str.lower()
        keep = ['gameid', 'side_norm', 'playername', col] + (['effective_weight'] if idx == 0 else [])
        d = d[keep]
        merged_games = d if merged_games is None else merged_games.merge(
            d, on=['gameid', 'side_norm', 'playername'], how='inner'
        )

    # 2. Aggregate player-level means over unified games
    agg_dict = {'games': ('gameid', 'count'), 'avg_weight': ('effective_weight', 'mean')}
    for code in pillar_codes:
        agg_dict[f'Avg_{code}'] = (cfg['pillars'][code]['col'], 'mean')

    master = merged_games.groupby('playername').agg(**agg_dict).reset_index()
    master = master[master['games'] >= min_g].copy()

    # 3. Robust scale (iqr / 1.349) FIRST, then apply Empirical Bayes shrinkage toward true median 0.0
    master['Shrinkage_Factor'] = master['games'] / (master['games'] + C)
    z_cols = []
    master['Holistic_Impact_Score'] = 0.0
    for code in pillar_codes:
        z_raw_col = f'Z_{code}_Raw'
        z_col = f'Z_{code}_Smoothed'
        master[z_raw_col] = robust_scale(master[f'Avg_{code}'])
        master[z_col] = 2.5 * np.tanh((master[z_raw_col] * master['Shrinkage_Factor']) / 2.5)
        master['Holistic_Impact_Score'] += cfg['pillars'][code]['weight'] * master[z_col]
        z_cols.append(z_col)

    # 4. Merge Stage 3 Contextual Audits (0% OVR weight)
    setup_path = os.path.join(out_dir, 'setup_difficulty_results.csv')
    if os.path.exists(setup_path):
        setup = pd.read_csv(setup_path)[['playername', 'avg_expected_gd15', 'Z_Setup_Difficulty']]
        master = master.merge(setup, on='playername', how='left')
    else:
        master['avg_expected_gd15'] = np.nan
        master['Z_Setup_Difficulty'] = np.nan

    pool_path = os.path.join(out_dir, 'champion_pool_results.csv')
    if os.path.exists(pool_path):
        pool = pd.read_csv(pool_path)[[
            'playername', 'Unique_Champs', 'Viable_Unique_Champs', 'Flex_Games',
            'Raw_Effective_Champs', 'Viable_Effective_Champs', 'Viable_Game_Share',
            'Consistent_Effective_Champs', 'Consistent_Game_Share', 'Consistency_Pool_Drop',
            'Flex_Dropoff_Z', 'Z_Viable_Pool_Depth',
        ]]
        master = master.merge(pool, on='playername', how='left')

    # 5. Pair Team & League consistently from latest domestic row (fallback to EM)
    meta_raw = pd.read_csv(
        DATA_FILE, usecols=['gameid', 'date', 'league', 'position', 'playername', 'teamname'], low_memory=False
    )
    meta_erl = meta_raw[(meta_raw['position'] == pos) & (meta_raw['league'].isin(erl_leagues))].dropna(
        subset=['playername']
    ).sort_values('date')

    dom_last = meta_erl[~meta_erl['league'].isin({'EM', 'EUM'})].groupby('playername')[['teamname', 'league']].last()
    any_last = meta_erl.groupby('playername')[['teamname', 'league']].last()
    meta_paired = dom_last.combine_first(any_last).rename(columns={'teamname': 'Team', 'league': 'League'})

    master = master.merge(meta_paired, on='playername', how='left')
    master = master.sort_values('Holistic_Impact_Score', ascending=False).reset_index(drop=True)
    master.insert(0, 'Rank', master.index + 1)

    out_path = os.path.join(out_dir, 'master_evaluation.csv')
    master.to_csv(out_path, index=False)

    print(f"[SUCCESS] {cfg['display_name']} Master Evaluation compiled for {len(master)} eligible players "
          f"({len(merged_games):,} unified player-games) -> {out_path}")

    disp = ['Rank', 'playername', 'Team', 'League', 'games', 'Holistic_Impact_Score'] + z_cols + ['Z_Setup_Difficulty']
    print(f"\n--- Top 15 ERL {cfg['plural_name']} (Master Z-Scores) ---")
    print(master[disp].head(15).round(2).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_master_pipeline(args.role)