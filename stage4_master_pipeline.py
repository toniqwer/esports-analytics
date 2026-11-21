import argparse
import os
import numpy as np
import pandas as pd

from role_config import DATA_FILE, get_role_config, get_role_output_dir, load_league_weights


def robust_scale(series: pd.Series) -> pd.Series:
    med = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)
    if iqr == 0 or pd.isna(iqr):
        std = series.std()
        return (series - series.mean()) / (std if std > 0 else 1.0)
    return (series - med) / iqr


def run_master_pipeline(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    _, erl_leagues = load_league_weights()
    C = cfg['shrinkage_c']
    min_g = cfg['min_games']

    # Load all 4 Stage-2 pillar CSVs
    pillar_files = {
        'weighted_laning_score': os.path.join(out_dir, 'early_laning_rapm.csv'),
        'weighted_eff_score':    os.path.join(out_dir, 'efficiency_results.csv'),
        'weighted_macro_score':  os.path.join(out_dir, 'macro_results.csv'),
        'weighted_surv_score':   os.path.join(out_dir, 'survivability_results.csv'),
    }

    dfs = {}
    for col, path in pillar_files.items():
        d = pd.read_csv(path)
        agg = d.groupby('playername').agg(
            games=('gameid', 'count'),
            avg_weight=('effective_weight', 'mean'),
            shrunk=(col, lambda s: s.sum() / (len(s) + C)),
        ).reset_index()
        dfs[col] = agg

    # Merge all 4 pillars on playername
    pillar_codes = list(cfg['pillars'].keys())
    first_code = pillar_codes[0]
    first_col = cfg['pillars'][first_code]['col']

    master = dfs[first_col].rename(columns={'shrunk': f'Shrunk_{first_code}'})
    for code in pillar_codes[1:]:
        col = cfg['pillars'][code]['col']
        master = master.merge(
            dfs[col][['playername', 'shrunk']].rename(columns={'shrunk': f'Shrunk_{code}'}),
            on='playername',
            how='inner',
        )

    master = master[master['games'] >= min_g].copy()

    # Robust scale each pillar (Median / IQR) and compute weighted Holistic_Impact_Score
    z_cols = []
    master['Holistic_Impact_Score'] = 0.0
    for code in pillar_codes:
        z_col = f'Z_{code}_Smoothed'
        master[z_col] = robust_scale(master[f'Shrunk_{code}'])
        master['Holistic_Impact_Score'] += cfg['pillars'][code]['weight'] * master[z_col]
        z_cols.append(z_col)

    # Merge Stage 3 Contextual Audits (0% weight in Holistic_Impact_Score)
    setup_path = os.path.join(out_dir, 'setup_difficulty_results.csv')
    if os.path.exists(setup_path):
        setup = pd.read_csv(setup_path)[['playername', 'avg_expected_gd15', 'Z_Setup_Difficulty']]
        master = master.merge(setup, on='playername', how='left')
    else:
        master['avg_expected_gd15'] = np.nan
        master['Z_Setup_Difficulty'] = 0.0

    pool_path = os.path.join(out_dir, 'champion_pool_results.csv')
    if os.path.exists(pool_path):
        pool = pd.read_csv(pool_path)[[
            'playername', 'Unique_Champs', 'Viable_Unique_Champs',
            'Raw_Effective_Champs', 'Viable_Effective_Champs', 'Viable_Game_Share',
            'Consistent_Effective_Champs', 'Consistent_Game_Share', 'Consistency_Pool_Drop',
            'Flex_Dropoff_Z', 'Z_Viable_Pool_Depth',
        ]]
        master = master.merge(pool, on='playername', how='left')

    # Pair Team and League consistently from latest domestic row (fallback to EM)
    meta_raw = pd.read_csv(
        DATA_FILE,
        usecols=['gameid', 'date', 'league', 'position', 'playername', 'teamname'],
        low_memory=False,
    )
    meta_erl = meta_raw[(meta_raw['position'] == pos) & (meta_raw['league'].isin(erl_leagues))].dropna(
        subset=['playername']
    ).sort_values('date')

    dom_last = meta_erl[meta_erl['league'] != 'EM'].groupby('playername')[['teamname', 'league']].last()
    any_last = meta_erl.groupby('playername')[['teamname', 'league']].last()
    meta_paired = dom_last.combine_first(any_last).rename(columns={'teamname': 'Team', 'league': 'League'})

    master = master.merge(meta_paired, on='playername', how='left')
    master = master.sort_values('Holistic_Impact_Score', ascending=False).reset_index(drop=True)
    master.insert(0, 'Rank', master.index + 1)

    out_path = os.path.join(out_dir, 'master_evaluation.csv')
    master.to_csv(out_path, index=False)

    print(f"[SUCCESS] {cfg['display_name']} Master Evaluation compiled for {len(master)} eligible players -> {out_path}")

    print("\n--- PILLAR INDEPENDENCE (Correlation Matrix) ---")
    print(master[z_cols + ['Holistic_Impact_Score']].corr().round(3).to_string())

    if 'Z_Setup_Difficulty' in master.columns and master['Z_Setup_Difficulty'].notna().any():
        print("\n--- DRAFT CONTEXT AUDIT (Correlation with Global Pro LOPO Z_Setup_Difficulty) ---")
        for col in z_cols + ['Holistic_Impact_Score']:
            r = master[col].corr(master['Z_Setup_Difficulty'])
            print(f"  r({col:22s}, Z_Setup_Difficulty) = {r:+.3f}")

    disp = ['Rank', 'playername', 'Team', 'League', 'games', 'Holistic_Impact_Score'] + z_cols + ['Z_Setup_Difficulty']
    print(f"\n--- Top 15 ERL {cfg['display_name']}rs (Master Z-Scores) ---")
    print(master[disp].head(15).round(2).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_master_pipeline(args.role)