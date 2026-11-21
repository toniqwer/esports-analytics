import argparse
import os
import pandas as pd

from role_config import DATA_FILE, get_role_config, get_role_output_dir


def run_validation(role: str):
    cfg = get_role_config(role)
    out_dir = get_role_output_dir(role)
    pillar_codes = list(cfg['pillars'].keys())
    z_cols = [f'Z_{c}_Smoothed' for c in pillar_codes]

    print(f"\n===========================================================")
    print(f"  STAGE 4 VALIDATION SUITE — {cfg['display_name'].upper()}")
    print(f"===========================================================")

    master = pd.read_csv(os.path.join(out_dir, 'master_evaluation.csv'))

    # 1. Pillar Independence
    print("\n--- TEST 1: PILLAR INDEPENDENCE (Pearson Correlation Matrix) ---")
    corr = master[z_cols + ['Holistic_Impact_Score']].corr().round(3)
    corr.columns = pillar_codes + ['Composite']
    corr.index = pillar_codes + ['Composite']
    print(corr.to_string())

    # 2. Chronological Split-Half Reliability (Spearman-Brown Adjusted)
    print("\n--- TEST 2: INTRA-SPLIT RELIABILITY (Odd vs Even Chronological Games) ---")
    pillar_files = {
        'weighted_laning_score': os.path.join(out_dir, 'early_laning_rapm.csv'),
        'weighted_eff_score':    os.path.join(out_dir, 'efficiency_results.csv'),
        'weighted_macro_score':  os.path.join(out_dir, 'macro_results.csv'),
        'weighted_surv_score':   os.path.join(out_dir, 'survivability_results.csv'),
    }

    merged = None
    for code in pillar_codes:
        col = cfg['pillars'][code]['col']
        d = pd.read_csv(pillar_files[col])[['gameid', 'side', 'playername', col]].copy()
        d['side_norm'] = d['side'].str.lower()
        d = d[['gameid', 'side_norm', 'playername', col]]
        merged = d if merged is None else merged.merge(d, on=['gameid', 'side_norm', 'playername'], how='inner')

    # Attach exact game date for true chronological sorting
    dates = pd.read_csv(DATA_FILE, usecols=['gameid', 'date'], low_memory=False).drop_duplicates('gameid')
    merged = merged.merge(dates, on='gameid', how='left').sort_values(['playername', 'date', 'gameid'])
    merged['game_num'] = merged.groupby('playername').cumcount() + 1

    # Per-game standardized composite for overall split-half check
    merged['game_composite'] = 0.0
    for code in pillar_codes:
        col = cfg['pillars'][code]['col']
        z_g = (merged[col] - merged[col].mean()) / merged[col].std()
        merged['game_composite'] += cfg['pillars'][code]['weight'] * z_g

    half_a = merged[merged['game_num'] % 2 != 0]
    half_b = merged[merged['game_num'] % 2 == 0]

    metric_map = {cfg['pillars'][c]['col']: f"{c} ({cfg['pillars'][c]['label']})" for c in pillar_codes}
    metric_map['game_composite'] = 'Composite (Holistic)'
    m_cols = list(metric_map.keys())

    agg_a = half_a.groupby('playername').agg(games_a=('gameid', 'count'), **{c: (c, 'mean') for c in m_cols}).reset_index()
    agg_b = half_b.groupby('playername').agg(games_b=('gameid', 'count'), **{c: (c, 'mean') for c in m_cols}).reset_index()

    split_df = agg_a.merge(agg_b, on='playername', suffixes=('_A', '_B'))
    split_df = split_df[(split_df['games_a'] >= 5) & (split_df['games_b'] >= 5)]

    print(f"Qualifying players (>=5 games in both halves): {len(split_df)}")
    print(f"{'Pillar':<24s} | {'Raw r':>8s} | {'Spearman-Brown r_sb':>19s}")
    print("-" * 58)
    for col, label in metric_map.items():
        r = split_df[f'{col}_A'].corr(split_df[f'{col}_B'])
        r_sb = (2.0 * r) / (1.0 + r) if (1.0 + r) != 0 else float('nan')
        print(f"{label:<24s} | {r:>+8.3f} | {r_sb:>+19.3f}")

    # 3. Draft Context Audit
    if 'Z_Setup_Difficulty' in master.columns and master['Z_Setup_Difficulty'].notna().any():
        print("\n--- TEST 3: DRAFT CONTEXT AUDIT (Global Pro LOPO Z_Setup_Difficulty) ---")
        for col, lbl in zip(z_cols + ['Holistic_Impact_Score'], pillar_codes + ['Composite']):
            r = master[col].corr(master['Z_Setup_Difficulty'])
            print(f"  r({lbl:<12s}, Z_Setup_Difficulty) = {r:+.3f}")

    # 4. Distribution & Skew Check
    s = master['Holistic_Impact_Score']
    print(f"\n--- TEST 4: COMPOSITE DISTRIBUTION (n={len(master)}) ---")
    print(f"  Mean={s.mean():+.3f} | Median={s.median():+.3f} | Std={s.std():.3f} | Skew={s.skew():+.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_validation(args.role)