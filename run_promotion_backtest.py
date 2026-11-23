import os
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from role_config import ROLE_CONFIGS

FILE_2025 = '2025_LoL_esports_match_data_from_OraclesElixir.csv'
FILE_2026 = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
WEIGHTS_2025 = 'dynamic_league_weights_2025.csv'
OUT_2025_ERL = 'outputs_2025_erl'
OUT_2026_LEC = 'outputs_2026_lec'
OUT_BACKTEST = 'outputs_backtest'

ROLES = ['top', 'jng', 'mid', 'bot', 'sup']
STAGES = [
    'stage3_setup_difficulty.py',
    'stage2_laning_rapm.py',
    'stage2_combat_efficiency.py',
    'stage2_macro_impact.py',
    'stage2_survivability.py',
    'stage3_champion_pool.py',
    'stage4_master_pipeline.py',
]

# Non-franchise 2026 guest/relegation squads separated for clean Selection Validity
LEC_GUEST_TEAMS = {'Los Ratones', 'Karmine Corp Blue'}
OTHER_T1_LEAGUES = {'LCK', 'LCP', 'LCS', 'LPL'}
OTHER_T1_GUEST_TEAMS = {'Maryville University'}


def build_2025_league_weights():
    """Replicates calculate_league_weights.py strictly on 2025 data (zero 2026 leakage)."""
    df = pd.read_csv(FILE_2025, usecols=['gameid', 'league', 'position', 'teamname', 'result'], low_memory=False)
    teams_all = df[df['position'] == 'team'].dropna(subset=['league', 'teamname', 'result']).copy()

    domestic = teams_all[teams_all['league'] != 'EM']
    team_league_map = (
        domestic.groupby('teamname')['league']
        .agg(lambda x: x.mode().iloc[0] if not x.empty else 'Unknown')
        .reset_index()
        .rename(columns={'league': 'domestic_league'})
    )

    em_games = teams_all[teams_all['league'] == 'EM'].merge(team_league_map, on='teamname', how='inner')
    ls = em_games.groupby('domestic_league').agg(
        EM_Games_Played=('gameid', 'count'),
        EM_Wins=('result', 'sum'),
    ).reset_index()
    ls['EM_Win_Rate'] = ls['EM_Wins'] / ls['EM_Games_Played']

    global_avg_wr = ls['EM_Win_Rate'].mean()
    ls['Dynamic_Weight'] = 0.40 + ((ls['EM_Win_Rate'] / global_avg_wr) * 0.60)
    em_row = pd.DataFrame([{'domestic_league': 'EM', 'EM_Games_Played': 0, 'EM_Wins': 0, 'EM_Win_Rate': 1.0, 'Dynamic_Weight': 1.6}])
    ls = pd.concat([ls, em_row], ignore_index=True).sort_values('Dynamic_Weight', ascending=False)
    ls[['domestic_league', 'Dynamic_Weight']].to_csv(WEIGHTS_2025, index=False)

    print("=== 1. 2025 EMEA MASTERS LEAGUE STRENGTH WEIGHTS (LEAK-FREE) ===")
    for _, r in ls.iterrows():
        print(f"  {r['domestic_league']:<6} | EM Games: {int(r['EM_Games_Played']):>3d} | "
              f"WR: {r['EM_Win_Rate']*100:>5.1f}% | Weight: {r['Dynamic_Weight']:.3f}")


def run_staged_cohort(label: str, env_overrides: dict):
    print(f"\n===========================================================")
    print(f"  RUNNING 5-ROLE PIPELINE: {label}")
    print(f"===========================================================")
    env = os.environ.copy()
    env.update(env_overrides)
    for role in ROLES:
        print(f"\n--- {label} | Role: {role.upper()} ---")
        for script in STAGES:
            subprocess.run([sys.executable, script, '--role', role], env=env, check=True)


def load_unified_evals(out_root: str) -> pd.DataFrame:
    """Loads all 5 roles and aligns role-specific pillars to unified P1..P4 slots."""
    frames = []
    for role in ROLES:
        path = os.path.join(out_root, role, 'master_evaluation.csv')
        df = pd.read_csv(path)
        codes = list(ROLE_CONFIGS[role]['pillars'].keys())
        df['Role'] = role
        df['Role_Pct'] = (1.0 - (df['Rank'] - 1) / max(len(df) - 1, 1)) * 100.0
        for idx, code in enumerate(codes, start=1):
            df[f'Z_P{idx}'] = df[f'Z_{code}_Smoothed']
        keep = [
            'Role', 'Rank', 'Role_Pct', 'playername', 'Team', 'League', 'games',
            'Holistic_Impact_Score', 'Z_P1', 'Z_P2', 'Z_P3', 'Z_P4', 'Z_Setup_Difficulty'
        ]
        frames.append(df[keep])
    return pd.concat(frames, ignore_index=True)


def evaluate_backtest():
    os.makedirs(OUT_BACKTEST, exist_ok=True)
    erl25 = load_unified_evals(OUT_2025_ERL)
    lec26 = load_unified_evals(OUT_2026_LEC)

    # Identify 2026 non-LEC Tier-1 franchise call-ups (LCP/LCS/LCK/LPL) directly from 2026 CSV
    raw26 = pd.read_csv(FILE_2026, usecols=['gameid', 'league', 'position', 'playername', 'teamname'], low_memory=False)
    other_t1 = (
        raw26[raw26['position'].isin(ROLES) & raw26['league'].isin(OTHER_T1_LEAGUES)]
        .dropna(subset=['playername'])
        .groupby(['position', 'playername'])
        .agg(t1_games=('gameid', 'count'), t1_league=('league', 'last'), t1_team=('teamname', 'last'))
        .reset_index()
        .rename(columns={'position': 'Role'})
    )
    other_t1_franch = other_t1[~other_t1['t1_team'].isin(OTHER_T1_GUEST_TEAMS)]

    lec_map = lec26.set_index(['Role', 'playername'])['Team'].to_dict()
    ot1_map = other_t1_franch.set_index(['Role', 'playername'])[['t1_league', 't1_team']].to_dict('index')

    def classify_2026(row):
        key = (row['Role'], row['playername'])
        if key in lec_map:
            return 'LEC Versus Guest' if lec_map[key] in LEC_GUEST_TEAMS else 'LEC Franchise'
        if key in ot1_map:
            return f"Global T1 ({ot1_map[key]['t1_league']})"
        return 'Not Promoted'

    erl25['Status_2026'] = erl25.apply(classify_2026, axis=1)
    erl25['Is_LEC_Franchise'] = erl25['Status_2026'] == 'LEC Franchise'
    erl25['Is_Any_T1_Franchise'] = erl25['Status_2026'].str.contains('Franchise|Global T1')
    erl25['Is_All_LEC'] = erl25['Status_2026'].isin(['LEC Franchise', 'LEC Versus Guest'])

    # =========================================================================
    # TEST A: SELECTION VALIDITY (2025 ERL RATINGS -> 2026 PROMOTION)
    # =========================================================================
    print("\n======================================================================")
    print("  TEST A: SELECTION VALIDITY (2025 ERL RATINGS -> 2026 PROMOTION)")
    print("======================================================================")
    cohorts = [
        ('Strict LEC Franchise Call-Ups',   'Is_LEC_Franchise'),
        ('All Global T1 Franchise Call-Ups', 'Is_Any_T1_Franchise'),
        ('All LEC (incl. Versus Guests)',    'Is_All_LEC'),
    ]
    sel_rows = []
    for label, flag in cohorts:
        y_true = erl25[flag].astype(int).values
        scores = erl25['Holistic_Impact_Score'].values
        auc = roc_auc_score(y_true, scores)
        pos_s = erl25[erl25[flag]]['Holistic_Impact_Score']
        neg_s = erl25[~erl25[flag]]['Holistic_Impact_Score']
        _, pval = mannwhitneyu(pos_s, neg_s, alternative='greater')
        top15_hit = (erl25[erl25[flag]]['Rank'] <= 15).mean() * 100.0
        top25p_hit = (erl25[erl25[flag]]['Role_Pct'] >= 75.0).mean() * 100.0
        med_pct = erl25[erl25[flag]]['Role_Pct'].median()
        sel_rows.append({
            'Cohort': label, 'N_Promoted': int(y_true.sum()), 'N_Total_ERL': len(erl25),
            'ROC_AUC': round(auc, 3), 'MWU_p': pval,
            'Promoted_Mean_Z': round(pos_s.mean(), 3), 'NonProm_Mean_Z': round(neg_s.mean(), 3),
            'Median_Role_Pct': round(med_pct, 1), 'In_Top15_Role_%': round(top15_hit, 1),
            'In_Top25%_Role': round(top25p_hit, 1),
        })
        print(f"\n[{label}] (n={int(y_true.sum())} / {len(erl25)} eligible 2025 ERL players)")
        print(f"  ROC-AUC = {auc:.3f} | Mann-Whitney p = {pval:.2e}")
        print(f"  Mean 2025 Z: Promoted {pos_s.mean():+.3f} vs Non-Promoted {neg_s.mean():+.3f}")
        print(f"  Median 2025 Role Percentile: {med_pct:.1f}th | In Role Top-15: {top15_hit:.1f}% | In Role Top-25%: {top25p_hit:.1f}%")

    print("\n--- Per-Role Selection ROC-AUC (Strict Global T1 Franchise Call-Ups) ---")
    for role in ROLES:
        sub = erl25[erl25['Role'] == role]
        n_p = int(sub['Is_Any_T1_Franchise'].sum())
        if n_p > 0:
            auc_r = roc_auc_score(sub['Is_Any_T1_Franchise'].astype(int), sub['Holistic_Impact_Score'])
            ranks = sorted(sub[sub['Is_Any_T1_Franchise']]['Rank'].tolist())
            print(f"  {role.upper():3s} (n={n_p:>2d} / {len(sub):>3d}): ROC-AUC = {auc_r:.3f} | 2025 ERL Ranks = {ranks}")

    pd.DataFrame(sel_rows).to_csv(os.path.join(OUT_BACKTEST, 'selection_summary.csv'), index=False)

    # =========================================================================
    # TEST B: TRANSLATION VALIDITY (2025 ERL Z -> 2026 LEC Z)
    # =========================================================================
    trans = erl25.merge(
        lec26, on=['Role', 'playername'], how='inner', suffixes=('_25ERL', '_26LEC')
    )
    trans['Delta_Comp'] = trans['Holistic_Impact_Score_26LEC'] - trans['Holistic_Impact_Score_25ERL']
    trans = trans.sort_values(['Status_2026', 'Holistic_Impact_Score_25ERL'], ascending=[True, False])

    print("\n======================================================================")
    print(f"  TEST B: TRANSLATION VALIDITY (2025 ERL -> 2026 LEC, n={len(trans)})")
    print("======================================================================")
    for grp_name, sub in [
        ('Strict LEC Franchise Call-Ups', trans[trans['Status_2026'] == 'LEC Franchise']),
        ('All LEC Appearances (incl. Versus Guests)', trans),
    ]:
        print(f"\n[{grp_name}] (n={len(sub)})")
        print(f"  {'Metric':<22s} | {'Pearson r':>9s} | {'p-val':>8s} | {'Spearman rho':>12s} | {'Mean 25->26 Delta':>17s}")
        print("  " + "-" * 78)
        pairs = [
            ('Composite (Holistic)', 'Holistic_Impact_Score_25ERL', 'Holistic_Impact_Score_26LEC'),
            ('P1 (Early / RAPM)',    'Z_P1_25ERL', 'Z_P1_26LEC'),
            ('P2 (Combat / Vision)', 'Z_P2_25ERL', 'Z_P2_26LEC'),
            ('P3 (Macro / Obj/Ply)', 'Z_P3_25ERL', 'Z_P3_26LEC'),
            ('P4 (Survivability)',   'Z_P4_25ERL', 'Z_P4_26LEC'),
        ]
        for lbl, c25, c26 in pairs:
            r, pr = pearsonr(sub[c25], sub[c26])
            rho, _ = spearmanr(sub[c25], sub[c26])
            delta = (sub[c26] - sub[c25]).mean()
            print(f"  {lbl:<22s} | {r:>+9.3f} | {pr:>8.4f} | {rho:>+12.3f} | {delta:>+17.3f}")

    disp_cols = [
        'Role', 'playername', 'Status_2026', 'League_25ERL', 'games_25ERL', 'Rank_25ERL',
        'Holistic_Impact_Score_25ERL', 'Team_26LEC', 'games_26LEC', 'Rank_26LEC',
        'Holistic_Impact_Score_26LEC', 'Delta_Comp'
    ]
    print("\n--- PLAYER-BY-PLAYER 2025 ERL -> 2026 LEC TRANSLATION TABLE ---")
    print(trans[disp_cols].round(2).to_string(index=False))

    trans.to_csv(os.path.join(OUT_BACKTEST, 'translation_cohort.csv'), index=False)
    print(f"\n[SUCCESS] Backtest CSVs saved to ./{OUT_BACKTEST}/")


if __name__ == '__main__':
    build_2025_league_weights()
    run_staged_cohort('2025 ERL', {
        'PIPELINE_DATA_FILE': FILE_2025,
        'PIPELINE_WEIGHTS_FILE': WEIGHTS_2025,
        'PIPELINE_OUTPUT_ROOT': OUT_2025_ERL,
        'PIPELINE_TARGET_LEAGUES': '',
    })
    run_staged_cohort('2026 LEC', {
        'PIPELINE_DATA_FILE': FILE_2026,
        'PIPELINE_WEIGHTS_FILE': 'dynamic_league_weights.csv',
        'PIPELINE_OUTPUT_ROOT': OUT_2026_LEC,
        'PIPELINE_TARGET_LEAGUES': 'LEC',
    })
    evaluate_backtest()