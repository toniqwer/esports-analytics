import argparse
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from role_config import ROLE_CONFIGS

ROLES = ['top', 'jng', 'mid', 'bot', 'sup']
TRANSITIONS = [(2022, 2023), (2023, 2024), (2024, 2025), (2025, 2026)]
OUT_ROOT = 'outputs_multiyear'
LEC_2026_GUEST_TEAMS = {'Los Ratones', 'Karmine Corp Blue'}

STAGES = [
    'stage3_setup_difficulty.py',
    'stage2_laning_rapm.py',
    'stage2_combat_efficiency.py',
    'stage2_macro_impact.py',
    'stage2_survivability.py',
    'stage3_champion_pool.py',
    'stage4_master_pipeline.py',
]


def robust_scale(series: pd.Series) -> pd.Series:
    med = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)
    rstd = iqr / 1.349
    if rstd == 0 or pd.isna(rstd):
        std = series.std()
        return (series - series.mean()) / (std if std > 0 else 1.0)
    return (series - med) / rstd


def std_z(series: pd.Series) -> pd.Series:
    std = series.std()
    return (series - series.mean()) / std if (std and not pd.isna(std)) else pd.Series(0.0, index=series.index)


def run_season(label: str, out_dir: str, env_overrides: dict, skip_existing: bool):
    marker = os.path.join(out_dir, 'sup', 'master_evaluation.csv')
    if skip_existing and os.path.exists(marker):
        print(f"[SKIP] {label} already exists in {out_dir}/")
        return

    print(f"\n>>> Running 5-Role Pipeline: {label} -> {out_dir}/")
    env = os.environ.copy()
    env.update(env_overrides)
    for role in ROLES:
        for script in STAGES:
            res = subprocess.run([sys.executable, script, '--role', role], env=env, capture_output=True, text=True)
            if res.returncode != 0:
                print(res.stdout)
                print(res.stderr)
                raise RuntimeError(f"Failed {script} --role {role} for {label}")
    print(f"[OK] Completed {label}")


def build_season_table(out_dir: str, raw_df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for role in ROLES:
        rdir = os.path.join(out_dir, role)
        mst = pd.read_csv(os.path.join(rdir, 'master_evaluation.csv'))
        cfg = ROLE_CONFIGS[role]
        codes = list(cfg['pillars'].keys())
        C = cfg['shrinkage_c']

        lan = pd.read_csv(os.path.join(rdir, 'early_laning_rapm.csv'))[['gameid', 'side', 'playername', 'raw_laning_adj']]
        eff = pd.read_csv(os.path.join(rdir, 'efficiency_results.csv'))[['gameid', 'side', 'playername', 'raw_eff_score']]
        mac = pd.read_csv(os.path.join(rdir, 'macro_results.csv'))[['gameid', 'side', 'playername', 'raw_macro_score']]
        sur = pd.read_csv(os.path.join(rdir, 'survivability_results.csv'))[['gameid', 'side', 'playername', 'raw_surv_score']]
        for d in (lan, eff, mac, sur):
            d['side_norm'] = d['side'].str.lower()

        g_keys = (
            lan[['gameid', 'side_norm', 'playername', 'raw_laning_adj']]
            .merge(eff[['gameid', 'side_norm', 'playername', 'raw_eff_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
            .merge(mac[['gameid', 'side_norm', 'playername', 'raw_macro_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
            .merge(sur[['gameid', 'side_norm', 'playername', 'raw_surv_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
        )

        r_role = raw_df[raw_df['position'] == role][
            ['gameid', 'side_norm', 'playername', 'result', 'kills', 'deaths', 'assists', 'golddiffat15', 'dpm', 'visionscore', 'gamelength']
        ].copy()
        r_role['vspm_calc'] = r_role['visionscore'] / (r_role['gamelength'] / 60.0)
        g_full = g_keys.merge(r_role, on=['gameid', 'side_norm', 'playername'], how='inner')

        agg = g_full.groupby('playername').agg(
            raw_p1=('raw_laning_adj', 'mean'),
            raw_p2=('raw_eff_score', 'mean'),
            raw_p3=('raw_macro_score', 'mean'),
            raw_p4=('raw_surv_score', 'mean'),
            raw_wr=('result', 'mean'),
            k_sum=('kills', 'sum'),
            a_sum=('assists', 'sum'),
            d_sum=('deaths', 'sum'),
            raw_gd15=('golddiffat15', 'mean'),
            raw_dpm=('dpm', 'mean'),
            raw_vspm=('vspm_calc', 'mean'),
        ).reset_index()
        agg['raw_kda'] = (agg['k_sum'] + agg['a_sum']) / agg['d_sum'].clip(lower=1.0)
        agg['raw_output'] = agg['raw_vspm'] if role == 'sup' else agg['raw_dpm']

        df = mst.merge(agg, on='playername', how='inner')
        df['Role'] = role
        df['Role_Pct'] = (1.0 - (df['Rank'] - 1) / max(len(df) - 1, 1)) * 100.0
        for i, code in enumerate(codes, 1):
            df[f'Z_P{i}'] = df[f'Z_{code}_Smoothed']
        df['Indiv_3P_Z'] = (df['Z_P1'] + df['Z_P2'] + df['Z_P4']) / 3.0

        # Context Skill Only ablation (identical tanh compression & shrinkage, zero league weights)
        shrink = df['games'] / (df['games'] + C)
        df['Skill_Only_Z'] = 0.25 * sum(
            2.5 * np.tanh((robust_scale(df[f'raw_p{i}']) * shrink) / 2.5) for i in range(1, 5)
        )
        df['League_Wt_Only'] = df['avg_weight']

        # Role-standardized Naive Baselines
        df['Naive_WR_Z'] = std_z(df['raw_wr'])
        df['Naive_KDA_Z'] = std_z(df['raw_kda'])
        df['Naive_GD15_Z'] = std_z(df['raw_gd15'])
        df['Naive_Output_Z'] = std_z(df['raw_output'])
        df['Naive_Box_Comp_Z'] = 0.25 * (df['Naive_WR_Z'] + df['Naive_KDA_Z'] + df['Naive_GD15_Z'] + df['Naive_Output_Z'])

        keep = [
            'Role', 'Rank', 'Role_Pct', 'playername', 'Team', 'League', 'games', 'avg_weight',
            'Holistic_Impact_Score', 'Indiv_3P_Z', 'Skill_Only_Z', 'League_Wt_Only',
            'Z_P1', 'Z_P2', 'Z_P3', 'Z_P4',
            'raw_wr', 'Naive_WR_Z', 'Naive_KDA_Z', 'Naive_GD15_Z', 'Naive_Output_Z', 'Naive_Box_Comp_Z'
        ]
        frames.append(df[keep])
    return pd.concat(frames, ignore_index=True)


def paired_bootstrap_auc_diff(y_true, s_model, s_base, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(roc_auc_score(yb, s_model[idx]) - roc_auc_score(yb, s_base[idx]))
    diffs = np.asarray(diffs)
    obs = roc_auc_score(y_true, s_model) - roc_auc_score(y_true, s_base)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))
    return obs, lo, hi, min(p_two, 1.0)


def top15_capture(df: pd.DataFrame, score_col: str, flag_col: str) -> float:
    ranks = df.groupby(['Year_ERL', 'Role'])[score_col].rank(ascending=False, method='min')
    return (ranks[df[flag_col]] <= 15).mean() * 100.0


def main(skip_existing: bool):
    os.makedirs(OUT_ROOT, exist_ok=True)
    summary_dir = os.path.join(OUT_ROOT, 'summary')
    os.makedirs(summary_dir, exist_ok=True)

    # 1. Build leak-free LOTO weights & run 2022-2025 ERL and 2023-2026 LEC pipelines
    for y_erl, y_lec in TRANSITIONS:
        f_erl = f'{y_erl}_LoL_esports_match_data_from_OraclesElixir.csv'
        f_lec = f'{y_lec}_LoL_esports_match_data_from_OraclesElixir.csv'
        w_erl = os.path.join(OUT_ROOT, f'loto_weights_{y_erl}.csv')

        if not (skip_existing and os.path.exists(w_erl)):
            subprocess.run([sys.executable, 'calculate_league_weights.py', '--data-file', f_erl, '--out-file', w_erl], check=True)

        run_season(f'{y_erl} ERL', os.path.join(OUT_ROOT, f'erl_{y_erl}'), {
            'PIPELINE_DATA_FILE': f_erl,
            'PIPELINE_WEIGHTS_FILE': w_erl,
            'PIPELINE_OUTPUT_ROOT': os.path.join(OUT_ROOT, f'erl_{y_erl}'),
            'PIPELINE_TARGET_LEAGUES': '',
        }, skip_existing)

        run_season(f'{y_lec} LEC', os.path.join(OUT_ROOT, f'lec_{y_lec}'), {
            'PIPELINE_DATA_FILE': f_lec,
            'PIPELINE_WEIGHTS_FILE': w_erl,
            'PIPELINE_OUTPUT_ROOT': os.path.join(OUT_ROOT, f'lec_{y_lec}'),
            'PIPELINE_TARGET_LEAGUES': 'LEC',
        }, skip_existing)

    # 2. Check 2025 Support Top 10 after LOTO + tanh fix (Rekkles audit)
    sup25 = pd.read_csv(os.path.join(OUT_ROOT, 'erl_2025', 'sup', 'master_evaluation.csv'))
    print("\n============================================================================")
    print("  SANITY CHECK: 2025 ERL SUPPORT TOP 10 (POST-LOTO + TANH COMPRESSION)")
    print("============================================================================")
    print(sup25[['Rank', 'playername', 'Team', 'League', 'games', 'Holistic_Impact_Score',
                 'Z_RME_Smoothed', 'Z_VIS_Smoothed', 'Z_PLY_Smoothed', 'Z_SUR_Smoothed']].head(10).round(2).to_string(index=False))

    # 3. Pool all 4 transitions
    use_cols = [
        'gameid', 'side', 'position', 'playername', 'league', 'teamname',
        'result', 'kills', 'deaths', 'assists', 'golddiffat15', 'dpm', 'visionscore', 'gamelength'
    ]
    raw_cache = {}
    for y in [2022, 2023, 2024, 2025, 2026]:
        df = pd.read_csv(f'{y}_LoL_esports_match_data_from_OraclesElixir.csv', usecols=use_cols, low_memory=False)
        df['side_norm'] = df['side'].str.lower()
        raw_cache[y] = df

    pooled_erl, pooled_trans = [], []
    for y1, y2 in TRANSITIONS:
        e_df = build_season_table(os.path.join(OUT_ROOT, f'erl_{y1}'), raw_cache[y1])
        l_df = build_season_table(os.path.join(OUT_ROOT, f'lec_{y2}'), raw_cache[y2])
        e_df['Year_ERL'] = y1
        e_df['Year_LEC'] = y2

        # Check who already played >=10 LEC games in y1 (bounce-backs vs pure call-ups)
        y1_lec_cnt = raw_cache[y1][(raw_cache[y1]['league'] == 'LEC') & (raw_cache[y1]['position'].isin(ROLES))].groupby(['position', 'playername']).size()
        l_map = l_df.set_index(['Role', 'playername'])['Team'].to_dict()

        is_franch, is_pure, is_all_lec = [], [], []
        for r, p in zip(e_df['Role'], e_df['playername']):
            if (r, p) in l_map:
                guest = (y2 == 2026 and l_map[(r, p)] in LEC_2026_GUEST_TEAMS)
                is_all_lec.append(True)
                is_franch.append(not guest)
                is_pure.append((not guest) and (y1_lec_cnt.get((r, p), 0) < 10))
            else:
                is_all_lec.append(False); is_franch.append(False); is_pure.append(False)

        e_df['Is_Strict_Franchise'] = is_franch
        e_df['Is_Pure_Callup'] = is_pure
        e_df['Is_All_LEC'] = is_all_lec
        pooled_erl.append(e_df)

        tr = e_df.merge(l_df, on=['Role', 'playername'], how='inner', suffixes=('_ERL', '_LEC'))
        pooled_trans.append(tr)

    erl_all = pd.concat(pooled_erl, ignore_index=True)
    trans_all = pd.concat(pooled_trans, ignore_index=True)

    # =========================================================================
    # PART 1: POOLED 4-SEASON SELECTION VALIDITY vs ABLATIONS & NAIVE BASELINES
    # =========================================================================
    models = [
        ('Full Pipeline (LOTO + Tanh)',     'Holistic_Impact_Score'),
        ('Ablation: Context Skill Only',    'Skill_Only_Z'),
        ('Ablation: League Strength Only',  'League_Wt_Only'),
        ('Naive 4-Stat Box Composite',      'Naive_Box_Comp_Z'),
        ('Naive Raw Win Rate',              'Naive_WR_Z'),
        ('Naive Raw KDA',                   'Naive_KDA_Z'),
        ('Naive Raw GD@15',                 'Naive_GD15_Z'),
        ('Naive Raw DPM / VSPM (Sup)',      'Naive_Output_Z'),
    ]

    print("\n============================================================================================")
    print(f"  PART 1: POOLED 4-SEASON SELECTION VALIDITY (2022->2026, N={len(erl_all):,} ERL Player-Seasons)")
    print("============================================================================================")
    sel_out = []
    for cname, flag in [
        ('Strict LEC Franchise Call-Ups', 'Is_Strict_Franchise'),
        ('Pure Fresh Call-Ups (No Prior-Yr LEC)', 'Is_Pure_Callup'),
    ]:
        y = erl_all[flag].astype(int).values
        s_full = erl_all['Holistic_Impact_Score'].values
        print(f"\n--- {cname} (n={int(y.sum())} / {len(erl_all):,}) ---")
        print(f"{'Model / Baseline':<34s} | {'ROC-AUC':>7s} | {'Top-15 Cap':>10s} | {'dAUC vs Full':>12s} | {'95% Boot CI':>16s} | {'p (2s)':>7s}")
        print("-" * 100)
        for lbl, col in models:
            s = erl_all[col].values
            auc = roc_auc_score(y, s)
            t15 = top15_capture(erl_all, col, flag)
            if col == 'Holistic_Impact_Score':
                d_str, ci_str, p_str, dv, pv = '    [REF]   ', '       --       ', '   --  ', 0.0, np.nan
            else:
                dv, lo, hi, pv = paired_bootstrap_auc_diff(y, s_full, s)
                d_str, ci_str, p_str = f"{dv:+12.3f}", f"[{lo:+.3f}, {hi:+.3f}]", f"{pv:7.4f}"
            print(f"{lbl:<34s} | {auc:7.3f} | {t15:9.1f}% | {d_str} | {ci_str:>16s} | {p_str}")
            sel_out.append({'Cohort': cname, 'Model': lbl, 'N_Prom': int(y.sum()), 'ROC_AUC': round(auc, 4),
                            'Top15_Cap_%': round(t15, 1), 'dAUC_vs_Full': round(dv, 4), 'Boot_p': pv})

    print("\n--- Year-by-Year & Per-Role Selection ROC-AUC (Strict LEC Franchise Call-Ups) ---")
    for y1, y2 in TRANSITIONS:
        sub = erl_all[erl_all['Year_ERL'] == y1]
        yy = sub['Is_Strict_Franchise'].astype(int)
        print(f"  {y1}->{y2} (n={yy.sum():>2d}/{len(sub):>3d}): "
              f"Full={roc_auc_score(yy, sub['Holistic_Impact_Score']):.3f} | "
              f"SkillOnly={roc_auc_score(yy, sub['Skill_Only_Z']):.3f} | "
              f"LgWtOnly={roc_auc_score(yy, sub['League_Wt_Only']):.3f} | "
              f"NaiveBox={roc_auc_score(yy, sub['Naive_Box_Comp_Z']):.3f}")
    print()
    for r in ROLES:
        sub = erl_all[erl_all['Role'] == r]
        yy = sub['Is_Strict_Franchise'].astype(int)
        print(f"  Role {r.upper():3s} (n={yy.sum():>2d}/{len(sub):>3d}): "
              f"Full={roc_auc_score(yy, sub['Holistic_Impact_Score']):.3f} | "
              f"SkillOnly={roc_auc_score(yy, sub['Skill_Only_Z']):.3f} | "
              f"Top-15 Cap={top15_capture(sub, 'Holistic_Impact_Score', 'Is_Strict_Franchise'):.1f}%")

    # =========================================================================
    # PART 2: POOLED 4-SEASON TRANSLATION VALIDITY (2022-25 ERL -> 2023-26 LEC)
    # =========================================================================
    print("\n============================================================================================")
    print("  PART 2: POOLED 4-SEASON TRANSLATION VALIDITY (ERL -> NEXT-YEAR LEC)")
    print("============================================================================================")
    tr_out = []
    for grp_lbl, sub in [
        ('Strict LEC Franchise Call-Ups', trans_all[trans_all['Is_Strict_Franchise']]),
        ('Pure Fresh Call-Ups (No Prior-Yr LEC)', trans_all[trans_all['Is_Pure_Callup']]),
    ]:
        print(f"\n--- {grp_lbl} (n={len(sub)}) — Pillar-by-Pillar Persistence ---")
        print(f"  {'Metric':<24s} | {'Pearson r':>9s} | {'p-val':>8s} | {'Spearman rho':>12s} | {'p-rho':>8s} | {'Mean ERL->LEC Delta':>19s}")
        print("  " + "-" * 92)
        for lbl, c1, c2 in [
            ('Composite (4P Holistic)', 'Holistic_Impact_Score_ERL', 'Holistic_Impact_Score_LEC'),
            ('Indiv 3-Pillar (P1+P2+P4)', 'Indiv_3P_Z_ERL', 'Indiv_3P_Z_LEC'),
            ('Indiv 3P -> Full LEC OVR', 'Indiv_3P_Z_ERL', 'Holistic_Impact_Score_LEC'),
            ('Context Skill Only -> OVR', 'Skill_Only_Z_ERL', 'Holistic_Impact_Score_LEC'),
            ('P1 (Early / RAPM)',       'Z_P1_ERL', 'Z_P1_LEC'),
            ('P2 (Combat / Vision)',    'Z_P2_ERL', 'Z_P2_LEC'),
            ('P3 (Macro / Obj / Ply)',  'Z_P3_ERL', 'Z_P3_LEC'),
            ('P4 (Survivability)',      'Z_P4_ERL', 'Z_P4_LEC'),
        ]:
            r, pr = pearsonr(sub[c1], sub[c2])
            rho, prho = spearmanr(sub[c1], sub[c2])
            delta = (sub[c2] - sub[c1]).mean()
            print(f"  {lbl:<24s} | {r:>+9.3f} | {pr:>8.4f} | {rho:>+12.3f} | {prho:>8.4f} | {delta:>+19.3f}")
            tr_out.append({'Cohort': grp_lbl, 'Metric': lbl, 'N': len(sub), 'r': round(r, 3), 'p_r': pr,
                           'rho': round(rho, 3), 'p_rho': prho, 'Mean_Delta': round(delta, 3)})

        print(f"\n--- {grp_lbl} (n={len(sub)}) — Model vs. Naive Baselines ---")
        print(f"  {'2022-25 ERL Predictor':<32s} | {'Self r (rho)':>16s} | {'-> LEC OVR r (p)':>18s} | {'-> LEC WR r':>11s} | {'-> LEC GD15 r':>13s}")
        print("  " + "-" * 100)
        for lbl, col in models:
            c1, c2 = f'{col}_ERL', f'{col}_LEC'
            if sub[c2].std() == 0:
                s_str = '      N/A       '
            else:
                rs, _ = pearsonr(sub[c1], sub[c2])
                rhos, _ = spearmanr(sub[c1], sub[c2])
                s_str = f"{rs:+.3f} ({rhos:+.3f})"
            ro, po = pearsonr(sub[c1], sub['Holistic_Impact_Score_LEC'])
            rw, _ = pearsonr(sub[c1], sub['raw_wr_LEC'])
            rg, _ = pearsonr(sub[c1], sub['Naive_GD15_Z_LEC'])
            print(f"  {lbl:<32s} | {s_str:>16s} | {ro:+.3f} (p={po:.4f}) | {rw:+11.3f} | {rg:+13.3f}")

    strict = trans_all[trans_all['Is_Strict_Franchise']]
    print(f"\n--- Per-Role Translation (Strict LEC Franchise Call-Ups, n={len(strict)}) ---")
    for r in ROLES:
        sub = strict[strict['Role'] == r]
        if len(sub) >= 5:
            rc, pc = pearsonr(sub['Holistic_Impact_Score_ERL'], sub['Holistic_Impact_Score_LEC'])
            r3, p3 = pearsonr(sub['Indiv_3P_Z_ERL'], sub['Holistic_Impact_Score_LEC'])
            r2, _ = pearsonr(sub['Z_P2_ERL'], sub['Z_P2_LEC'])
            print(f"  {r.upper():3s} (n={len(sub):>2d}): 4P->OVR r={rc:+.3f} (p={pc:.3f}) | 3P->OVR r={r3:+.3f} (p={p3:.3f}) | P2->P2 r={r2:+.3f}")

    pd.DataFrame(sel_out).to_csv(os.path.join(summary_dir, 'multiyear_selection.csv'), index=False)
    pd.DataFrame(tr_out).to_csv(os.path.join(summary_dir, 'multiyear_translation.csv'), index=False)
    trans_all.to_csv(os.path.join(summary_dir, 'multiyear_cohort_players.csv'), index=False)
    print(f"\n[SUCCESS] Pooled 2022-2026 multi-year backtest saved to ./{summary_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-existing', action='store_true', help='Skip seasons already built in outputs_multiyear/')
    args = parser.parse_args()
    main(args.skip_existing)