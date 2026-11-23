import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from role_config import ROLE_CONFIGS

FILE_2025 = '2025_LoL_esports_match_data_from_OraclesElixir.csv'
FILE_2026 = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
OUT_2025_ERL = 'outputs_2025_erl'
OUT_2026_LEC = 'outputs_2026_lec'
OUT_BACKTEST = 'outputs_backtest'

ROLES = ['top', 'jng', 'mid', 'bot', 'sup']
LEC_GUEST_TEAMS = {'Los Ratones', 'Karmine Corp Blue'}
OTHER_T1_LEAGUES = {'LCK', 'LCP', 'LCS', 'LPL'}
OTHER_T1_GUEST_TEAMS = {'Maryville University'}


def robust_scale(series: pd.Series) -> pd.Series:
    med = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)
    robust_std = iqr / 1.349
    if robust_std == 0 or pd.isna(robust_std):
        std = series.std()
        return (series - series.mean()) / (std if std > 0 else 1.0)
    return (series - med) / robust_std


def std_z(series: pd.Series) -> pd.Series:
    std = series.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def build_cohort_table(out_root: str, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Combines Full Pipeline, Unweighted Skill Ablation, League Weight Ablation, and Role-Standardized Naive Baselines."""
    frames = []
    for role in ROLES:
        role_dir = os.path.join(out_root, role)
        mst = pd.read_csv(os.path.join(role_dir, 'master_evaluation.csv'))
        cfg = ROLE_CONFIGS[role]
        C = cfg['shrinkage_c']

        # Unified per-game keys & unweighted raw pillar scores (for Context-Only ablation)
        lan = pd.read_csv(os.path.join(role_dir, 'early_laning_rapm.csv'))[['gameid', 'side', 'playername', 'raw_laning_adj']]
        eff = pd.read_csv(os.path.join(role_dir, 'efficiency_results.csv'))[['gameid', 'side', 'playername', 'raw_eff_score']]
        mac = pd.read_csv(os.path.join(role_dir, 'macro_results.csv'))[['gameid', 'side', 'playername', 'raw_macro_score']]
        sur = pd.read_csv(os.path.join(role_dir, 'survivability_results.csv'))[['gameid', 'side', 'playername', 'raw_surv_score']]

        for d in (lan, eff, mac, sur):
            d['side_norm'] = d['side'].str.lower()

        g_keys = (
            lan[['gameid', 'side_norm', 'playername', 'raw_laning_adj']]
            .merge(eff[['gameid', 'side_norm', 'playername', 'raw_eff_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
            .merge(mac[['gameid', 'side_norm', 'playername', 'raw_macro_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
            .merge(sur[['gameid', 'side_norm', 'playername', 'raw_surv_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
        )

        # Match exact unified games to raw Oracle's Elixir box-score columns
        r_role = raw_df[raw_df['position'] == role][
            ['gameid', 'side_norm', 'playername', 'result', 'kills', 'deaths', 'assists', 'golddiffat15', 'dpm', 'visionscore', 'gamelength']
        ].copy()
        r_role['vspm_calc'] = r_role['visionscore'] / (r_role['gamelength'] / 60.0)
        g_full = g_keys.merge(r_role, on=['gameid', 'side_norm', 'playername'], how='inner')

        agg = g_full.groupby('playername').agg(
            n_g=('gameid', 'count'),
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

        df = mst[['Rank', 'playername', 'Team', 'League', 'games', 'avg_weight', 'Holistic_Impact_Score']].merge(
            agg, on='playername', how='inner'
        )
        df['Role'] = role
        df['Role_Pct'] = (1.0 - (df['Rank'] - 1) / max(len(df) - 1, 1)) * 100.0

        # Ablation 1: Context Skill Only (identical robust scaling + C=18 shrinkage, ZERO league weights)
        shrink = df['games'] / (df['games'] + C)
        df['Skill_Only_Z'] = 0.25 * (
            robust_scale(df['raw_p1']) * shrink
            + robust_scale(df['raw_p2']) * shrink
            + robust_scale(df['raw_p3']) * shrink
            + robust_scale(df['raw_p4']) * shrink
        )

        # Ablation 2: League Strength Only (pure EM strength multiplier, zero player stats)
        df['League_Wt_Only'] = df['avg_weight']

        # Role-standardized Naive Box-Score Baselines (fairest possible cross-role framing)
        df['Naive_WR_Z'] = std_z(df['raw_wr'])
        df['Naive_KDA_Z'] = std_z(df['raw_kda'])
        df['Naive_GD15_Z'] = std_z(df['raw_gd15'])
        df['Naive_Output_Z'] = std_z(df['raw_output'])
        df['Naive_Box_Comp_Z'] = 0.25 * (
            df['Naive_WR_Z'] + df['Naive_KDA_Z'] + df['Naive_GD15_Z'] + df['Naive_Output_Z']
        )

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def paired_bootstrap_auc_diff(y_true, s_model, s_base, n_boot=5000, seed=42):
    """Two-sided paired bootstrap test for AUC(model) - AUC(baseline)."""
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
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_two = 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))
    return obs, ci_lo, ci_hi, min(p_two, 1.0)


def top15_capture(df: pd.DataFrame, score_col: str, flag_col: str) -> float:
    """Share of promoted players ranked inside their own role's Top 15 under score_col."""
    ranks = df.groupby('Role')[score_col].rank(ascending=False, method='min')
    return (ranks[df[flag_col]] <= 15).mean() * 100.0


def run_benchmark():
    os.makedirs(OUT_BACKTEST, exist_ok=True)
    use_cols = [
        'gameid', 'side', 'position', 'playername', 'league', 'teamname',
        'result', 'kills', 'deaths', 'assists', 'golddiffat15', 'dpm', 'visionscore', 'gamelength'
    ]
    raw25 = pd.read_csv(FILE_2025, usecols=use_cols, low_memory=False)
    raw26 = pd.read_csv(FILE_2026, usecols=use_cols, low_memory=False)
    raw25['side_norm'] = raw25['side'].str.lower()
    raw26['side_norm'] = raw26['side'].str.lower()

    erl25 = build_cohort_table(OUT_2025_ERL, raw25)
    lec26 = build_cohort_table(OUT_2026_LEC, raw26)

    # Identical 2026 promotion classification as run_promotion_backtest.py
    other_t1 = (
        raw26[raw26['position'].isin(ROLES) & raw26['league'].isin(OTHER_T1_LEAGUES)]
        .dropna(subset=['playername'])
        .groupby(['position', 'playername'])
        .agg(t1_league=('league', 'last'), t1_team=('teamname', 'last'))
        .reset_index()
        .rename(columns={'position': 'Role'})
    )
    other_t1_franch = other_t1[~other_t1['t1_team'].isin(OTHER_T1_GUEST_TEAMS)]
    lec_map = lec26.set_index(['Role', 'playername'])['Team'].to_dict()
    ot1_map = other_t1_franch.set_index(['Role', 'playername'])[['t1_league', 't1_team']].to_dict('index')

    def classify(row):
        key = (row['Role'], row['playername'])
        if key in lec_map:
            return 'LEC Versus Guest' if lec_map[key] in LEC_GUEST_TEAMS else 'LEC Franchise'
        if key in ot1_map:
            return f"Global T1 ({ot1_map[key]['t1_league']})"
        return 'Not Promoted'

    erl25['Status_2026'] = erl25.apply(classify, axis=1)
    erl25['Is_LEC_Franchise'] = erl25['Status_2026'] == 'LEC Franchise'
    erl25['Is_Any_T1_Franchise'] = erl25['Status_2026'].str.contains('Franchise|Global T1')
    erl25['Is_All_LEC'] = erl25['Status_2026'].isin(['LEC Franchise', 'LEC Versus Guest'])

    models = [
        ('Full Pipeline (Holistic Z)',       'Holistic_Impact_Score'),
        ('Ablation: Context Skill Only',     'Skill_Only_Z'),
        ('Ablation: League Strength Only',   'League_Wt_Only'),
        ('Naive 4-Stat Box Composite',       'Naive_Box_Comp_Z'),
        ('Naive Raw Win Rate',               'Naive_WR_Z'),
        ('Naive Raw KDA',                    'Naive_KDA_Z'),
        ('Naive Raw GD@15',                  'Naive_GD15_Z'),
        ('Naive Raw DPM / VSPM (Sup)',       'Naive_Output_Z'),
    ]

    # =========================================================================
    # PART 1: SELECTION VALIDITY BENCHMARK (ROC-AUC + TOP-15 CAPTURE + BOOTSTRAP)
    # =========================================================================
    print("============================================================================================")
    print("  PART 1: SELECTION VALIDITY BENCHMARK — OUR MODEL vs. ABLATIONS & NAIVE BASELINES (N=800)")
    print("============================================================================================")

    sel_records = []
    for cohort_name, flag in [
        ('Strict LEC Franchise Call-Ups (n=16)', 'Is_LEC_Franchise'),
        ('All Global T1 Franchise Call-Ups (n=19)', 'Is_Any_T1_Franchise'),
        ('All LEC incl. Versus Guests (n=23)', 'Is_All_LEC'),
    ]:
        y = erl25[flag].astype(int).values
        s_full = erl25['Holistic_Impact_Score'].values
        print(f"\n--- {cohort_name} ---")
        print(f"{'Model / Baseline':<34s} | {'ROC-AUC':>7s} | {'Top-15 Cap':>10s} | {'dAUC vs Full':>12s} | {'95% Boot CI':>16s} | {'p (2s)':>7s}")
        print("-" * 100)
        for label, col in models:
            s = erl25[col].values
            auc = roc_auc_score(y, s)
            t15 = top15_capture(erl25, col, flag)
            if col == 'Holistic_Impact_Score':
                d_str, ci_str, p_str = '    [REF]   ', '       --       ', '   --  '
                d_val, p_val = 0.0, np.nan
            else:
                d_val, lo, hi, p_val = paired_bootstrap_auc_diff(y, s_full, s)
                d_str = f"{d_val:+12.3f}"
                ci_str = f"[{lo:+.3f}, {hi:+.3f}]"
                p_str = f"{p_val:7.4f}"
            print(f"{label:<34s} | {auc:7.3f} | {t15:9.1f}% | {d_str} | {ci_str:>16s} | {p_str}")
            sel_records.append({
                'Cohort': cohort_name, 'Model': label, 'ROC_AUC': round(auc, 4),
                'Top15_Capture_%': round(t15, 1), 'Delta_AUC_Full_minus_Base': round(d_val, 4),
                'Bootstrap_p_2sided': round(p_val, 4) if pd.notna(p_val) else np.nan,
            })

    pd.DataFrame(sel_records).to_csv(os.path.join(OUT_BACKTEST, 'baseline_selection_comparison.csv'), index=False)

    # =========================================================================
    # PART 2: TRANSLATION VALIDITY BENCHMARK (2025 ERL -> 2026 LEC)
    # =========================================================================
    trans = erl25.merge(lec26, on=['Role', 'playername'], how='inner', suffixes=('_25', '_26'))

    print("\n============================================================================================")
    print("  PART 2: TRANSLATION BENCHMARK — SAME-METRIC PERSISTENCE & EXTERNAL 2026 LEC OUTCOMES")
    print("============================================================================================")

    trans_records = []
    for grp_label, sub in [
        ('Strict LEC Franchise Call-Ups (n=16)', trans[trans['Status_2026'] == 'LEC Franchise']),
        ('All LEC Appearances incl. Guests (n=23)', trans),
    ]:
        print(f"\n--- {grp_label} ---")
        print(
            f"{'2025 ERL Predictor':<32s} | {'Self 25->26 r (rho)':>20s} | "
            f"{'-> 26 LEC OVR r':>15s} | {'-> 26 LEC WR r':>14s} | {'-> 26 LEC GD15 r':>16s}"
        )
        print("-" * 108)
        for label, col in models:
            c25, c26 = f'{col}_25', f'{col}_26'
            # League_Wt_Only is constant (=1.0) inside single-league 2026 LEC
            if sub[c26].std() == 0:
                self_str = '       N/A          '
                r_self, rho_self = np.nan, np.nan
            else:
                r_self, _ = pearsonr(sub[c25], sub[c26])
                rho_self, _ = spearmanr(sub[c25], sub[c26])
                self_str = f"{r_self:+.3f} ({rho_self:+.3f})   "

            r_ovr, _ = pearsonr(sub[c25], sub['Holistic_Impact_Score_26'])
            r_wr, _ = pearsonr(sub[c25], sub['raw_wr_26'])
            r_gd, _ = pearsonr(sub[c25], sub['Naive_GD15_Z_26'])

            print(
                f"{label:<32s} | {self_str:>20s} | "
                f"{r_ovr:+15.3f} | {r_wr:+14.3f} | {r_gd:+16.3f}"
            )
            trans_records.append({
                'Cohort': grp_label, 'Predictor_2025': label,
                'Self_r': round(r_self, 3) if pd.notna(r_self) else np.nan,
                'Self_rho': round(rho_self, 3) if pd.notna(rho_self) else np.nan,
                'Pred_26LEC_OVR_r': round(r_ovr, 3),
                'Pred_26LEC_WR_r': round(r_wr, 3),
                'Pred_26LEC_GD15_r': round(r_gd, 3),
            })

    pd.DataFrame(trans_records).to_csv(os.path.join(OUT_BACKTEST, 'baseline_translation_comparison.csv'), index=False)
    print(f"\n[SUCCESS] Saved comparison tables to ./{OUT_BACKTEST}/")


if __name__ == '__main__':
    run_benchmark()