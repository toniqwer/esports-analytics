import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as student_t
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from role_config import DATA_FILE, ROLE_CONFIGS
from run_multiyear_backtest import (
    LEC_2026_GUEST_TEAMS,
    OUT_ROOT,
    ROLES,
    TRANSITIONS,
    build_season_table,
)

ASSETS_DIR = 'thesis_assets'
FIG_DIR = os.path.join(ASSETS_DIR, 'figures')
TAB_DIR = os.path.join(ASSETS_DIR, 'tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# Clean academic publication styling (white background, crisp typography)
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10.5,
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.9,
    'axes.grid': True,
    'grid.color': '#e2e8f0',
    'grid.linestyle': '--',
    'grid.linewidth': 0.7,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'legend.frameon': True,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#cbd5e1',
})


def compute_2026_validation_table() -> pd.DataFrame:
    """Recomputes exact 2026 5-role validation metrics directly from outputs/."""
    dates = pd.read_csv(DATA_FILE, usecols=['gameid', 'date'], low_memory=False).drop_duplicates('gameid')
    rows = []

    for role in ROLES:
        cfg = ROLE_CONFIGS[role]
        out_dir = os.path.join('outputs', role)
        mst = pd.read_csv(os.path.join(out_dir, 'master_evaluation.csv'))
        fifa = pd.read_csv(os.path.join(out_dir, 'Scouting_Ratings_FIFA.csv'))
        codes = list(cfg['pillars'].keys())
        z_cols = [f'Z_{c}_Smoothed' for c in codes]

        # Max off-diagonal pillar correlation
        cmat = mst[z_cols].corr().values
        max_off = float(np.max(np.abs(cmat - np.eye(len(z_cols)))))

        # Exact chronological odd/even split-half reliability
        p_files = {
            'weighted_laning_score': os.path.join(out_dir, 'early_laning_rapm.csv'),
            'weighted_eff_score':    os.path.join(out_dir, 'efficiency_results.csv'),
            'weighted_macro_score':  os.path.join(out_dir, 'macro_results.csv'),
            'weighted_surv_score':   os.path.join(out_dir, 'survivability_results.csv'),
        }
        merged = None
        for code in codes:
            col = cfg['pillars'][code]['col']
            d = pd.read_csv(p_files[col])[['gameid', 'side', 'playername', col]].copy()
            d['side_norm'] = d['side'].str.lower()
            d = d[['gameid', 'side_norm', 'playername', col]]
            merged = d if merged is None else merged.merge(d, on=['gameid', 'side_norm', 'playername'], how='inner')

        merged = merged.merge(dates, on='gameid', how='left').sort_values(['playername', 'date', 'gameid'])
        merged['game_num'] = merged.groupby('playername').cumcount() + 1
        merged['game_composite'] = 0.0
        for code in codes:
            col = cfg['pillars'][code]['col']
            merged['game_composite'] += cfg['pillars'][code]['weight'] * (
                (merged[col] - merged[col].mean()) / merged[col].std()
            )

        m_cols = [cfg['pillars'][c]['col'] for c in codes] + ['game_composite']
        ha = merged[merged['game_num'] % 2 != 0].groupby('playername').agg(
            ga=('gameid', 'count'), **{c: (c, 'mean') for c in m_cols}
        ).reset_index()
        hb = merged[merged['game_num'] % 2 == 0].groupby('playername').agg(
            gb=('gameid', 'count'), **{c: (c, 'mean') for c in m_cols}
        ).reset_index()
        sp = ha.merge(hb, on='playername', suffixes=('_A', '_B'))
        sp = sp[(sp['ga'] >= 5) & (sp['gb'] >= 5)]

        rsb = {}
        for col in m_cols:
            r = sp[f'{col}_A'].corr(sp[f'{col}_B'])
            rsb[col] = (2.0 * r) / (1.0 + r)

        r_draft = float(mst['Holistic_Impact_Score'].corr(mst['Z_Setup_Difficulty']))
        top1 = fifa.iloc[0]

        rows.append({
            'Role': cfg['display_name'],
            'Role_Code': role.upper(),
            'N_Players': len(mst),
            'P1_rsb': rsb[cfg['pillars'][codes[0]]['col']],
            'P2_rsb': rsb[cfg['pillars'][codes[1]]['col']],
            'P3_rsb': rsb[cfg['pillars'][codes[2]]['col']],
            'P4_rsb': rsb[cfg['pillars'][codes[3]]['col']],
            'Comp_rsb': rsb['game_composite'],
            'Max_OffDiag_r': max_off,
            'Draft_Bias_r': r_draft,
            'Comp_Skew': float(mst['Holistic_Impact_Score'].skew()),
            'Top1_Player': f"{top1['playername']} ({int(top1['OVR'])})",
        })
    return pd.DataFrame(rows)


def load_pooled_multiyear_erl() -> pd.DataFrame:
    """Rebuilds exact 4-season pooled ERL table (N=3,185) for ROC curve plotting."""
    use_cols = [
        'gameid', 'side', 'position', 'playername', 'league', 'teamname',
        'result', 'kills', 'deaths', 'assists', 'golddiffat15', 'dpm', 'visionscore', 'gamelength'
    ]
    raw_cache = {}
    for y in [2022, 2023, 2024, 2025, 2026]:
        df = pd.read_csv(f'{y}_LoL_esports_match_data_from_OraclesElixir.csv', usecols=use_cols, low_memory=False)
        df['side_norm'] = df['side'].str.lower()
        raw_cache[y] = df

    pooled = []
    for y1, y2 in TRANSITIONS:
        e_df = build_season_table(os.path.join(OUT_ROOT, f'erl_{y1}'), raw_cache[y1])
        l_df = build_season_table(os.path.join(OUT_ROOT, f'lec_{y2}'), raw_cache[y2])
        e_df['Year_ERL'] = y1
        l_map = l_df.set_index(['Role', 'playername'])['Team'].to_dict()
        e_df['Is_Strict_Franchise'] = [
            ((r, p) in l_map) and not (y2 == 2026 and l_map[(r, p)] in LEC_2026_GUEST_TEAMS)
            for r, p in zip(e_df['Role'], e_df['playername'])
        ]
        pooled.append(e_df)
    return pd.concat(pooled, ignore_index=True)


def plot_fig1_validation_dashboard(val_df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={'width_ratios': [1.45, 1.0]})

    # Left: Split-Half Reliability across all 5 roles
    x = np.arange(len(val_df))
    w = 0.155
    series = [
        ('P1 (Early / RAPM)', 'P1_rsb', '#2563eb'),
        ('P2 (Combat / Vision)', 'P2_rsb', '#0d9488'),
        ('P3 (Macro / Obj / Ply)', 'P3_rsb', '#d97706'),
        ('P4 (Survivability)', 'P4_rsb', '#7c3aed'),
        ('Composite (Holistic)', 'Comp_rsb', '#0f172a'),
    ]
    for i, (lbl, col, clr) in enumerate(series):
        offset = (i - 2) * w
        bars = ax1.bar(x + offset, val_df[col], width=w, label=lbl, color=clr, edgecolor='white', linewidth=0.5, zorder=3)
        if col == 'Comp_rsb':
            for b in bars:
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}",
                         ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#0f172a')

    ax1.axhline(0.70, color='#dc2626', linestyle='--', linewidth=1.1, zorder=2, label='0.70 Reliability Floor')
    ax1.set_xticks(x)
    ax1.set_xticklabels(val_df['Role'], fontweight='bold')
    ax1.set_ylim(0.45, 1.05)
    ax1.set_ylabel('Spearman-Brown Split-Half Reliability ($r_{sb}$)')
    ax1.set_title('A. Intra-Split Reliability by Role (2026 ERLs)')
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), fontsize=8.2, ncol=3)

    # Right: Draft Context Neutrality & Composite Skew
    y = np.arange(len(val_df))
    h = 0.34
    ax2.barh(y - h / 2, val_df['Draft_Bias_r'], height=h, color='#2563eb', alpha=0.85, label='Draft Bias $r$(Comp, DRF)', zorder=3)
    ax2.barh(y + h / 2, val_df['Comp_Skew'], height=h, color='#f59e0b', alpha=0.85, label='Composite Skewness', zorder=3)
    ax2.axvline(0.0, color='#334155', linewidth=1.0, zorder=2)
    ax2.axvspan(-0.25, 0.25, color='#22c55e', alpha=0.08, zorder=1, label='Ideal Draft-Neutral Band (±0.25)')

    for idx, row in val_df.iterrows():
        ax2.text(row['Draft_Bias_r'] - 0.03, idx - h / 2, f"{row['Draft_Bias_r']:+.2f}",
                 va='center', ha='right', fontsize=8.5, color='#1e3a8a', fontweight='bold')
        ax2.text(row['Comp_Skew'] + 0.03, idx + h / 2, f"{row['Comp_Skew']:+.2f}",
                 va='center', ha='left', fontsize=8.5, color='#92400e', fontweight='bold')

    ax2.set_yticks(y)
    ax2.set_yticklabels(val_df['Role'], fontweight='bold')
    ax2.invert_yaxis()
    ax2.set_xlim(-0.48, 1.15)
    ax2.set_xlabel('Correlation / Skewness Value')
    ax2.set_title('B. Draft Neutrality & Distribution Shape')
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), fontsize=8.2, ncol=2)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig1_5role_validation_dashboard.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_fig2_selection_roc(erl_all: pd.DataFrame, sel_df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={'width_ratios': [1.15, 1.0]})

    y_true = erl_all['Is_Strict_Franchise'].astype(int).values
    curves = [
        ('Full Pipeline (LOTO + Tanh)',    'Holistic_Impact_Score', '#0f172a', '-',  2.5),
        ('Ablation: League Strength Only', 'League_Wt_Only',        '#64748b', '--', 1.8),
        ('Naive Raw Win Rate',             'Naive_WR_Z',            '#d97706', '-.', 1.6),
        ('Ablation: Context Skill Only',   'Skill_Only_Z',          '#2563eb', '-',  1.8),
        ('Naive 4-Stat Box Composite',     'Naive_Box_Comp_Z',      '#0d9488', ':',  1.7),
        ('Naive Raw KDA',                  'Naive_KDA_Z',           '#dc2626', ':',  1.5),
    ]
    for lbl, col, clr, ls, lw in curves:
        scores = erl_all[col].values
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        ax1.plot(fpr, tpr, color=clr, linestyle=ls, linewidth=lw, label=f"{lbl} (AUC={auc:.3f})", zorder=3)

    ax1.plot([0, 1], [0, 1], color='#cbd5e1', linestyle='--', linewidth=1.0, zorder=1)
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.02)
    ax1.set_xlabel('False Positive Rate (Non-Promoted ERL Players)')
    ax1.set_ylabel('True Positive Rate (Strict LEC Franchise Call-Ups)')
    ax1.set_title(f'A. Multi-Year Selection ROC (2022–2026, N={len(erl_all):,}, n={y_true.sum()})')
    ax1.legend(loc='lower right', fontsize=8.3)

    # Right: Top-15 Role Capture Rate (%)
    sub_sel = sel_df[sel_df['Cohort'] == 'Strict LEC Franchise Call-Ups'].sort_values('Top15_Cap_%', ascending=True)
    bar_colors = ['#0f172a' if 'Full Pipeline' in m else ('#2563eb' if 'Context Skill' in m else ('#64748b' if 'League Strength' in m else '#cbd5e1'))
                  for m in sub_sel['Model']]
    edge_colors = ['#0f172a' if 'Full Pipeline' in m else '#475569' for m in sub_sel['Model']]
    bars = ax2.barh(sub_sel['Model'], sub_sel['Top15_Cap_%'], color=bar_colors, edgecolor=edge_colors, linewidth=0.7, zorder=3)

    for b in bars:
        ax2.text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%",
                 va='center', ha='left', fontsize=9, fontweight='bold', color='#1e293b')

    ax2.set_xlim(0, 82)
    ax2.set_xlabel('Share of Promoted Call-Ups Ranked Inside Role Top 15 (%)')
    ax2.set_title('B. Practical Scouting Capture Rate (Role Top-15)')

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig2_multiyear_selection_roc.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_fig3_translation_persistence(tr_df: pd.DataFrame, cohort_df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={'width_ratios': [1.35, 1.0]})

    pure = cohort_df[cohort_df['Is_Pure_Callup']].copy()
    items = [
        ('P4: Survivability (Self)',    'Z_P4_ERL',                  'Z_P4_LEC'),
        ('P1: Early / RAPM (Self)',     'Z_P1_ERL',                  'Z_P1_LEC'),
        ('P2: Combat / Vision (Self)',  'Z_P2_ERL',                  'Z_P2_LEC'),
        ('P3: Macro / Obj/Ply (Self)',  'Z_P3_ERL',                  'Z_P3_LEC'),
        ('Context Skill Only -> OVR',   'Skill_Only_Z_ERL',          'Holistic_Impact_Score_LEC'),
        ('Full Pipeline -> OVR',        'Holistic_Impact_Score_ERL', 'Holistic_Impact_Score_LEC'),
        ('Naive Raw Win Rate -> OVR',   'Naive_WR_Z_ERL',            'Holistic_Impact_Score_LEC'),
        ('League Strength Only -> OVR', 'League_Wt_Only_ERL',        'Holistic_Impact_Score_LEC'),
    ]

    labels, r_vals, rho_vals, p_vals = [], [], [], []
    for lbl, c1, c2 in items:
        r, pr = pearsonr(pure[c1], pure[c2])
        rho, _ = spearmanr(pure[c1], pure[c2])
        labels.append(lbl); r_vals.append(r); rho_vals.append(rho); p_vals.append(pr)

    y = np.arange(len(labels))
    h = 0.35
    ax1.barh(y - h / 2, r_vals, height=h, color='#2563eb', label='Pearson $r$', zorder=3)
    ax1.barh(y + h / 2, rho_vals, height=h, color='#0d9488', alpha=0.82, label='Spearman $\\rho$', zorder=3)
    ax1.axvline(0.0, color='#334155', linewidth=1.0, zorder=2)

    for i, (rv, pv) in enumerate(zip(r_vals, p_vals)):
        stars = '***' if pv < 0.001 else ('**' if pv < 0.01 else ('*' if pv < 0.05 else ''))
        xpos = rv + 0.015 if rv >= 0 else rv - 0.015
        ha = 'left' if rv >= 0 else 'right'
        ax1.text(xpos, i - h / 2, f"{rv:+.2f}{stars}", va='center', ha=ha, fontsize=8.5, fontweight='bold', color='#1e3a8a')

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.18, 0.72)
    ax1.set_xlabel('Cross-Tier Correlation (ERL Year $t$ $\\rightarrow$ LEC Year $t+1$)')
    ax1.set_title(f'A. Cross-Tier Translation Validity (Pure Fresh Call-Ups, n={len(pure)})')
    ax1.legend(loc='lower right', fontsize=8.5)
    ax1.text(0.01, -0.14, '* p < 0.05   ** p < 0.01   *** p < 0.001', transform=ax1.transAxes, fontsize=8.5, color='#475569')

    # Right: Mean ERL -> LEC "Tier-1 Tax" Delta per Pillar
    sub_tax = tr_df[
        (tr_df['Cohort'] == 'Pure Fresh Call-Ups (No Prior-Yr LEC)') &
        (tr_df['Metric'].isin([
            'P1 (Early / RAPM)', 'P2 (Combat / Vision)', 'P3 (Macro / Obj / Ply)',
            'P4 (Survivability)', 'Composite (4P Holistic)', 'Context Skill Only -> OVR'
        ]))
    ].copy()
    order_map = {
        'P1 (Early / RAPM)': 0, 'P3 (Macro / Obj / Ply)': 1, 'P2 (Combat / Vision)': 2,
        'Composite (4P Holistic)': 3, 'Context Skill Only -> OVR': 4, 'P4 (Survivability)': 5,
    }
    sub_tax['ord'] = sub_tax['Metric'].map(order_map)
    sub_tax = sub_tax.sort_values('ord')

    clrs = ['#dc2626' if d <= -1.0 else ('#d97706' if d <= -0.7 else '#0d9488') for d in sub_tax['Mean_Delta']]
    bars = ax2.barh(sub_tax['Metric'], sub_tax['Mean_Delta'], color=clrs, alpha=0.85, edgecolor='#334155', linewidth=0.6, zorder=3)
    ax2.axvline(0.0, color='#334155', linewidth=1.0)
    for b in bars:
        ax2.text(b.get_width() - 0.025, b.get_y() + b.get_height() / 2, f"{b.get_width():+.2f} Z",
                 va='center', ha='right', fontsize=8.8, fontweight='bold', color='#1e293b')

    ax2.set_xlim(-1.46, 0.08)
    ax2.invert_yaxis()
    ax2.set_xlabel('Mean Z-Score Shift (LEC Year $t+1$ minus ERL Year $t$)')
    ax2.set_title('B. Quantifying the "Tier-1 Tax" by Pillar')

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig3_pillar_translation_persistence.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_fig4_translation_scatter(cohort_df: pd.DataFrame):
    strict = cohort_df[cohort_df['Is_Strict_Franchise']].copy()
    x = strict['Skill_Only_Z_ERL'].values
    y = strict['Holistic_Impact_Score_LEC'].values
    r, pr = pearsonr(x, y)
    rho, _ = spearmanr(x, y)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    role_colors = {'top': '#2563eb', 'jng': '#0d9488', 'mid': '#d97706', 'bot': '#dc2626', 'sup': '#7c3aed'}
    role_names = {'top': 'Top', 'jng': 'Jungle', 'mid': 'Mid', 'bot': 'Bot', 'sup': 'Support'}

    for role in ROLES:
        sub = strict[strict['Role'] == role]
        ax.scatter(
            sub['Skill_Only_Z_ERL'], sub['Holistic_Impact_Score_LEC'],
            c=role_colors[role], label=f"{role_names[role]} (n={len(sub)})",
            s=65, alpha=0.88, edgecolors='#0f172a', linewidths=0.7, zorder=4
        )

    # OLS line + 95% confidence band
    slope, intercept = np.polyfit(x, y, 1)
    x_grid = np.linspace(x.min() - 0.1, x.max() + 0.1, 100)
    y_hat = intercept + slope * x_grid
    resid = y - (intercept + slope * x)
    s_err = np.sqrt(np.sum(resid ** 2) / (len(x) - 2))
    t_crit = student_t.ppf(0.975, df=len(x) - 2)
    ci = t_crit * s_err * np.sqrt(1.0 / len(x) + (x_grid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))

    ax.plot(x_grid, y_hat, color='#0f172a', linewidth=2.0, linestyle='-', zorder=3,
            label=f"OLS Fit ($r = {r:+.3f},\\ p = {pr:.4f},\\ \\rho = {rho:+.3f}$)")
    ax.fill_between(x_grid, y_hat - ci, y_hat + ci, color='#94a3b8', alpha=0.22, zorder=2)

    ax.axhline(0.0, color='#64748b', linestyle='--', linewidth=1.0, zorder=1)
    ax.axvline(0.0, color='#64748b', linestyle='--', linewidth=1.0, zorder=1)

    # Label top/bottom notable call-ups cleanly
    to_label = pd.concat([
        strict.nlargest(6, 'Holistic_Impact_Score_LEC'),
        strict.nsmallest(4, 'Holistic_Impact_Score_LEC'),
        strict.nlargest(3, 'Skill_Only_Z_ERL'),
    ]).drop_duplicates(subset=['Year_ERL', 'Role', 'playername'])

    texts = []
    for _, row in to_label.iterrows():
        lbl = f"{row['playername']} ('{str(int(row['Year_LEC']))[-2:]})"
        texts.append(ax.text(row['Skill_Only_Z_ERL'], row['Holistic_Impact_Score_LEC'], lbl,
                             fontsize=8.3, fontweight='semibold', color='#1e293b', zorder=5))
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle='-', color='#94a3b8', lw=0.6))
    except ImportError:
        for t_obj in texts:
            px, py = t_obj.get_position()
            t_obj.set_position((px + 0.025, py + 0.025))

    ax.set_xlim(x.min() - 0.10, x.max() + 0.18)
    ax.set_ylim(y.min() - 0.10, y.max() + 0.12)
    ax.set_xlabel('ERL Context Skill Z-Score (Year $t$, Unweighted LOPO/RAPM Residuals)')
    ax.set_ylabel('Next-Year LEC Holistic Impact Z-Score (Year $t+1$)')
    ax.set_title(f'2022–2026 Cross-Tier Translation: ERL Context Skill vs. LEC Performance (n={len(strict)} Strict Call-Ups)')
    ax.legend(loc='upper left', fontsize=8.6, ncol=2)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig4_erl_to_lec_translation_scatter.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Saved {out}")


def latex_escape(val: str) -> str:
    return str(val).replace('\\', '\\textbackslash{}').replace('&', '\\&').replace('%', '\\%').replace('_', '\\_')


def df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = df.columns.tolist()
    align = 'l' + 'c' * (len(cols) - 1)
    lines = [
        '\\begin{table}[htbp]',
        '\\centering',
        f'\\caption{{{latex_escape(caption)}}}',
        f'\\label{{{label}}}',
        f'\\begin{{tabular}}{{{align}}}',
        '\\hline',
        ' & '.join(f'\\textbf{{{latex_escape(c)}}}' for c in cols) + ' \\\\',
        '\\hline',
    ]
    for _, r in df.iterrows():
        lines.append(' & '.join(latex_escape(r[c]) for c in cols) + ' \\\\')
    lines += ['\\hline', '\\end{tabular}', '\\end{table}', '']
    return '\n'.join(lines)


def export_tables(val_df: pd.DataFrame, sel_df: pd.DataFrame, tr_df: pd.DataFrame):
    # Table 1: 2026 5-Role Validation
    t1 = val_df[['Role', 'N_Players', 'Comp_rsb', 'P1_rsb', 'P2_rsb', 'P3_rsb', 'P4_rsb', 'Max_OffDiag_r', 'Draft_Bias_r', 'Comp_Skew']].copy()
    t1.columns = ['Role', 'n', 'Comp r_sb', 'P1 r_sb', 'P2 r_sb', 'P3 r_sb', 'P4 r_sb', 'Max Pillar r', 'Draft Bias r', 'Skew']
    for c in t1.columns[2:]:
        t1[c] = t1[c].map(lambda v: f"{v:+.3f}" if 'Bias' in c else f"{v:.3f}")

    # Table 2: Multi-Year Selection (Strict LEC Franchise Call-Ups)
    t2 = sel_df[sel_df['Cohort'] == 'Strict LEC Franchise Call-Ups'][
        ['Model', 'ROC_AUC', 'Top15_Cap_%', 'dAUC_vs_Full', 'Boot_p']
    ].copy()
    t2.columns = ['Model / Baseline', 'ROC-AUC', 'Top-15 Capture (%)', 'Delta AUC vs Full', 'Bootstrap p']
    t2['ROC-AUC'] = t2['ROC-AUC'].map(lambda v: f"{v:.3f}")
    t2['Top-15 Capture (%)'] = t2['Top-15 Capture (%)'].map(lambda v: f"{v:.1f}%")
    t2['Delta AUC vs Full'] = t2['Delta AUC vs Full'].map(lambda v: '--' if v == 0 else f"{v:+.3f}")
    t2['Bootstrap p'] = t2['Bootstrap p'].map(lambda v: '--' if pd.isna(v) else (f"<0.001" if v < 0.001 else f"{v:.4f}"))

    # Table 3: Multi-Year Translation (Pure Fresh Call-Ups, n=56)
    t3 = tr_df[tr_df['Cohort'] == 'Pure Fresh Call-Ups (No Prior-Yr LEC)'][
        ['Metric', 'r', 'p_r', 'rho', 'p_rho', 'Mean_Delta']
    ].copy()
    t3.columns = ['2022-25 ERL Metric', 'Pearson r', 'p (r)', 'Spearman rho', 'p (rho)', 'Mean Delta Z']
    t3['Pearson r'] = t3['Pearson r'].map(lambda v: f"{v:+.3f}")
    t3['p (r)'] = t3['p (r)'].map(lambda v: '<0.001' if v < 0.001 else f"{v:.4f}")
    t3['Spearman rho'] = t3['Spearman rho'].map(lambda v: f"{v:+.3f}")
    t3['p (rho)'] = t3['p (rho)'].map(lambda v: '<0.001' if v < 0.001 else f"{v:.4f}")
    t3['Mean Delta Z'] = t3['Mean Delta Z'].map(lambda v: f"{v:+.3f}")

    # Table 4: 2026 ERL Top-5 Prospects per Role (FIFA Scale)
    t4_rows = []
    for role in ROLES:
        f_df = pd.read_csv(os.path.join('outputs', role, 'Scouting_Ratings_FIFA.csv')).head(5)
        codes = list(ROLE_CONFIGS[role]['pillars'].keys())
        for _, r in f_df.iterrows():
            t4_rows.append({
                'Role': role.upper(), 'Rank': int(r['Rank']), 'Player': r['playername'],
                'Team': r['Team'], 'League': r['League'], 'G': int(r['games']),
                'OVR': int(r['OVR']),
                'P1': int(r[codes[0]]), 'P2': int(r[codes[1]]), 'P3': int(r[codes[2]]), 'P4': int(r[codes[3]]),
                'DPT': int(r['DPT']), 'DRF': int(r['DRF']), 'Draft Context': r['Draft_Context'],
            })
    t4 = pd.DataFrame(t4_rows)

    md_path = os.path.join(TAB_DIR, 'thesis_tables.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('# Thesis Empirical Validation & Scouting Tables\n\n')
        f.write('## Table 1: 2026 ERL 5-Role Psychometric Validation Summary\n\n')
        f.write(t1.to_markdown(index=False) + '\n\n')
        f.write('## Table 2: Pooled 2022-2026 Selection Validity (Strict LEC Call-Ups, n=67 / N=3,185)\n\n')
        f.write(t2.to_markdown(index=False) + '\n\n')
        f.write('## Table 3: Pooled 2022-2026 Cross-Tier Translation Validity (Pure Fresh Call-Ups, n=56)\n\n')
        f.write(t3.to_markdown(index=False) + '\n\n')
        f.write('## Table 4: 2026 ERL Top-5 Prospects per Role (Prospect-Calibrated FIFA Scale)\n\n')
        f.write(t4.to_markdown(index=False) + '\n')

    tex_path = os.path.join(TAB_DIR, 'thesis_tables.tex')
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(df_to_latex(t1, '2026 ERL Five-Role Psychometric Validation and Reliability Summary', 'tab:validation_5role'))
        f.write(df_to_latex(t2, 'Pooled 2022--2026 Selection Validity Benchmark (Strict LEC Franchise Call-Ups, n=67 / N=3,185)', 'tab:selection_multiyear'))
        f.write(df_to_latex(t3, 'Pooled 2022--2026 Cross-Tier Translation Validity (Pure Fresh LEC Call-Ups, n=56)', 'tab:translation_multiyear'))
        f.write(df_to_latex(t4, '2026 ERL Top-5 Scouting Prospects per Role (Prospect-Calibrated Scale)', 'tab:top5_2026'))

    print(f"[OK] Saved {md_path} and {tex_path}")


if __name__ == '__main__':
    val_df = compute_2026_validation_table()
    sel_df = pd.read_csv(os.path.join(OUT_ROOT, 'summary', 'multiyear_selection.csv'))
    tr_df = pd.read_csv(os.path.join(OUT_ROOT, 'summary', 'multiyear_translation.csv'))
    cohort_df = pd.read_csv(os.path.join(OUT_ROOT, 'summary', 'multiyear_cohort_players.csv'))
    erl_all = load_pooled_multiyear_erl()

    plot_fig1_validation_dashboard(val_df)
    plot_fig2_selection_roc(erl_all, sel_df)
    plot_fig3_translation_persistence(tr_df, cohort_df)
    plot_fig4_translation_scatter(cohort_df)
    export_tables(val_df, sel_df, tr_df)
    print(f"\n[SUCCESS] All thesis figures and tables exported to ./{ASSETS_DIR}/")