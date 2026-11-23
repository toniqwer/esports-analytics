import argparse
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from role_config import get_role_config, get_role_output_dir


def scale_linear_fifa(series: pd.Series, center=62.0, spread=5.0, low=40.0, high=85.0) -> pd.Series:
    std = series.std()
    if std == 0 or pd.isna(std):
        return pd.Series(int(round(center)), index=series.index, dtype='Int64')
    z = (series - series.mean()) / std
    return (center + spread * z).clip(low, high).round(0).astype('Int64')


def scale_rankit_fifa(series: pd.Series, center=62.0, spread=8.5, low=40.0, high=86.0) -> pd.Series:
    valid = series.dropna()
    n = len(valid)
    if n == 0:
        return pd.Series(pd.NA, index=series.index, dtype='Int64')
    ranks = valid.rank(method='average')
    p = (ranks - 0.5) / n
    z_rankit = pd.Series(norm.ppf(p.clip(1e-4, 1 - 1e-4)), index=valid.index)
    scaled = (center + spread * z_rankit).clip(low, high).round(0)
    return scaled.reindex(series.index).astype('Int64')


def draft_context_tag(drf) -> str:
    if pd.isna(drf):
        return 'N/A'
    if drf >= 67:
        return 'Weak-Side Burden'
    if drf <= 57:
        return 'Counter-Pick Luxury'
    return 'Balanced Draft'


def rating_color(val) -> str:
    if pd.isna(val):
        return '#64748b'
    if val >= 75:
        return '#22c55e'  # Tier-1 Ready / Elite Tool
    if val >= 68:
        return '#84cc16'  # Upper ERL Starter
    if val >= 62:
        return '#eab308'  # ERL Average
    return '#ef4444'      # Below ERL Average


def render_scouting_card(row: pd.Series, cfg: dict, out_path: str):
    name = str(row['playername'])
    ovr = int(row['OVR'])
    rank = int(row['Rank'])
    team = str(row['Team']) if pd.notna(row['Team']) else 'Unknown'
    league = str(row['League']) if pd.notna(row['League']) else 'ERL'
    games = int(row['games'])
    draft = row['Draft_Context']
    drf_txt = f"{int(row['DRF'])}" if pd.notna(row['DRF']) else "N/A"

    stat_labels = [(c, cfg['pillars'][c]['label']) for c in cfg['pillars'].keys()] + [
        ('DPT', 'Pool Depth'),
        ('FLX', 'Flex Form'),
    ]
    codes = [c for c, _ in stat_labels]
    names = [n for _, n in stat_labels]
    raw_vals = [row[c] for c in codes]
    radar_vals = [int(v) if pd.notna(v) else 62 for v in raw_vals]

    fig = plt.figure(figsize=(11.0, 5.6), facecolor='#0f172a')
    gs = GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28)

    # Left Panel: OVR Badge + Attribute Bars
    ax_left = fig.add_subplot(gs[0, 0])
    ax_left.set_facecolor('#0f172a')
    ax_left.set_xlim(0, 100)
    ax_left.set_ylim(0, 100)
    ax_left.axis('off')

    ovr_col = rating_color(ovr)
    ax_left.text(10, 88, str(ovr), fontsize=36, fontweight='bold', color=ovr_col, ha='center', va='center')
    ax_left.text(10, 77, "OVR", fontsize=10, fontweight='bold', color='#94a3b8', ha='center', va='center')

    ax_left.text(23, 91, name, fontsize=21, fontweight='bold', color='#f8fafc', va='center')
    ax_left.text(23, 82, f"ERL {cfg['display_name']}  |  #{rank}  |  {team} ({league}, {games}g)",
                 fontsize=9.5, color='#cbd5e1', va='center')
    ax_left.text(23, 75, f"Draft Context: {draft} (DRF {drf_txt})",
                 fontsize=9.0, color='#94a3b8', va='center')

    ax_left.plot([2, 98], [69, 69], color='#334155', linewidth=1.2)

    y_positions = np.linspace(60, 13, len(stat_labels))
    for y, code, full_name, rval in zip(y_positions, codes, names, raw_vals):
        ax_left.text(2, y, code, fontsize=11, fontweight='bold', color='#cbd5e1', va='center')
        ax_left.text(14, y, full_name, fontsize=10, color='#94a3b8', va='center')
        ax_left.barh(y, 44, left=43, height=4.2, color='#1e293b', edgecolor='none')
        if pd.notna(rval):
            val = int(rval)
            col = rating_color(val)
            bar_w = max(2.0, ((val - 40.0) / 46.0) * 44.0)
            ax_left.barh(y, bar_w, left=43, height=4.2, color=col, edgecolor='none')
            ax_left.text(94, y, str(val), fontsize=12, fontweight='bold', color=col, ha='center', va='center')
        else:
            ax_left.text(94, y, "N/A", fontsize=10, fontweight='bold', color='#64748b', ha='center', va='center')

    if pd.notna(row.get('CON%')):
        viab_txt = f" ({int(row['Viable_Unique_Champs'])}/{int(row['Unique_Champs'])} viable)" if pd.notna(row.get('Viable_Unique_Champs')) else ""
        ax_left.text(2, 2.5, f"Pool Consistency: {row['CON%']:.1f}%{viab_txt}   |   ERL Avg = 62   |   Tier-1 Ready = 75+",
                     fontsize=8.5, color='#94a3b8', va='center')

    # Right Panel: 6-Axis Radar Chart
    ax_radar = fig.add_subplot(gs[0, 1], polar=True)
    ax_radar.set_facecolor('#1e293b')

    angles = np.linspace(0, 2 * np.pi, len(codes), endpoint=False).tolist()
    plot_vals = radar_vals + radar_vals[:1]
    plot_angles = angles + angles[:1]

    ax_radar.set_theta_offset(np.pi / 2)
    ax_radar.set_theta_direction(-1)
    ax_radar.set_ylim(40, 86)
    ax_radar.set_yticks([50, 62, 75, 85])
    ax_radar.set_yticklabels(['50', '62', '75', '85'], color='#64748b', fontsize=8)
    ax_radar.set_xticks(angles)
    ax_radar.set_xticklabels(names, color='#e2e8f0', fontsize=9.5, fontweight='bold')
    ax_radar.tick_params(axis='x', pad=6)
    for lbl, ang in zip(ax_radar.get_xticklabels(), angles):
        deg = np.degrees(ang) % 360
        if 15 < deg < 165:
            lbl.set_horizontalalignment('left')
        elif 195 < deg < 345:
            lbl.set_horizontalalignment('right')
        else:
            lbl.set_horizontalalignment('center')
    ax_radar.spines['polar'].set_color('#334155')
    ax_radar.grid(color='#334155', linestyle='--', linewidth=0.8)

    ax_radar.plot(plot_angles, [62] * len(plot_angles), color='#64748b', linestyle=':', linewidth=1.2, label='ERL Avg (62)')
    ax_radar.plot(plot_angles, [75] * len(plot_angles), color='#38bdf8', linestyle='--', linewidth=1.0, alpha=0.6, label='Tier-1 Ready (75)')
    ax_radar.plot(plot_angles, plot_vals, color=ovr_col, linewidth=2.2)
    ax_radar.fill(plot_angles, plot_vals, color=ovr_col, alpha=0.28)

    ax_radar.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.5, labelcolor='#94a3b8')

    plt.savefig(out_path, dpi=200, bbox_inches='tight', pad_inches=0.25, facecolor='#0f172a')
    plt.close(fig)


def run_scouting_cards(role: str, top_n: int = 15):
    cfg = get_role_config(role)
    out_dir = get_role_output_dir(role)
    df = pd.read_csv(os.path.join(out_dir, 'master_evaluation.csv'))
    pillar_codes = list(cfg['pillars'].keys())

    df['OVR'] = scale_linear_fifa(df['Holistic_Impact_Score'], center=62.0, spread=5.0, low=40.0, high=85.0)
    for code in pillar_codes:
        df[code] = scale_rankit_fifa(df[f'Z_{code}_Smoothed'], center=62.0, spread=8.5, low=40.0, high=86.0)

    df['DPT'] = scale_rankit_fifa(df['Z_Viable_Pool_Depth'], center=62.0, spread=8.5, low=40.0, high=86.0)
    df['FLX'] = scale_rankit_fifa(df['Flex_Dropoff_Z'], center=62.0, spread=8.5, low=40.0, high=86.0)
    df['DRF'] = scale_rankit_fifa(df['Z_Setup_Difficulty'], center=62.0, spread=8.5, low=40.0, high=86.0)
    df['CON%'] = (df['Consistent_Game_Share'] * 100.0).clip(0, 100).round(1)
    df['Draft_Context'] = df['DRF'].apply(draft_context_tag)

    export_cols = (
        ['Rank', 'playername', 'Team', 'League', 'games', 'OVR']
        + pillar_codes
        + ['DPT', 'FLX', 'CON%', 'DRF', 'Draft_Context', 'Viable_Unique_Champs', 'Unique_Champs', 'Holistic_Impact_Score']
    )
    out_csv = os.path.join(out_dir, 'Scouting_Ratings_FIFA.csv')
    df[export_cols].to_csv(out_csv, index=False)

    stat_cols = ['OVR'] + pillar_codes + ['DPT', 'FLX', 'DRF']
    print(f"\n[SUCCESS] {cfg['display_name']} FIFA Scouting Ratings saved -> {out_csv}")
    print("\n--- RATING DISTRIBUTION DIAGNOSTICS ---")
    print(df[stat_cols].astype(float).agg(['mean', 'std', 'min', 'max']).round(2).to_string())

    top_df = df.head(top_n)
    violations = (top_df['OVR'] > top_df[pillar_codes].max(axis=1)).sum()
    print(f"Top {top_n} players with OVR > max(core pillars): {violations}")

    disp_cols = ['Rank', 'playername', 'Team', 'League', 'games', 'OVR'] + pillar_codes + ['DPT', 'FLX', 'CON%', 'DRF', 'Draft_Context']
    print(f"\n--- TOP {top_n} ERL {cfg['plural_name'].upper()} (HYBRID FIFA RATINGS) ---")
    print(top_df[disp_cols].to_string(index=False))

    lux = (top_df['Draft_Context'] == 'Counter-Pick Luxury').sum()
    bur = (top_df['Draft_Context'] == 'Weak-Side Burden').sum()
    bal = (top_df['Draft_Context'] == 'Balanced Draft').sum()
    print(f"\n[TOP {top_n} DRAFT CONTEXT] Counter-Pick Luxury: {lux}/{top_n} | Balanced: {bal}/{top_n} | Weak-Side Burden: {bur}/{top_n}")

    cards_dir = os.path.join(out_dir, 'scouting_cards')
    for _, row in top_df.iterrows():
        safe_name = re.sub(r'[^A-Za-z0-9_-]+', '_', str(row['playername']))
        card_path = os.path.join(cards_dir, f"{int(row['Rank']):02d}_{safe_name}.png")
        render_scouting_card(row, cfg, card_path)
    print(f"[SUCCESS] Rendered {len(top_df)} landscape Bar+Radar scouting cards -> {cards_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    parser.add_argument('--top-n', type=int, default=15)
    args = parser.parse_args()
    run_scouting_cards(args.role, args.top_n)