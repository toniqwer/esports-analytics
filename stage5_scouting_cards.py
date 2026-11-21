import argparse
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from role_config import get_role_config, get_role_output_dir


def scale_linear_fifa(series: pd.Series, center=62.0, spread=5.0, low=40.0, high=85.0) -> pd.Series:
    std = series.std()
    z = (series - series.mean()) / (std if std > 0 else 1.0)
    return (center + spread * z).clip(low, high).round(0).astype(int)


def scale_rankit_fifa(series: pd.Series, center=62.0, spread=8.5, low=40.0, high=85.0) -> pd.Series:
    n = series.notna().sum()
    ranks = series.rank(method='average')
    p = (ranks - 0.5) / max(n, 1)
    z_rankit = pd.Series(norm.ppf(p.clip(1e-4, 1 - 1e-4)), index=series.index)
    return (center + spread * z_rankit).clip(low, high).round(0).astype(int)


def draft_context_tag(z_diff: float) -> str:
    if pd.isna(z_diff):
        return 'N/A'
    if z_diff >= 0.75:
        return 'Weak-Side Burden'
    if z_diff <= -0.75:
        return 'Counter-Pick Luxury'
    return 'Balanced Draft'


def stat_color(val: int) -> str:
    if val >= 78:
        return '#22c55e'  # Elite green
    if val >= 68:
        return '#38bdf8'  # Strong cyan
    if val >= 56:
        return '#eab308'  # Average gold
    return '#f87171'      # Weakness red


def render_scouting_card(row: pd.Series, pillar_codes: list, role_name: str, out_path: str):
    fig, ax = plt.subplots(figsize=(5.6, 7.2), dpi=180)
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#0f172a')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 130)
    ax.axis('off')

    # Outer card border
    card = FancyBboxPatch((3, 3), 94, 124, boxstyle='round,pad=1.5,rounding_size=4',
                          facecolor='#1e293b', edgecolor='#38bdf8', linewidth=2.0)
    ax.add_patch(card)

    # Top header banner: Rank, Role, OVR
    ax.text(9, 118, f"#{int(row['Rank'])}  {role_name.upper()}", color='#94a3b8', fontsize=10, fontweight='bold')
    ax.text(9, 105, str(row['playername']), color='#f8fafc', fontsize=20, fontweight='bold')
    sub_txt = f"{row['Team']}  •  {row['League']}  •  {int(row['games'])} Games"
    ax.text(9, 98, sub_txt, color='#cbd5e1', fontsize=9.5)

    # OVR Badge
    ovr_box = FancyBboxPatch((72, 101), 20, 20, boxstyle='round,pad=0.6,rounding_size=3',
                             facecolor='#0f172a', edgecolor=stat_color(int(row['OVR'])), linewidth=2.2)
    ax.add_patch(ovr_box)
    ax.text(82, 113.5, f"{int(row['OVR'])}", color=stat_color(int(row['OVR'])),
            fontsize=22, fontweight='bold', ha='center', va='center')
    ax.text(82, 104.5, "OVR", color='#94a3b8', fontsize=8.5, fontweight='bold', ha='center', va='center')

    # Divider
    ax.plot([8, 92], [92, 92], color='#334155', linewidth=1.2)

    # 6-Axis Attribute Bars (4 Core Pillars + DPT + FLX)
    ax.text(9, 86, "CORE PERFORMANCE PILLARS (25% EACH)", color='#94a3b8', fontsize=8.5, fontweight='bold')
    y_positions = [77, 68, 59, 50]
    for code, y in zip(pillar_codes, y_positions):
        val = int(row[code])
        col = stat_color(val)
        ax.text(9, y, code, color='#f8fafc', fontsize=11, fontweight='bold', va='center')
        # Background bar
        ax.add_patch(FancyBboxPatch((23, y - 2.3), 58, 4.6, boxstyle='round,pad=0,rounding_size=1.2',
                                    facecolor='#0f172a', edgecolor='none'))
        fill_w = max(2.0, ((val - 40.0) / 45.0) * 58.0)
        ax.add_patch(FancyBboxPatch((23, y - 2.3), fill_w, 4.6, boxstyle='round,pad=0,rounding_size=1.2',
                                    facecolor=col, edgecolor='none'))
        ax.text(88, y, str(val), color=col, fontsize=12, fontweight='bold', ha='center', va='center')

    # Contextual Champion Pool & Draft Audit Section (0% Weight)
    ax.plot([8, 92], [42, 42], color='#334155', linewidth=1.2)
    ax.text(9, 36.5, "CONTEXTUAL AUDITS (0% OVR WEIGHT)", color='#94a3b8', fontsize=8.5, fontweight='bold')

    for code, label, y in [('DPT', 'Pool Depth', 29), ('FLX', 'Flexibility', 21)]:
        val = int(row[code])
        col = stat_color(val)
        ax.text(9, y, code, color='#f8fafc', fontsize=10.5, fontweight='bold', va='center')
        ax.add_patch(FancyBboxPatch((23, y - 2.0), 58, 4.0, boxstyle='round,pad=0,rounding_size=1.1',
                                    facecolor='#0f172a', edgecolor='none'))
        fill_w = max(2.0, ((val - 40.0) / 45.0) * 58.0)
        ax.add_patch(FancyBboxPatch((23, y - 2.0), fill_w, 4.0, boxstyle='round,pad=0,rounding_size=1.1',
                                    facecolor=col, edgecolor='none'))
        ax.text(88, y, str(val), color=col, fontsize=11.5, fontweight='bold', ha='center', va='center')

    # Footer metadata: CON% & DRF Tag
    tag = row['Draft_Context']
    tag_col = '#22c55e' if tag == 'Weak-Side Burden' else ('#f87171' if tag == 'Counter-Pick Luxury' else '#cbd5e1')
    ax.text(9, 10.5, f"CON%: {row['CON%']:.1f}%  ({int(row['Viable_Champs_Count'])}/{int(row['Total_Champs_Played'])} viable)",
            color='#cbd5e1', fontsize=9)
    ax.text(91, 10.5, f"DRF: {row['DRF']:+.2f} ({tag})",
            color=tag_col, fontsize=9, fontweight='bold', ha='right')

    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_scouting_cards(role: str, top_n: int = 15):
    cfg = get_role_config(role)
    out_dir = get_role_output_dir(role)
    master_path = os.path.join(out_dir, 'master_evaluation.csv')
    df = pd.read_csv(master_path)

    pillar_codes = list(cfg['pillars'].keys())

    # Hybrid Calibration: Linear OVR (preserves elite outlier separation) + Rankit Sub-Attributes (parity across pillars)
    df['OVR'] = scale_linear_fifa(df['Holistic_Impact_Score'], center=62.0, spread=5.0, low=40.0, high=85.0)
    for code in pillar_codes:
        df[code] = scale_rankit_fifa(df[f'Z_{code}_Smoothed'], center=62.0, spread=8.5, low=40.0, high=85.0)

    df['DPT'] = scale_rankit_fifa(df['Effective_Viable_Pool'], center=62.0, spread=8.5, low=40.0, high=85.0)
    df['FLX'] = scale_rankit_fifa(df['Champion_Flexibility_Index'], center=62.0, spread=8.5, low=40.0, high=85.0)
    df['CON%'] = (df['Consistent_Game_Share'] * 100.0).round(1)
    df['DRF'] = df['Z_Setup_Difficulty'].round(2)
    df['Draft_Context'] = df['Z_Setup_Difficulty'].apply(draft_context_tag)

    export_cols = (
        ['Rank', 'playername', 'Team', 'League', 'games', 'OVR']
        + pillar_codes
        + ['DPT', 'FLX', 'CON%', 'DRF', 'Draft_Context', 'Viable_Champs_Count', 'Total_Champs_Played', 'Holistic_Impact_Score']
    )
    out_csv = os.path.join(out_dir, 'Scouting_Ratings_FIFA.csv')
    df[export_cols].to_csv(out_csv, index=False)

    # Distribution diagnostics
    stat_cols = ['OVR'] + pillar_codes + ['DPT', 'FLX']
    print(f"[SUCCESS] {cfg['display_name']} FIFA Scouting Ratings saved -> {out_csv}")
    print("\n--- RATING DISTRIBUTION DIAGNOSTICS ---")
    print(df[stat_cols].agg(['mean', 'std', 'min', 'max']).round(2).to_string())

    top_df = df.head(top_n)
    disp_cols = ['Rank', 'playername', 'Team', 'League', 'games', 'OVR'] + pillar_codes + ['DPT', 'FLX', 'CON%', 'DRF', 'Draft_Context']
    print(f"\n--- TOP {top_n} ERL {cfg['display_name'].upper()}RS (HYBRID FIFA RATINGS) ---")
    print(top_df[disp_cols].to_string(index=False))

    lux = (top_df['Draft_Context'] == 'Counter-Pick Luxury').sum()
    bur = (top_df['Draft_Context'] == 'Weak-Side Burden').sum()
    bal = (top_df['Draft_Context'] == 'Balanced Draft').sum()
    print(f"\n[TOP {top_n} DRAFT CONTEXT BREAKDOWN] Counter-Pick Luxury: {lux}/{top_n} | Balanced: {bal}/{top_n} | Weak-Side Burden: {bur}/{top_n}")

    # Render Top-N PNG Scouting Cards
    cards_dir = os.path.join(out_dir, 'scouting_cards')
    for _, row in top_df.iterrows():
        safe_name = re.sub(r'[^A-Za-z0-9_-]+', '_', str(row['playername']))
        card_path = os.path.join(cards_dir, f"{int(row['Rank']):02d}_{safe_name}.png")
        render_scouting_card(row, pillar_codes, cfg['display_name'], card_path)
    print(f"[SUCCESS] Rendered {len(top_df)} PNG scouting cards -> {cards_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    parser.add_argument('--top-n', type=int, default=15)
    args = parser.parse_args()
    run_scouting_cards(args.role, args.top_n)