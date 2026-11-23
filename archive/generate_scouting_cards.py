import os
import pandas as pd
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')  # Headless backend for WSL Ubuntu
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ==========================================
# 1. LOAD DATA & HYBRID TIER-2 FIFA SCALERS
# ==========================================
df = pd.read_csv('Final_Mid_Laner_Evaluations.csv')

def scale_linear_fifa(series, center=62, spread=5.0, low=40, high=84):
    """Linear Z-scaling for OVR so genuine generational outliers keep their true gap."""
    mean = series.mean()
    std = series.std()
    if std == 0 or pd.isna(std):
        return pd.Series(int(round(center)), index=series.index, dtype='Int64')
    scaled = center + spread * ((series - mean) / std)
    return scaled.clip(low, high).round().astype('Int64')

def scale_rankit_fifa(series, center=62, spread=8.5, low=40, high=86):
    """Rank-based Inverse Normal scaling: forces every attribute onto an identical bell curve."""
    valid = series.dropna()
    n = len(valid)
    if n == 0:
        return pd.Series(int(round(center)), index=series.index, dtype='Int64')
    # Continuity-corrected percentile ranks in (0, 1), mapped to standard normal Z
    ranks = valid.rank(method='average')
    pct = (ranks - 0.5) / n
    z_norm = pd.Series(norm.ppf(pct), index=valid.index)
    scaled = (center + spread * z_norm).clip(low, high).round()
    return scaled.reindex(series.index).astype('Int64')

fifa_df = pd.DataFrame({'playername': df['playername']})

# 1.7x spread ratio (5.0 OVR vs 8.5 sub-attributes) ensures balanced prospects
# still flash at least one signature tool higher than their OVR.
fifa_df['OVR'] = scale_linear_fifa(
    df['Holistic_Impact_Score'], center=62, spread=5.0, low=40, high=84
)

sub_attr_map = {
    'LAN': 'Z_Laning_Smoothed',
    'EFF': 'Z_Efficiency_Smoothed',
    'MAC': 'Z_Macro_Smoothed',
    'SUR': 'Z_Survivability_Smoothed',
    'DPT': 'Z_Viable_Pool_Depth',
    'FLX': 'Flex_Dropoff_Z',
    'DRF': 'Z_Setup_Difficulty'
}

for code, col in sub_attr_map.items():
    if col in df.columns:
        fifa_df[code] = scale_rankit_fifa(
            df[col], center=62, spread=8.5, low=40, high=86
        )

# Pool Consistency kept as a direct 0-100% stat
if 'Consistent_Game_Share' in df.columns:
    fifa_df['CON%'] = (df['Consistent_Game_Share'] * 100).clip(0, 100).round().astype('Int64')

# Pool Consistency kept as a direct 0-100% stat
if 'Consistent_Game_Share' in df.columns:
    fifa_df['CON%'] = (df['Consistent_Game_Share'] * 100).clip(0, 100).round().astype('Int64')

def draft_tag(drf):
    if pd.isna(drf):
        return "Balanced Draft"
    if drf >= 67:
        return "Weak-Side Burden"
    if drf <= 57:
        return "Counter-Pick Luxury"
    return "Balanced Draft"

fifa_df['Draft_Context'] = fifa_df['DRF'].apply(draft_tag)

# Preserve exact Holistic_Impact_Score ranking order for tie-breaking
order = df['Holistic_Impact_Score'].sort_values(ascending=False).index

# Preserve exact Holistic_Impact_Score ranking order for tie-breaking
order = df['Holistic_Impact_Score'].sort_values(ascending=False).index
fifa_df = fifa_df.loc[order].reset_index(drop=True)

fifa_df.to_csv('Scouting_Ratings_FIFA.csv', index=False)

print("=== TOP 15 ERL MID LANERS (PROSPECT-CALIBRATED FIFA SCALE) ===")
print(fifa_df.head(15).to_string(index=False))

# Verify no Top 15 player has OVR higher than their best core skill stat
top15 = fifa_df.head(15)
core_max = top15[['LAN', 'EFF', 'MAC', 'SUR']].max(axis=1)
violations = (top15['OVR'] > core_max).sum()
print(f"\nTop 15 players with OVR > max(LAN, EFF, MAC, SUR): {violations}")

print("\n=== LEAGUE-WIDE ATTRIBUTE DISTRIBUTION CHECK ===")
num_cols = [c for c in ['OVR', 'LAN', 'EFF', 'MAC', 'SUR', 'DPT', 'FLX', 'DRF'] if c in fifa_df.columns]
print(fifa_df[num_cols].astype(float).agg(['mean', 'median', 'std', 'min', 'max']).round(1))
print("\n[SUCCESS] Saved 'Scouting_Ratings_FIFA.csv'.")

# ==========================================
# 2. RENDER FIFA-STYLE PROSPECT CARDS (PNG)
# ==========================================
os.makedirs('scouting_cards', exist_ok=True)

def rating_color(val):
    if pd.isna(val):
        return '#64748b'
    if val >= 75:
        return '#22c55e'  # Tier-1 Ready / Elite Tool (Green)
    if val >= 68:
        return '#84cc16'  # Upper ERL Starter (Lime)
    if val >= 62:
        return '#eab308'  # ERL Average (Gold/Amber)
    return '#ef4444'      # Below ERL Average (Red)

def create_player_card(player_row, rank, out_dir='scouting_cards'):
    name = player_row['playername']
    ovr = int(player_row['OVR'])
    draft = player_row['Draft_Context']
    drf_score = int(player_row['DRF']) if pd.notna(player_row['DRF']) else 62

    stat_labels = [
        ('LAN', 'Laning'),
        ('EFF', 'Efficiency'),
        ('MAC', 'Macro'),
        ('SUR', 'Survivability'),
        ('DPT', 'Pool Depth'),
        ('FLX', 'Flex Form')
    ]

    codes = [c for c, _ in stat_labels]
    names = [n for _, n in stat_labels]
    vals = [int(player_row[c]) if pd.notna(player_row[c]) else 62 for c in codes]

    fig = plt.figure(figsize=(10.8, 5.5), facecolor='#0f172a')
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    # --- LEFT PANEL: OVR Badge + Attribute Bars ---
    ax_left = fig.add_subplot(gs[0, 0])
    ax_left.set_facecolor('#0f172a')
    ax_left.set_xlim(0, 100)
    ax_left.set_ylim(0, 100)
    ax_left.axis('off')

    ovr_col = rating_color(ovr)
    ax_left.text(10, 88, str(ovr), fontsize=36, fontweight='bold', color=ovr_col, ha='center', va='center')
    ax_left.text(10, 77, "OVR", fontsize=10, fontweight='bold', color='#94a3b8', ha='center', va='center')

    ax_left.text(24, 90, f"{name}", fontsize=22, fontweight='bold', color='#f8fafc', va='center')
    ax_left.text(24, 80, f"ERL Mid  |  Rank #{rank}  |  {draft} ({drf_score})",
                 fontsize=10, color='#94a3b8', va='center')

    ax_left.plot([2, 98], [70, 70], color='#334155', linewidth=1.2)

    y_positions = np.linspace(60, 12, len(stat_labels))
    for y, code, full_name, val in zip(y_positions, codes, names, vals):
        col = rating_color(val)
        ax_left.text(2, y, f"{code}", fontsize=11, fontweight='bold', color='#cbd5e1', va='center')
        ax_left.text(15, y, f"{full_name}", fontsize=10, color='#94a3b8', va='center')
        # Extra gap after "Survivability" before the bar track starts
        ax_left.barh(y, 44, left=43, height=4.2, color='#1e293b', edgecolor='none')
        bar_w = max(2, ((val - 40) / 46.0) * 44)
        ax_left.barh(y, bar_w, left=43, height=4.2, color=col, edgecolor='none')
        ax_left.text(94, y, str(val), fontsize=12, fontweight='bold', color=col, ha='center', va='center')

    if 'CON%' in player_row and pd.notna(player_row['CON%']):
        ax_left.text(2, 2, f"Pool Consistency: {int(player_row['CON%'])}%   |   ERL Avg = 62   |   Tier-1 Ready = 75+",
                     fontsize=9, color='#94a3b8', va='center')

    # --- RIGHT PANEL: 6-Axis Radar Chart (40-86 Scale) ---
    ax_radar = fig.add_subplot(gs[0, 1], polar=True)
    ax_radar.set_facecolor('#1e293b')

    angles = np.linspace(0, 2 * np.pi, len(codes), endpoint=False).tolist()
    plot_vals = vals + vals[:1]
    plot_angles = angles + angles[:1]

    ax_radar.set_theta_offset(np.pi / 2)
    ax_radar.set_theta_direction(-1)
    ax_radar.set_ylim(40, 86)
    ax_radar.set_yticks([50, 62, 75, 85])
    ax_radar.set_yticklabels(['50', '62', '75', '85'], color='#64748b', fontsize=8)
    ax_radar.set_xticks(angles)
    ax_radar.set_xticklabels(names, color='#e2e8f0', fontsize=9.5, fontweight='bold')
    ax_radar.tick_params(axis='x', pad=14)
    ax_radar.spines['polar'].set_color('#334155')
    ax_radar.grid(color='#334155', linestyle='--', linewidth=0.8)

    # ERL Average (62) and Tier-1 Ready (75) reference rings
    ax_radar.plot(plot_angles, [62] * len(plot_angles), color='#64748b', linestyle=':', linewidth=1.2, label='ERL Avg (62)')
    ax_radar.plot(plot_angles, [75] * len(plot_angles), color='#38bdf8', linestyle='--', linewidth=1.0, alpha=0.6, label='Tier-1 Ready (75)')

    ax_radar.plot(plot_angles, plot_vals, color=ovr_col, linewidth=2.2)
    ax_radar.fill(plot_angles, plot_vals, color=ovr_col, alpha=0.28)

    ax_radar.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        labelcolor='#94a3b8'
    )

    out_path = os.path.join(out_dir, f"card_{rank:02d}_{name}.png")
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='#0f172a')
    plt.close(fig)

for idx in range(min(5, len(fifa_df))):
    create_player_card(fifa_df.iloc[idx], rank=idx + 1)

print("[SUCCESS] Generated Top 5 prospect-calibrated scouting cards inside './scouting_cards/'.")