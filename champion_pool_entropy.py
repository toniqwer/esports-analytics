import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Generating Teammate-Adjusted Champion Pool Entropy Model...")

# 1. Load raw match data for ERL leagues
df = pd.read_csv(csv_file, low_memory=False)
erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']
erl_df = df[df['league'].isin(erl_leagues)].copy()

# 2. Compute Non-Mid Teammates' Average GD@15 per game & team
teammates = erl_df[erl_df['position'].isin(['top', 'jng', 'bot', 'sup'])].dropna(
    subset=['gameid', 'teamname', 'golddiffat15']
)
tm_gd15 = teammates.groupby(['gameid', 'teamname'])['golddiffat15'].mean().reset_index(
    name='Teammates_Avg_GD15'
)

# Attach teammate early-game context to each mid laner row
mids = erl_df[erl_df['position'] == 'mid'][
    ['gameid', 'teamname', 'playername', 'champion', 'golddiffat15']
].dropna().copy()
mids = mids.merge(tm_gd15, on=['gameid', 'teamname'], how='inner').drop(columns=['teamname'])

# Merge per-game contextualized residuals
df_eff = pd.read_csv('efficiency_results.csv')
df_macro = pd.read_csv('macro_results.csv')
df_surv = pd.read_csv('survivability_results.csv')

games = mids.merge(df_eff, on=['gameid', 'playername'], how='inner')
games = games.merge(df_macro, on=['gameid', 'playername'], how='inner')
games = games.merge(df_surv, on=['gameid', 'playername'], how='inner')

# 3. Compute Champion-Adjusted Laning per game (Bayesian-shrunk baseline)
champ_gd = games.groupby('champion').agg(
    champ_total_games=('golddiffat15', 'count'),
    raw_champ_gd15=('golddiffat15', 'mean')
).reset_index()

C_baseline = 5
champ_gd['expected_champ_gd15'] = (
    (champ_gd['champ_total_games'] * champ_gd['raw_champ_gd15']) /
    (champ_gd['champ_total_games'] + C_baseline)
)

games = games.merge(champ_gd[['champion', 'expected_champ_gd15']], on='champion', how='left')
games['Champ_Laning_Delta'] = games['golddiffat15'] - games['expected_champ_gd15']

# 4. Build Per-Game Performance Score & Residualize Against Teammate State
def calculate_robust_z(series):
    median = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)
    robust_std = iqr / 1.349
    if robust_std == 0:
        return series - median
    return (series - median) / robust_std

games['z_lane_g'] = calculate_robust_z(games['Champ_Laning_Delta'])
games['z_eff_g'] = calculate_robust_z(games['True_Efficiency_Delta'])
games['z_macro_g'] = calculate_robust_z(games['Shotcalling_Delta'])
games['z_surv_g'] = calculate_robust_z(games['True_Survivability_Delta'])

games['Game_Perf_Z_Raw'] = (
    games['z_lane_g'] + games['z_eff_g'] + games['z_macro_g'] + games['z_surv_g']
) / 4.0

# Strip out variance explained by non-mid teammates' early gold state
X_tm = games[['Teammates_Avg_GD15']]
y_raw = games['Game_Perf_Z_Raw']

tm_reg = LinearRegression()
tm_reg.fit(X_tm, y_raw)
tm_r2 = tm_reg.score(X_tm, y_raw)
print(f"Teammate GD@15 explained {tm_r2 * 100:.1f}% of raw per-game performance variance (now removed).")

games['Game_Perf_Z'] = calculate_robust_z(y_raw - tm_reg.predict(X_tm))

# 5. Aggregate to Player-Champion Level (Audit Breakdown)
player_base = games.groupby('playername')['Game_Perf_Z'].mean().reset_index(name='Player_Base_Perf_Z')

champ_perf = games.groupby(['playername', 'champion']).agg(
    Champ_Games=('gameid', 'count'),
    Raw_Champ_Perf_Z=('Game_Perf_Z', 'mean'),
    Avg_Laning_Delta=('Champ_Laning_Delta', 'mean'),
    Avg_Eff_Delta=('True_Efficiency_Delta', 'mean'),
    Avg_Macro_Delta=('Shotcalling_Delta', 'mean'),
    Avg_Surv_Delta=('True_Survivability_Delta', 'mean')
).reset_index()

champ_perf = champ_perf.merge(player_base, on='playername', how='left')

C_champ = 2

# Filter A: League-Level Viability (shrunk toward league average 0.0)
champ_perf['Shrunk_Champ_Perf_Z'] = (
    (champ_perf['Champ_Games'] * champ_perf['Raw_Champ_Perf_Z']) /
    (champ_perf['Champ_Games'] + C_champ)
)
VIABILITY_THRESHOLD = -0.25
champ_perf['Is_Viable'] = champ_perf['Shrunk_Champ_Perf_Z'] >= VIABILITY_THRESHOLD
champ_perf['Champ_Status'] = np.where(champ_perf['Is_Viable'], 'Viable', 'Liability')

# Filter B: Player-Relative Consistency (shrunk toward the player's own season baseline)
champ_perf['Raw_Rel_Delta'] = champ_perf['Raw_Champ_Perf_Z'] - champ_perf['Player_Base_Perf_Z']
champ_perf['Shrunk_Rel_Delta'] = (
    (champ_perf['Champ_Games'] * champ_perf['Raw_Rel_Delta']) /
    (champ_perf['Champ_Games'] + C_champ)
)
CONSISTENCY_THRESHOLD = -0.30
champ_perf['Is_Consistent'] = champ_perf['Shrunk_Rel_Delta'] >= CONSISTENCY_THRESHOLD
champ_perf['Consistency_Status'] = np.where(champ_perf['Is_Consistent'], 'Consistent', 'Drop-Off')

# Export granular per-champion audit table
champ_perf = champ_perf.sort_values(by=['playername', 'Champ_Games'], ascending=[True, False])
champ_perf.to_csv('player_champion_breakdown.csv', index=False)

# 6. Compute Raw, League-Viable, and Player-Consistent Shannon Entropy
def effective_pool_size(counts):
    total = counts.sum()
    if total == 0 or len(counts) == 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log(probs))
    return float(np.exp(entropy))

player_records = []
for player, group in champ_perf.groupby('playername'):
    total_games = group['Champ_Games'].sum()
    if total_games < 10:
        continue

    raw_eff_pool = effective_pool_size(group['Champ_Games'])

    # League-viable pool (teammate-adjusted)
    viable_group = group[group['Is_Viable']]
    viable_eff_pool = effective_pool_size(viable_group['Champ_Games'])
    viable_share = viable_group['Champ_Games'].sum() / total_games

    # Player-consistent pool (independent of player's overall tier/team)
    consistent_group = group[group['Is_Consistent']]
    consistent_eff_pool = effective_pool_size(consistent_group['Champ_Games'])
    consistent_share = consistent_group['Champ_Games'].sum() / total_games

    # Comfort Drop-Off: Flex picks (3rd+ most played) minus Top 2 comfort picks
    group_sorted = group.sort_values('Champ_Games', ascending=False)
    top2 = group_sorted.iloc[:2]
    flex = group_sorted.iloc[2:]

    top2_perf = np.average(top2['Raw_Champ_Perf_Z'], weights=top2['Champ_Games'])
    if len(flex) > 0:
        flex_perf = np.average(flex['Raw_Champ_Perf_Z'], weights=flex['Champ_Games'])
        flex_dropoff = flex_perf - top2_perf
    else:
        flex_dropoff = np.nan

    player_records.append({
        'playername': player,
        'Pool_Games': total_games,
        'Unique_Champs': len(group),
        'Viable_Unique_Champs': len(viable_group),
        'Raw_Effective_Champs': round(raw_eff_pool, 2),
        'Viable_Effective_Champs': round(viable_eff_pool, 2),
        'Viable_Game_Share': round(viable_share, 3),
        'Consistent_Effective_Champs': round(consistent_eff_pool, 2),
        'Consistent_Game_Share': round(consistent_share, 3),
        'Consistency_Pool_Drop': round(raw_eff_pool - consistent_eff_pool, 2),
        'Flex_Dropoff_Z': round(flex_dropoff, 3) if pd.notna(flex_dropoff) else np.nan
    })

pool_df = pd.DataFrame(player_records)

# 7. Adjust Viable Effective Pool for Sample Size using log(Games)
X_games = np.log(pool_df[['Pool_Games']])
y_viable = pool_df['Viable_Effective_Champs']

reg = LinearRegression()
reg.fit(X_games, y_viable)

pool_df['Expected_Viable_Pool'] = reg.predict(X_games)
pool_df['Viable_Pool_Residual'] = pool_df['Viable_Effective_Champs'] - pool_df['Expected_Viable_Pool']
pool_df['Z_Viable_Pool_Depth'] = calculate_robust_z(pool_df['Viable_Pool_Residual']).round(3)

# 8. Export Player-Level Pool Risk Metrics
export_cols = [
    'playername', 'Unique_Champs', 'Viable_Unique_Champs',
    'Raw_Effective_Champs', 'Viable_Effective_Champs', 'Viable_Game_Share',
    'Consistent_Effective_Champs', 'Consistent_Game_Share', 'Consistency_Pool_Drop',
    'Flex_Dropoff_Z', 'Z_Viable_Pool_Depth'
]
pool_df[export_cols].to_csv('champion_pool_results.csv', index=False)

print("[SUCCESS] Exported teammate-adjusted 'champion_pool_results.csv' and 'player_champion_breakdown.csv'.")

print("\nTop 5 Deepest Viable Champion Pools (Teammate & Games-Adjusted):")
for _, r in pool_df.sort_values('Z_Viable_Pool_Depth', ascending=False).head(5).iterrows():
    print(f"{r['playername']:<15} | Raw: {r['Raw_Effective_Champs']:>5.2f} -> Viable: {r['Viable_Effective_Champs']:>5.2f} "
          f"| Viable Share: {r['Viable_Game_Share']*100:>5.1f}% | Adj Z: {r['Z_Viable_Pool_Depth']:>+5.2f}")

print("\nTop 5 True 'Fake Versatility' Traps (Drop Below Player's Own Baseline):")
for _, r in pool_df.sort_values('Consistency_Pool_Drop', ascending=False).head(5).iterrows():
    print(f"{r['playername']:<15} | Raw: {r['Raw_Effective_Champs']:>5.2f} -> Consistent: {r['Consistent_Effective_Champs']:>5.2f} "
          f"(Drop: -{r['Consistency_Pool_Drop']:.2f}) | Flex Drop-Off: {r['Flex_Dropoff_Z']:>+6.3f}")