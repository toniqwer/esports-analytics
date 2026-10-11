import pandas as pd
from sklearn.linear_model import LinearRegression

# 1. Load Data
csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Loading ERL data for Expected Efficiency (xV) modeling...")
df = pd.read_csv(csv_file, low_memory=False)

erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']
df_erl = df[df['league'].isin(erl_leagues)].copy()

# Drop rows missing critical late-game metrics
df_erl = df_erl.dropna(subset=['damageshare', 'earnedgoldshare', 'gamelength', 'champion', 'split'])

# 2. Feature Engineering: Actual Efficiency & Champion Baselines
df_erl['D_minus_G'] = df_erl['damageshare'] - df_erl['earnedgoldshare']

champ_dmg_baselines = df_erl[df_erl['position'] != 'team'].groupby('champion')['damageshare'].mean().reset_index()
champ_dmg_baselines = champ_dmg_baselines.rename(columns={'damageshare': 'champ_avg_dmg_share'})

mid_eff_baselines = df_erl[df_erl['position'] == 'mid'].groupby('champion')['D_minus_G'].mean().reset_index()
mid_eff_baselines = mid_eff_baselines.rename(columns={'D_minus_G': 'mid_champ_base_eff'})

# 3. Calculate Ally Base Damage (The "Teammate Vacuum" Factor)
df_players = df_erl[df_erl['position'] != 'team'].copy()
df_players = pd.merge(df_players, champ_dmg_baselines, on='champion', how='left')

team_expected_dmg = df_players.groupby(['gameid', 'teamname'])['champ_avg_dmg_share'].sum().reset_index()
team_expected_dmg = team_expected_dmg.rename(columns={'champ_avg_dmg_share': 'team_total_base_dmg'})

mids = df_players[df_players['position'] == 'mid'].copy()
mids = pd.merge(mids, team_expected_dmg, on=['gameid', 'teamname'], how='left')
mids['ally_base_damage'] = mids['team_total_base_dmg'] - mids['champ_avg_dmg_share']

mids = pd.merge(mids, mid_eff_baselines, on='champion', how='left')

# 4. Train the Expected Value Regression (Global ERL Baseline)
features = ['gamelength', 'ally_base_damage', 'mid_champ_base_eff']
mids = mids.dropna(subset=features + ['D_minus_G'])

X = mids[features]
y = mids['D_minus_G']

reg = LinearRegression()
reg.fit(X, y)

# 5. Calculate Residual and Apply Dynamic Competitive Weights
mids['expected_D_minus_G'] = reg.predict(X)
mids['Raw_Efficiency_Delta'] = mids['D_minus_G'] - mids['expected_D_minus_G']

# Load the mathematically calculated Strength of Competition multipliers
try:
    weights_df = pd.read_csv('dynamic_league_weights.csv')
    weights_df = weights_df.rename(columns={'domestic_league': 'league', 'Dynamic_Weight': 'league_weight'})
    mids = pd.merge(mids, weights_df, on='league', how='left')
except FileNotFoundError:
    print("Warning: dynamic_league_weights.csv not found. Defaulting to 0.7.")
    mids['league_weight'] = 0.7

mids['league_weight'] = mids['league_weight'].fillna(0.7)

# Apply the Amateur/Promotion 50% Penalty
is_promo = mids['split'].str.contains('Promotion|Relegation|Qualifier', case=False, na=False)
mids.loc[is_promo, 'league_weight'] *= 0.50

# Apply the final mathematically adjusted weight to the delta
mids['True_Efficiency_Delta'] = mids['Raw_Efficiency_Delta'] * mids['league_weight']

# 6. EXPORT RESULTS FOR MASTER PIPELINE
mids[['gameid', 'playername', 'True_Efficiency_Delta']].to_csv('efficiency_results.csv', index=False)
print("\n[SUCCESS] Exported 'efficiency_results.csv' with Global Regressions and Dynamic Weights applied.")