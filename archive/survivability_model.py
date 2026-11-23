import pandas as pd
from sklearn.linear_model import LinearRegression

csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Generating Context-Aware Expected Deaths (xD) Model...")
df = pd.read_csv(csv_file, low_memory=False)

# 1. Filter for Mid Laners and valid leagues
erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']
df_erl = df[df['league'].isin(erl_leagues)].copy()

mids = df_erl[df_erl['position'] == 'mid'].copy()
teams = df_erl[df_erl['position'] == 'team'][['gameid', 'teamname', 'deaths']].rename(columns={'deaths': 'total_team_deaths'})

# 2. Merge team deaths to calculate 'ally_deaths' (Teammate Vacuum)
mids = pd.merge(mids, teams, on=['gameid', 'teamname'], how='left')
mids['ally_deaths'] = mids['total_team_deaths'] - mids['deaths']

mids = mids.dropna(subset=['deaths', 'gamelength', 'champion', 'ally_deaths', 'split'])

# 3. Establish Champion Risk Baselines
champ_risk = mids.groupby('champion')['deaths'].mean().reset_index()
champ_risk = champ_risk.rename(columns={'deaths': 'champ_base_deaths'})
mids = pd.merge(mids, champ_risk, on='champion', how='left')

# 4. Train the Expected Deaths Regression
X = mids[['gamelength', 'champ_base_deaths', 'ally_deaths']]
y = mids['deaths']

reg = LinearRegression()
reg.fit(X, y)

# 5. Calculate the Survivability Residual
mids['expected_deaths'] = reg.predict(X)

# We subtract ACTUAL from EXPECTED. 
# If they were expected to die 4 times, but died 1 time, their Delta is +3 (highly survivable).
mids['Raw_Survivability_Delta'] = mids['expected_deaths'] - mids['deaths']

# 6. Apply Dynamic League Weights
try:
    weights_df = pd.read_csv('dynamic_league_weights.csv')
    weights_df = weights_df.rename(columns={'domestic_league': 'league', 'Dynamic_Weight': 'league_weight'})
    mids = pd.merge(mids, weights_df, on='league', how='left')
except FileNotFoundError:
    mids['league_weight'] = 0.7

mids['league_weight'] = mids['league_weight'].fillna(0.7)

is_promo = mids['split'].str.contains('Promotion|Relegation|Qualifier', case=False, na=False)
mids.loc[is_promo, 'league_weight'] *= 0.50

mids['True_Survivability_Delta'] = mids['Raw_Survivability_Delta'] * mids['league_weight']

# 7. Export for the Master Pipeline
output_cols = ['gameid', 'playername', 'True_Survivability_Delta']
mids[output_cols].to_csv('survivability_results.csv', index=False)

print("[SUCCESS] Exported 'survivability_results.csv'.")