import pandas as pd
from sklearn.linear_model import LinearRegression

# 1. Load Data
csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Loading ERL data for Rate-Based Expected Macro (xOPM) modeling...")
df = pd.read_csv(csv_file, low_memory=False)

erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']
df_erl = df[df['league'].isin(erl_leagues)].copy()

# 2. Feature Engineering: Calculate Rates strictly on the TEAM rows
teams_only = df_erl[df_erl['position'] == 'team'].copy()
teams_only['total_objectives'] = teams_only['towers'] + teams_only['dragons'] + teams_only['barons'] + teams_only['heralds'] + teams_only['inhibitors']
teams_only['game_minutes'] = teams_only['gamelength'] / 60
teams_only['OPM'] = teams_only['total_objectives'] / teams_only['game_minutes']
teams_only['KPM'] = teams_only['teamkills'] / teams_only['game_minutes']

# 3. Calculate Champion Macro Baselines (Correcting for Team Strength Bias)
team_season_avg = teams_only.groupby('teamname')['OPM'].mean().reset_index()
team_season_avg = team_season_avg.rename(columns={'OPM': 'team_season_avg_OPM'})

teams_only = pd.merge(teams_only, team_season_avg, on='teamname', how='left')
teams_only['game_OPM_delta'] = teams_only['OPM'] - teams_only['team_season_avg_OPM']

team_delta_map = teams_only[['gameid', 'teamname', 'game_OPM_delta']]
players = df_erl[df_erl['position'] != 'team'].copy()
players = pd.merge(players, team_delta_map, on=['gameid', 'teamname'], how='inner')

league_avg_opm = teams_only['OPM'].mean()
champ_delta_base = players.groupby('champion')['game_OPM_delta'].mean().reset_index()
champ_delta_base['champ_base_OPM'] = league_avg_opm + champ_delta_base['game_OPM_delta']

players = pd.merge(players, champ_delta_base[['champion', 'champ_base_OPM']], on='champion', how='left')
team_draft_macro = players.groupby(['gameid', 'teamname'])['champ_base_OPM'].sum().reset_index()
team_draft_macro = team_draft_macro.rename(columns={'champ_base_OPM': 'team_draft_OPM_score'})

# 4. Filter to Team-Level Rows for Regression (Adding Context Variables)
teams = pd.merge(teams_only, team_draft_macro, on=['gameid', 'teamname'], how='left')

# We now ensure golddiffat15 is present to evaluate the team's mid-game win state
teams = teams.dropna(subset=['KPM', 'team_draft_OPM_score', 'OPM', 'golddiffat15'])

# 5. Train the Rate-Based Expected Objectives (xOPM) Regression (Global ERL Baseline)
# We add golddiffat15 so the model knows if the team was already collapsing/winning at 15 mins
features = ['KPM', 'team_draft_OPM_score', 'golddiffat15']
X = teams[features]
y = teams['OPM']

reg = LinearRegression()
reg.fit(X, y)

teams['expected_OPM'] = reg.predict(X)
teams['team_OPM_residual'] = teams['OPM'] - teams['expected_OPM']

# 6. Assign the Macro Residual and Weight by Champion & Time-Specific Role Fulfillment
mid_laners = df_erl[df_erl['position'] == 'mid'].copy()
mid_laners['killparticipation'] = (mid_laners['kills'] + mid_laners['assists']) / mid_laners['teamkills'].replace(0, 1)

macro_scores = teams[['gameid', 'teamname', 'team_OPM_residual']]
mid_laners = pd.merge(mid_laners, macro_scores, on=['gameid', 'teamname'], how='inner')

# Get static champion baselines for execution weighting
champ_pressure_base = mid_laners.groupby('champion').agg(
    champ_base_kp=('killparticipation', 'mean'),
    champ_base_cspm=('cspm', 'mean')
).reset_index()

mid_laners = pd.merge(mid_laners, champ_pressure_base, on='champion', how='left')
mid_laners = mid_laners.dropna(subset=['killparticipation', 'cspm', 'gamelength', 'champ_base_kp', 'champ_base_cspm', 'split'])

# Train expected KP (xKP) and expected CSPM (xCSPM) accounting for game length
reg_kp = LinearRegression()
X_kp = mid_laners[['gamelength', 'champ_base_kp']]
reg_kp.fit(X_kp, mid_laners['killparticipation'])
mid_laners['xKP'] = reg_kp.predict(X_kp)

reg_cspm = LinearRegression()
X_cspm = mid_laners[['gamelength', 'champ_base_cspm']]
reg_cspm.fit(X_cspm, mid_laners['cspm'])
mid_laners['xCSPM'] = reg_cspm.predict(X_cspm)

# Calculate execution relative to dynamic baselines
mid_laners['KP_Fulfillment'] = mid_laners['killparticipation'] / mid_laners['xKP']
mid_laners['CS_Fulfillment'] = mid_laners['cspm'] / mid_laners['xCSPM']

# Take MAX to reward grouping OR sidelaning, cap at 1.0
mid_laners['Macro_Execution_Weight'] = mid_laners[['KP_Fulfillment', 'CS_Fulfillment']].max(axis=1).clip(upper=1.0)

# Final Raw Shotcalling calculation (Weighted by execution)
mid_laners['Raw_Shotcalling'] = mid_laners['team_OPM_residual'] * mid_laners['Macro_Execution_Weight']

# Load the mathematically calculated Strength of Competition multipliers
try:
    weights_df = pd.read_csv('dynamic_league_weights.csv')
    weights_df = weights_df.rename(columns={'domestic_league': 'league', 'Dynamic_Weight': 'league_weight'})
    mid_laners = pd.merge(mid_laners, weights_df, on='league', how='left')
except FileNotFoundError:
    print("Warning: dynamic_league_weights.csv not found. Defaulting to 0.7.")
    mid_laners['league_weight'] = 0.7

mid_laners['league_weight'] = mid_laners['league_weight'].fillna(0.7)

# Apply the Amateur/Promotion 50% Penalty
is_promo = mid_laners['split'].str.contains('Promotion|Relegation|Qualifier', case=False, na=False)
mid_laners.loc[is_promo, 'league_weight'] *= 0.50

# Apply the dynamically adjusted weight to the final delta
mid_laners['Shotcalling_Delta'] = mid_laners['Raw_Shotcalling'] * mid_laners['league_weight']

# 7. Output Results
mid_laners[['gameid', 'playername', 'Shotcalling_Delta']].to_csv('macro_results.csv', index=False)
print("\n[SUCCESS] Exported 'macro_results.csv' with Global Regressions and Dynamic Weights applied.") 