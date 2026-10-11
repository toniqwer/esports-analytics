import pandas as pd

# 1. Load the dataset
csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Calculating dynamic Strength of Competition weights based on EMEA Masters results...")
df = pd.read_csv(csv_file, low_memory=False)

# 2. Isolate Team-Level Rows
teams_all = df[df['position'] == 'team'].copy()

# 3. Map Every Team to their "Home" League
# We find all games NOT played in EM, and find the most common league for each team
domestic_games = teams_all[teams_all['league'] != 'EM'].copy()
team_league_map = domestic_games.groupby('teamname')['league'].agg(
    lambda x: x.mode()[0] if not x.empty else 'Unknown'
).reset_index()
team_league_map = team_league_map.rename(columns={'league': 'domestic_league'})

# 4. Filter to ONLY EMEA Masters (EM) Games
em_games = teams_all[teams_all['league'] == 'EM'].copy()
em_games = pd.merge(em_games, team_league_map, on='teamname', how='inner')

# 5. Calculate the Win Rate of Each Domestic League at EM
league_strength = em_games.groupby('domestic_league').agg(
    EM_Games_Played=('gameid', 'count'),
    EM_Wins=('result', 'sum')
).reset_index()

league_strength['EM_Win_Rate'] = league_strength['EM_Wins'] / league_strength['EM_Games_Played']

# 6. Normalize into a High-Impact Multiplier
global_avg_wr = league_strength['EM_Win_Rate'].mean()

# We drop the floor to 0.40 and double the variance multiplier to 0.60.
# A mathematically average league will still score 1.0. 
# Elite leagues (LFL) will soar to ~1.4+, while bottom leagues will plunge to ~0.6.
league_strength['Dynamic_Weight'] = 0.40 + ((league_strength['EM_Win_Rate'] / global_avg_wr) * 0.60)

# Hardcode EM itself to the highest multiplier since it is the premier tournament
em_row = pd.DataFrame([{'domestic_league': 'EM', 'EM_Games_Played': 0, 'EM_Wins': 0, 'EM_Win_Rate': 1.0, 'Dynamic_Weight': 1.6}])
league_strength = pd.concat([league_strength, em_row], ignore_index=True)

# Export the dynamic weights to be ingested by your other models
league_strength[['domestic_league', 'Dynamic_Weight']].to_csv('dynamic_league_weights.csv', index=False)

print("\n--- Calculated League Strength Multipliers ---")
league_strength = league_strength.sort_values(by='Dynamic_Weight', ascending=False)
for i, row in league_strength.iterrows():
    print(f"{row['domestic_league']:<5} | Win Rate at EM: {row['EM_Win_Rate']*100:>5.1f}% | Multiplier: {row['Dynamic_Weight']:.3f}")