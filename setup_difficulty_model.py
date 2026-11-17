import pandas as pd

csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Generating Setup Difficulty (Matchup Volatility) Model...")
df = pd.read_csv(csv_file, low_memory=False)

# 1. Filter for Mid Laners and valid leagues
erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']
mids = df[(df['position'] == 'mid') & (df['league'].isin(erl_leagues))].copy()
mids = mids.dropna(subset=['gameid', 'teamname', 'playername', 'champion', 'golddiffat15'])

# 2. Map the Opponent's Champion for every game
# Create a mirrored dataframe to easily merge opponents based on gameid
matchups = mids[['gameid', 'teamname', 'champion']].copy()
matchups = matchups.rename(columns={'teamname': 'opp_teamname', 'champion': 'opp_champion'})

merged = pd.merge(mids, matchups, on='gameid')
merged = merged[merged['teamname'] != merged['opp_teamname']].copy()

# 3. Calculate Historical Matchup Baselines
# Calculates the pure gold difference at 15 for every unique matchup (e.g. Ahri vs Sylas)
matchup_stats = merged.groupby(['champion', 'opp_champion']).agg(
    matchup_games=('golddiffat15', 'count'),
    raw_matchup_gd15=('golddiffat15', 'mean')
).reset_index()

# 4. Apply Bayesian Shrinkage to low-sample Matchups
# If a matchup has only been played 2 times, we pull the expected gold difference heavily toward 0.
C_matchup = 5 
matchup_stats['expected_matchup_gd15'] = (matchup_stats['matchup_games'] * matchup_stats['raw_matchup_gd15']) / (matchup_stats['matchup_games'] + C_matchup)

# 5. Calculate each Player's Draft Ecosystem
merged = pd.merge(merged, matchup_stats[['champion', 'opp_champion', 'expected_matchup_gd15']], on=['champion', 'opp_champion'], how='left')

player_setup = merged.groupby('playername').agg(
    games=('gameid', 'count'),
    avg_expected_gd15=('expected_matchup_gd15', 'mean')
).reset_index()

# Filter to min 10 games to match the master pipeline
player_setup = player_setup[player_setup['games'] >= 10].copy()

# 6. Map to the X-Axis Logic (Difficult vs Favourable)
# If avg_expected_gd15 is +200, they drafted highly favorable, winning matchups.
# To match the reference chart (Positive X = Difficult, Negative X = Favorable), we invert it.
player_setup['Setup_Difficulty'] = player_setup['avg_expected_gd15'] * -1

# Standardize to Z-Scores for plotting
player_setup['Z_Setup_Difficulty'] = (player_setup['Setup_Difficulty'] - player_setup['Setup_Difficulty'].mean()) / player_setup['Setup_Difficulty'].std()

# 7. Export Results
output_cols = ['playername', 'avg_expected_gd15', 'Z_Setup_Difficulty']
player_setup[output_cols].to_csv('setup_difficulty_results.csv', index=False)

print("[SUCCESS] Exported 'setup_difficulty_results.csv'.")
print("\nTop 5 Most Difficult Average Setups (Constantly drafted into losing matchups):")
difficult_players = player_setup.sort_values('Z_Setup_Difficulty', ascending=False).head(5)
for i, row in difficult_players.iterrows():
    print(f"{row['playername']:<15} | Expected GD15: {row['avg_expected_gd15']:>+6.1f} gold")