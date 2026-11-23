import pandas as pd

# 1. Load both datasets
file_2025 = '2025_LoL_esports_match_data_from_OraclesElixir.csv' 
file_2026 = '2026_LoL_esports_match_data_from_OraclesElixir.csv'

print("Loading 2025 and 2026 datasets...")
df_25 = pd.read_csv(file_2025, low_memory=False)
df_26 = pd.read_csv(file_2026, low_memory=False)

# 2. Define the ERL leagues
erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']

# 3. Filter for Mid Laners
mids_25 = df_25[df_25['position'] == 'mid'].copy()
mids_26 = df_26[df_26['position'] == 'mid'].copy()

# 4. Create a Set of 2025 ERL Mid Laners
# We filter to only include players who played in an ERL in 2025
erl_2025_players = set(mids_25[mids_25['league'].isin(erl_leagues)]['playername'].dropna().unique())

# 5. Create a Set of 2026 LEC Mid Laners
lec_2026_players = set(mids_26[mids_26['league'] == 'LEC']['playername'].dropna().unique())

# 6. Find the Intersection (Players in BOTH sets)
promoted_rookies = erl_2025_players.intersection(lec_2026_players)

# 7. Output the Results
print(f"\nFound {len(promoted_rookies)} players who played in ERLs in 2025 and LEC in 2026:")
print("-" * 40)
for player in sorted(promoted_rookies):
    
    # Optional: Find exactly which ERL they played in during 2025
    former_teams = mids_25[(mids_25['playername'] == player) & (mids_25['league'].isin(erl_leagues))]
    leagues_played = ", ".join(former_teams['league'].unique())
    
    print(f"{player:<15} | 2025 Leagues: {leagues_played}")
print("-" * 40)