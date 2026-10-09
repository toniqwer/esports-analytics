import pandas as pd

# 1. Load the dataset
csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Loading dataset and calculating all baselines... (This takes a few seconds)")
df = pd.read_csv(csv_file, low_memory=False)

# 2. Isolate mid laners and create matchups
mid_laners = df[df['position'] == 'mid']
matchups = pd.merge(mid_laners, mid_laners, on='gameid', suffixes=('_A', '_B'))
matchups = matchups[matchups['participantid_A'] != matchups['participantid_B']]

# 3. Group by every possible champion pairing
all_baselines = matchups.groupby(['champion_A', 'champion_B']).agg(
    games=('gameid', 'count'),
    GD15=('golddiffat15_A', 'mean'),
    CSD15=('csdiffat15_A', 'mean'),
    XPD15=('xpdiffat15_A', 'mean')
).reset_index()

# 4. Filter for minimum games 
# Lowered to 10 here so slightly more niche matchups appear in your searches
min_games = 10
reliable_baselines = all_baselines[all_baselines['games'] >= min_games]

print("\n--- Database Ready! ---")

# 5. Interactive Search Loop
while True:
    # Ask for input and convert it to lowercase to prevent capitalization errors
    search_query = input("\nEnter a mid lane champion to see their matchups (or type 'exit' to quit): ").strip().lower()
    
    if search_query in ['exit', 'quit']:
        print("Exiting search tool. Happy analyzing!")
        break
        
    # Case-insensitive search on champion_A
    champ_data = reliable_baselines[reliable_baselines['champion_A'].str.lower() == search_query]
    
    if champ_data.empty:
        print(f"No reliable data found for '{search_query}'. (Check spelling, or they haven't played {min_games}+ games).")
    else:
        # Sort by GD15 so the champion's most dominant matchups are at the top
        champ_data_sorted = champ_data.sort_values(by='GD15', ascending=False)
        
        # Formatting to only show the opponent and the core stats
        display_data = champ_data_sorted[['champion_B', 'games', 'GD15', 'CSD15', 'XPD15']].rename(columns={'champion_B': 'Opponent'})
        
        # Grab the proper capitalized name from the dataframe for the header
        proper_name = champ_data['champion_A'].iloc[0]
        print(f"\n--- {proper_name} Matchups (Min {min_games} Pro Games) ---")
        print(display_data.to_string(index=False, float_format="%.1f"))