import pandas as pd
import numpy as np

print("=======================================================")
print("      PIPELINE VALIDATION & RELIABILITY TESTS          ")
print("=======================================================\n")

# ==========================================
# TEST 1: PILLAR INDEPENDENCE (Multicollinearity)
# ==========================================
print("--- TEST 1: Pearson Correlation Matrix (Pillar Independence) ---")
try:
    df_eval = pd.read_csv('Final_Mid_Laner_Evaluations.csv')
    
    pillars = ['Z_Laning_Smoothed', 'Z_Efficiency_Smoothed', 'Z_Macro_Smoothed', 'Z_Survivability_Smoothed']
    
    # Calculate the Pearson correlation matrix
    corr_matrix = df_eval[pillars].corr(method='pearson')
    
    # Rename columns and indices for cleaner output
    clean_names = ['Laning', 'Efficiency', 'Macro', 'Survivability']
    corr_matrix.columns = clean_names
    corr_matrix.index = clean_names
    
    print("Ideal Result: Values should be relatively low (e.g., between -0.3 and +0.5).")
    print("If a value is > 0.80, those two pillars are measuring the same thing.\n")
    print(corr_matrix.round(3))
    print("\n")
    
except FileNotFoundError:
    print("[ERROR] 'Final_Mid_Laner_Evaluations.csv' not found. Run the master pipeline first.\n")


# ==========================================
# TEST 2: INTRA-SPLIT RELIABILITY (Split-Half Test)
# ==========================================
print("--- TEST 2: Split-Half Reliability (Spearman-Brown Adjusted) ---")
print("Loading per-game data to split seasons in half...")

try:
    df_eff = pd.read_csv('efficiency_results.csv')
    df_macro = pd.read_csv('macro_results.csv')
    df_lane = pd.read_csv('early_laning_rapm.csv') 
    df_surv = pd.read_csv('survivability_results.csv')

    # Merge into a master per-game dataset
    df_master = pd.merge(df_eff, df_macro, on=['gameid', 'playername'], how='inner')
    df_master = pd.merge(df_master, df_lane, on=['gameid', 'playername'], how='inner')
    df_master = pd.merge(df_master, df_surv, on=['gameid', 'playername'], how='inner')

    # Sort chronologically by gameid and assign a game number to each player's season
    df_master = df_master.sort_values(by=['playername', 'gameid'])
    df_master['game_num'] = df_master.groupby('playername').cumcount() + 1

    # Split into Half A (Odd games) and Half B (Even games)
    half_a = df_master[df_master['game_num'] % 2 != 0].copy()
    half_b = df_master[df_master['game_num'] % 2 == 0].copy()

    # Define the raw metric columns
    metrics = {
        'Laning_PC1': 'Laning',
        'True_Efficiency_Delta': 'Efficiency',
        'Shotcalling_Delta': 'Macro',
        'True_Survivability_Delta': 'Survivability'
    }

    # Aggregate means for Half A
    agg_a = half_a.groupby('playername')[list(metrics.keys())].mean().reset_index()
    agg_a['games_a'] = half_a.groupby('playername')['gameid'].count().values

    # Aggregate means for Half B
    agg_b = half_b.groupby('playername')[list(metrics.keys())].mean().reset_index()
    agg_b['games_b'] = half_b.groupby('playername')['gameid'].count().values

    # Merge halves and filter to players with at least 5 games in BOTH halves (min 10 total)
    split_test = pd.merge(agg_a, agg_b, on='playername', suffixes=('_A', '_B'))
    split_test = split_test[(split_test['games_a'] >= 5) & (split_test['games_b'] >= 5)]

    print(f"Testing reliability across {len(split_test)} qualifying ERL players...\n")
    print(f"{'Pillar':<15} | {'Raw Pearson (r)':<15} | {'Spearman-Brown (rsb)':<20}")
    print("-" * 55)

    for raw_col, clean_name in metrics.items():
        col_a = f"{raw_col}_A"
        col_b = f"{raw_col}_B"
        
        # Calculate raw Pearson correlation between Half A and Half B
        r = split_test[col_a].corr(split_test[col_b])
        
        # Apply the Spearman-Brown prediction formula to estimate full-season reliability
        r_sb = (2 * r) / (1 + r)
        
        print(f"{clean_name:<15} | {r:>15.3f} | {r_sb:>20.3f}")

except FileNotFoundError:
    print("[ERROR] Could not find one of the per-game CSV files.")

print("\n=======================================================")