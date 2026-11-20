import pandas as pd
import numpy as np

print("Loading isolated metric datasets...")

# 1. Load the per-game results from your previous scripts
df_eff = pd.read_csv('efficiency_results.csv')
df_macro = pd.read_csv('macro_results.csv')
df_lane = pd.read_csv('early_laning_rapm.csv') 
df_surv = pd.read_csv('survivability_results.csv')

# 2. Merge the per-game dataframes on GameID and PlayerName
df_master = pd.merge(df_eff, df_macro, on=['gameid', 'playername'], how='inner')
df_master = pd.merge(df_master, df_lane, on=['gameid', 'playername'], how='inner')
df_master = pd.merge(df_master, df_surv, on=['gameid', 'playername'], how='inner')

# 3. Aggregate to the Player Level
player_eval = df_master.groupby('playername').agg(
    Games=('gameid', 'count'),
    Avg_Efficiency_Delta=('True_Efficiency_Delta', 'mean'),
    Avg_Macro_Delta=('Shotcalling_Delta', 'mean'),
    Avg_Laning_Score=('Laning_PC1', 'mean'),
    Avg_Survivability_Delta=('True_Survivability_Delta', 'mean')
).reset_index()

# Filter out small sample sizes to prevent variance from ruining the Z-scores
player_eval = player_eval[player_eval['Games'] >= 10].copy()

df_setup = pd.read_csv('setup_difficulty_results.csv')
player_eval = pd.merge(player_eval, df_setup, on='playername', how='inner')

# Merge Performance-Adjusted Champion Pool Entropy
df_pool = pd.read_csv('champion_pool_results.csv')
player_eval = pd.merge(player_eval, df_pool, on='playername', how='left')

# 4. Standardize the Metrics using Robust Scaling (Fixing Outlier Distortion)
def calculate_robust_z(series):
    median = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)
    
    robust_std = iqr / 1.349 
    
    if robust_std == 0:
        return series - median
        
    return (series - median) / robust_std

player_eval['Z_Efficiency'] = calculate_robust_z(player_eval['Avg_Efficiency_Delta'])
player_eval['Z_Macro'] = calculate_robust_z(player_eval['Avg_Macro_Delta'])
player_eval['Z_Laning'] = calculate_robust_z(player_eval['Avg_Laning_Score'])
player_eval['Z_Survivability'] = calculate_robust_z(player_eval['Avg_Survivability_Delta'])

# 5. Apply Bayesian Shrinkage to penalize small sample sizes
C = 18 
player_eval['Shrinkage_Factor'] = player_eval['Games'] / (player_eval['Games'] + C)

player_eval['Z_Efficiency_Smoothed'] = player_eval['Z_Efficiency'] * player_eval['Shrinkage_Factor']
player_eval['Z_Macro_Smoothed'] = player_eval['Z_Macro'] * player_eval['Shrinkage_Factor']
player_eval['Z_Laning_Smoothed'] = player_eval['Z_Laning'] * player_eval['Shrinkage_Factor']
player_eval['Z_Survivability_Smoothed'] = player_eval['Z_Survivability'] * player_eval['Shrinkage_Factor']

# 6. Calculate the Holistic Impact Score (Using the Smoothed Variables)
w_lane = 0.25
w_eff = 0.25
w_macro = 0.25
w_surv = 0.25

player_eval['Holistic_Impact_Score'] = (
    (player_eval['Z_Laning_Smoothed'] * w_lane) + 
    (player_eval['Z_Efficiency_Smoothed'] * w_eff) + 
    (player_eval['Z_Macro_Smoothed'] * w_macro) +
    (player_eval['Z_Survivability_Smoothed'] * w_surv)
)

# Sort by the final composite score
player_eval = player_eval.sort_values(by='Holistic_Impact_Score', ascending=False)

# 7. Export the Final Master CSV for your Thesis
output_filename = 'Final_Mid_Laner_Evaluations.csv'
# Sort by the final composite score
player_eval = player_eval.sort_values(by='Holistic_Impact_Score', ascending=False)
player_eval.to_csv(output_filename, index=False)

print("\n--- Final Master Evaluation Pipeline ---")
print(f"Successfully evaluated {len(player_eval)} ERL Mid Laners (Min 10 Games).")
print(f"Master dataset exported to: {output_filename}\n")

print("Top 10 Mid Laners by Holistic Impact Score:")
for i, row in player_eval.head(10).iterrows():
    print(f"{row['playername']:<15} | Composite Z-Score: {row['Holistic_Impact_Score']:>+5.2f} "
          f"(Lane: {row['Z_Laning_Smoothed']:>+4.2f}, Eff: {row['Z_Efficiency_Smoothed']:>+4.2f}, "
          f"Macro: {row['Z_Macro_Smoothed']:>+4.2f}, Surv: {row['Z_Survivability_Smoothed']:>+4.2f})")