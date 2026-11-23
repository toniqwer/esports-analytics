import pandas as pd

# 1. Load the two timelines
print("Loading historical and current evaluations...")
try:
    df_25 = pd.read_csv('2025_ERL_Evaluations.csv')
    df_26 = pd.read_csv('2026_LEC_Evaluations.csv')
except FileNotFoundError as e:
    print(f"Error: {e.filename} not found. Ensure you have run the master pipeline for both years and renamed the outputs.")
    exit()

# 2. Define the target cohort
cohort = ['FIESTA', 'LIDER', 'Nemesis', 'Serin', 'SlowQ']

# 3. Filter and prefix the dataframes
df_25_cohort = df_25[df_25['playername'].isin(cohort)].copy()
df_25_cohort.columns = [f"25_{col}" if col != 'playername' else col for col in df_25_cohort.columns]

df_26_cohort = df_26[df_26['playername'].isin(cohort)].copy()
df_26_cohort.columns = [f"26_{col}" if col != 'playername' else col for col in df_26_cohort.columns]

# 4. Merge timelines
backtest_df = pd.merge(df_25_cohort, df_26_cohort, on='playername', how='inner')

# 5. Calculate the Tier 1 Translation (Delta)
backtest_df['Laning_Translation'] = backtest_df['26_Z_Laning_Smoothed'] - backtest_df['25_Z_Laning_Smoothed']
backtest_df['Efficiency_Translation'] = backtest_df['26_Z_Efficiency_Smoothed'] - backtest_df['25_Z_Efficiency_Smoothed']
backtest_df['Macro_Translation'] = backtest_df['26_Z_Macro_Smoothed'] - backtest_df['25_Z_Macro_Smoothed']
backtest_df['Composite_Translation'] = backtest_df['26_Holistic_Impact_Score'] - backtest_df['25_Holistic_Impact_Score']

# 6. Print the Results
print("\n=======================================================")
print("  PREDICTIVE VALIDITY: 2025 ERL -> 2026 LEC TRANSLATION ")
print("=======================================================\n")

for i, row in backtest_df.iterrows():
    print(f"Player: {row['playername']}")
    print(f"  Composite: {row['25_Holistic_Impact_Score']:>+5.2f} -> {row['26_Holistic_Impact_Score']:>+5.2f} (Delta: {row['Composite_Translation']:>+5.2f})")
    print(f"  Laning:    {row['25_Z_Laning_Smoothed']:>+5.2f} -> {row['26_Z_Laning_Smoothed']:>+5.2f} (Delta: {row['Laning_Translation']:>+5.2f})")
    print(f"  Efficiency:{row['25_Z_Efficiency_Smoothed']:>+5.2f} -> {row['26_Z_Efficiency_Smoothed']:>+5.2f} (Delta: {row['Efficiency_Translation']:>+5.2f})")
    print(f"  Macro:     {row['25_Z_Macro_Smoothed']:>+5.2f} -> {row['26_Z_Macro_Smoothed']:>+5.2f} (Delta: {row['Macro_Translation']:>+5.2f})")
    print("-" * 55)