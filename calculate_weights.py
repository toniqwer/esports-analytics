import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# 1. Load Data
csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Loading ERL dataset to calculate mathematically optimal weights...")
df = pd.read_csv(csv_file, low_memory=False)

# 2. Feature Engineering (Dynamic TGD15)
team_gd15 = df[df['position'] != 'team'].groupby(['gameid', 'teamname'])['golddiffat15'].sum().reset_index()
team_gd15 = team_gd15.rename(columns={'golddiffat15': 'TGD15'})

mid_laners = df[df['position'] == 'mid'].copy()
mid_laners = pd.merge(mid_laners, team_gd15, on=['gameid', 'teamname'], how='left')

# 3. Filter to ERLs and Drop NaNs
erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']
mid_laners = mid_laners[mid_laners['league'].isin(erl_leagues)].copy()

features = ['golddiffat15', 'xpdiffat15', 'csdiffat15', 'assistsat15', 'TGD15']
mid_laners = mid_laners.dropna(subset=features + ['result'])

# 4. Define Target and Standardize Features
X = mid_laners[features]
y = mid_laners['result']  # 1 for Win, 0 for Loss

# Standardization is critical here so a +10 CS diff isn't unfairly weighed against a +500 Gold diff
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Fit the Logistic Regression Model
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_scaled, y)

# 6. Extract, Normalize, and Format Coefficients
coefficients = log_reg.coef_[0]
weight_percentages = (abs(coefficients) / sum(abs(coefficients))) * 100

print("\n--- Thesis Methodology: Weight Distribution Proof ---")
print(f"Model Accuracy Predicting Game Outcomes: {log_reg.score(X_scaled, y) * 100:.1f}%\n")
print("Mathematically Optimal Weights for Composite Score:")
for feature, weight in zip(features, weight_percentages):
    formatted_name = feature.replace('diffat15', ' Diff').replace('assistsat15', 'Assists').replace('TGD15', 'Team Gold Diff')
    print(f"{formatted_name.upper()}: {weight:.1f}%")