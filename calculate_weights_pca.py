import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Load Data
csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print("Loading ERL match data for Principal Component Analysis...")
df = pd.read_csv(csv_file, low_memory=False)

# 2. Feature Engineering: Total Team Gold & External Team Gold
# Calculate total team gold difference at 15
team_gd15 = df[df['position'] != 'team'].groupby(['gameid', 'teamname'])['golddiffat15'].sum().reset_index()
team_gd15 = team_gd15.rename(columns={'golddiffat15': 'TGD15'})

# Filter mid laners and merge team data
mid_laners = df[df['position'] == 'mid'].copy()
mid_laners = pd.merge(mid_laners, team_gd15, on=['gameid', 'teamname'], how='left')

# Isolate the remaining 4 teammates' gold lead (removes self-correlation with mid GD15)
mid_laners['External_TGD15'] = mid_laners['TGD15'] - mid_laners['golddiffat15']

# 3. Filter by ERL Competitions
erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']
mid_laners = mid_laners[mid_laners['league'].isin(erl_leagues)].copy()

features = ['golddiffat15', 'xpdiffat15', 'csdiffat15', 'assistsat15', 'External_TGD15']
mid_laners = mid_laners.dropna(subset=features)

# 4. Standardize Features (Z-Score)
X = mid_laners[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Execute Principal Component Analysis
pca = PCA(n_components=len(features))
pca.fit(X_scaled)

# 6. Extract PC1 (Overall Early Performance) & PC2 (Playstyle Trade-off)
explained_variance = pca.explained_variance_ratio_ * 100

# PCA direction is arbitrary in sign; orient PC1 so higher GD15 is positive
pc1_loadings = pca.components_[0]
if pc1_loadings[features.index('golddiffat15')] < 0:
    pc1_loadings = -pc1_loadings

pc2_loadings = pca.components_[1]
if pc2_loadings[features.index('csdiffat15')] < 0:
    pc2_loadings = -pc2_loadings

# Derive composite weights from PC1 eigenvector loadings
pc1_weights = (np.abs(pc1_loadings) / np.sum(np.abs(pc1_loadings))) * 100

# 7. Print Thesis Methodological Results
print("\n--- Principal Component Analysis Results ---")
print(f"Total Mid-Lane Matches Analyzed: {len(mid_laners)}")
print(f"Variance Explained by PC1 (Latent Performance): {explained_variance[0]:.2f}%")
print(f"Variance Explained by PC2 (Playstyle Archetype):  {explained_variance[1]:.2f}%\n")

labels = ['Gold Diff (GD15)', 'XP Diff (XPD15)', 'CS Diff (CSD15)', 'Assists (AST15)', 'Teammate Gold (Ext_TGD15)']

print(f"{'Feature':<28} | {'PC1 Loading':<12} | {'Optimal Weight (%)':<18} | {'PC2 Loading':<12}")
print("-" * 78)
for label, load1, weight, load2 in zip(labels, pc1_loadings, pc1_weights, pc2_loadings):
    print(f"{label:<28} | {load1:<12.4f} | {weight:<18.2f} | {load2:<12.4f}")