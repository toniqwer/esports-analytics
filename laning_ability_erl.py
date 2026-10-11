import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import MultiLabelBinarizer

# 1. Parse Command Line Arguments
parser = argparse.ArgumentParser(description="Full Draft RAPM Graph Generator with Role-Specific Champions")
parser.add_argument('--league', type=str, default='ALL', help="Specify a league to isolate. Default is ALL.")
args = parser.parse_args()
target_league = args.league.upper()

# 2. Load Data & Clean
csv_file = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
print(f"Building Pure 1v1 Draft Matrix and fitting RAPM for: {target_league}...")
df = pd.read_csv(csv_file, low_memory=False)

valid_positions = ['top', 'jng', 'mid', 'bot', 'sup']
df_players = df[df['position'].isin(valid_positions)].copy()
df_players['champ_role'] = df_players['champion'] + '_' + df_players['position']

# 3. Feature Engineering: Role-Specific Draft Compositions
team_comps = df_players.groupby(['gameid', 'teamname'])['champ_role'].apply(list).reset_index()
team_comps = team_comps.rename(columns={'champ_role': 'ally_champs'})

# Isolate mid laners and attach the draft vectors
mid_laners = df_players[df_players['position'] == 'mid'].copy()
mid_laners = pd.merge(mid_laners, team_comps, on=['gameid', 'teamname'], how='left')

matchups = pd.merge(mid_laners, mid_laners, on='gameid', suffixes=('', '_opp'))
matchups = matchups[matchups['participantid'] != matchups['participantid_opp']]
matchups = matchups.rename(columns={'ally_champs_opp': 'enemy_champs'})

# PURIFIED DROPNA: We now drop rows missing strictly the 1v1 laning stats
matchups = matchups.dropna(subset=['golddiffat15', 'xpdiffat15', 'csdiffat15', 'split'])

# 4. Filter to ERLs + EMEA Masters
erl_leagues = ['AL', 'EBL', 'ROL', 'HLL', 'HM', 'LFL', 'LIT', 'LPLOL', 'LES', 'NLC', 'PRM', 'RL', 'TCL', 'EM']
erl_matchups = matchups[matchups['league'].isin(erl_leagues)].copy()

# 5. Build the Target Variable using Pure Isolated Laning Metrics
metrics = ['golddiffat15', 'xpdiffat15', 'csdiffat15']
for col in metrics:
    erl_matchups[f'Z_{col}'] = (erl_matchups[col] - erl_matchups[col].mean()) / erl_matchups[col].std()

# PURIFIED TARGET WEIGHTING: Equal weighting for the pure 1v1 composite 
y = (
    (erl_matchups['Z_golddiffat15'] * 0.3333) + 
    (erl_matchups['Z_xpdiffat15'] * 0.3333) + 
    (erl_matchups['Z_csdiffat15'] * 0.3333)
)

# 6. Construct the RAPM Design Matrix (X)
players = pd.get_dummies(erl_matchups['playername'], dtype=int)
opponents = pd.get_dummies(erl_matchups['playername_opp'], dtype=int)
all_players = sorted(list(set(players.columns).union(set(opponents.columns))))

players = players.reindex(columns=all_players, fill_value=0).astype(int)
opponents = opponents.reindex(columns=all_players, fill_value=0).astype(int)
player_matrix = players - opponents

all_champ_roles = sorted(df_players['champ_role'].dropna().unique())
mlb = MultiLabelBinarizer(classes=all_champ_roles)
ally_matrix = pd.DataFrame(mlb.fit_transform(erl_matchups['ally_champs']), columns=all_champ_roles, index=erl_matchups.index)
enemy_matrix = pd.DataFrame(mlb.transform(erl_matchups['enemy_champs']), columns=all_champ_roles, index=erl_matchups.index)
champ_matrix = ally_matrix - enemy_matrix

league_matrix = pd.get_dummies(erl_matchups['league'], prefix='Lg', dtype=int)
side_matrix = erl_matchups['side'].apply(lambda x: 1 if x == 'Blue' else -1).to_frame(name='side_bias')
pick_matrix = erl_matchups['firstPick'].apply(lambda x: 1 if x in [1, 1.0, True, '1', 'True'] else -1).to_frame(name='firstPick_bias')

X = pd.concat([player_matrix, champ_matrix, league_matrix, side_matrix, pick_matrix], axis=1)

# 7. Fit Regularized Model using Cross-Validation
alphas_to_test = [0.1, 1.0, 5.0, 10.0, 15.0, 25.0, 50.0, 100.0]
ridge_model = RidgeCV(alphas=alphas_to_test, cv=5)
ridge_model.fit(X, y)

optimal_alpha = ridge_model.alpha_
player_coefficients = ridge_model.coef_[:len(all_players)]
champ_coefficients = ridge_model.coef_[len(all_players):len(all_players) + len(all_champ_roles)]

blue_side_value = ridge_model.coef_[-2]
first_pick_value = ridge_model.coef_[-1]

print(f"\n--- Model Tuning & Bias Extraction ---")
print(f"Optimal Alpha penalty selected by 5-Fold CV: {optimal_alpha}")
print(f"Mathematical Value of Playing on Blue Side: {blue_side_value:.4f} Z-Score Points")
print(f"Mathematical Value of First Pick Priority: {first_pick_value:.4f} Z-Score Points\n")

rapm_df = pd.DataFrame({'playername': all_players, 'RAPM_Composite': player_coefficients})

# 8. Calculate Draft Difficulty via Matrix Multiplication
erl_matchups['Draft_Advantage'] = champ_matrix.dot(champ_coefficients)
erl_matchups['Draft_Difficulty'] = -erl_matchups['Draft_Advantage']
erl_matchups['Z_Draft_Difficulty'] = (erl_matchups['Draft_Difficulty'] - erl_matchups['Draft_Difficulty'].mean()) / erl_matchups['Draft_Difficulty'].std()

# 9. Aggregate for Visualization
player_data = erl_matchups.groupby('playername').agg(
    Games=('gameid', 'count'),
    Difficulty=('Z_Draft_Difficulty', 'mean'),
    Leagues=('league', lambda x: list(x.unique()))
).reset_index()

final_board = pd.merge(rapm_df, player_data, on='playername')
final_board = final_board[final_board['Games'] >= 12]

if target_league != 'ALL':
    final_board = final_board[final_board['Leagues'].apply(lambda leagues: target_league in leagues)]
    if final_board.empty:
        print(f"\nError: No valid players found for '{target_league}'. Check the acronym.")
        exit()

# 10. Graph Formatting
p75 = final_board['RAPM_Composite'].quantile(0.75)
p25 = final_board['RAPM_Composite'].quantile(0.25)
final_board['Color'] = final_board['RAPM_Composite'].apply(lambda s: '#73C78B' if s >= p75 else ('#D85444' if s <= p25 else '#F1BA52'))

fig, ax = plt.subplots(figsize=(15, 9), facecolor='#F3F3F4')
ax.set_facecolor('#F3F3F4')
ax.scatter(final_board['RAPM_Composite'], final_board['Difficulty'], c=final_board['Color'], s=110, edgecolors='black', linewidths=1.2, zorder=3)

try:
    from adjustText import adjust_text
    texts = [ax.text(row['RAPM_Composite'], row['Difficulty'], row['playername'], fontsize=9, fontweight='semibold', color='#222222') for _, row in final_board.iterrows()]
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))
except ImportError:
    for _, row in final_board.iterrows():
        ax.annotate(row['playername'], (row['RAPM_Composite'], row['Difficulty']), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9, fontweight='semibold', color='#222222')

ax.axhline(0, color='gray', linestyle='--', linewidth=1.2, zorder=1)
ax.axvline(0, color='gray', linestyle='--', linewidth=1.2, zorder=1)
ax.grid(color='lightgray', linestyle='-', linewidth=0.5, zorder=0)

x_range = max(final_board['RAPM_Composite'].max() - final_board['RAPM_Composite'].min(), 1)
y_range = max(final_board['Difficulty'].max() - final_board['Difficulty'].min(), 1)
ax.set_xlim(final_board['RAPM_Composite'].min() - (x_range * 0.15), final_board['RAPM_Composite'].max() + (x_range * 0.15))
ax.set_ylim(final_board['Difficulty'].min() - (y_range * 0.18), final_board['Difficulty'].max() + (y_range * 0.18))

ax.set_title(f'Mid Lane Pure 1v1 Draft RAPM: {target_league}', fontsize=16, fontweight='bold', pad=25)
ax.set_xlabel('Pure 1v1 Execution (Player Skill Isolated From Draft)', fontsize=13, fontweight='bold', color='#8B5A2B', labelpad=12)
ax.set_ylabel('Role-Specific Draft Difficulty (Z-Score)', fontsize=13, fontweight='bold', color='#8B5A2B', labelpad=12)

ax.text(0.01, 1.02, "WEAK LANE / TOUGH DRAFT", transform=ax.transAxes, fontsize=10, fontweight='bold', color='#555555', ha='left', va='bottom')
ax.text(0.99, 1.02, "STRONG LANE / TOUGH DRAFT", transform=ax.transAxes, fontsize=10, fontweight='bold', color='#555555', ha='right', va='bottom')
ax.text(0.01, -0.07, "WEAK LANE / EASY DRAFT", transform=ax.transAxes, fontsize=10, fontweight='bold', color='#555555', ha='left', va='top')
ax.text(0.99, -0.07, "STRONG LANE / EASY DRAFT", transform=ax.transAxes, fontsize=10, fontweight='bold', color='#555555', ha='right', va='top')

plt.tight_layout()
output_filename = f'erl_role_encoded_rapm_{target_league}.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"Graph regenerated and saved to: {output_filename}")

# 11. EXPORT FOR MASTER PIPELINE
print("\n--- Generating Master Pipeline Export ---")
export_df = pd.merge(erl_matchups[['gameid', 'playername', 'league', 'split']], rapm_df, on='playername', how='inner')

try:
    weights_df = pd.read_csv('dynamic_league_weights.csv')
    weights_df = weights_df.rename(columns={'domestic_league': 'league', 'Dynamic_Weight': 'league_weight'})
    export_df = pd.merge(export_df, weights_df, on='league', how='left')
except FileNotFoundError:
    export_df['league_weight'] = 0.7

export_df['league_weight'] = export_df['league_weight'].fillna(0.7)
is_promo = export_df['split'].str.contains('Promotion|Relegation|Qualifier', case=False, na=False)
export_df.loc[is_promo, 'league_weight'] *= 0.50

export_df['Laning_PC1'] = export_df['RAPM_Composite'] * export_df['league_weight']
export_df[['gameid', 'playername', 'Laning_PC1']].to_csv('early_laning_rapm.csv', index=False)
print("[SUCCESS] Exported 'early_laning_rapm.csv' (Game-Level RAPM with Dynamic Weights applied).\n")