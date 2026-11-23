import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text

# 1. Load the Final Master Dataset
print("Loading master dataset for archetype visualization...")
try:
    df = pd.read_csv('Final_Mid_Laner_Evaluations.csv')
except FileNotFoundError:
    print("Error: 'Final_Mid_Laner_Evaluations.csv' not found. Run master_evaluation_pipeline.py first.")
    exit()

# 2. Define the Axes (Early vs. Late)
df['Early_Game_Impact'] = df['Z_Laning_Smoothed']
df['Late_Game_Impact'] = df['Z_Efficiency_Smoothed'] + df['Z_Macro_Smoothed']

# 3. Filter to the Top 30 Players by Holistic Score to keep the chart readable
top_players = df.head(30).copy()

# 4. Initialize the Graph
fig, ax = plt.subplots(figsize=(14, 10), facecolor='#F3F3F4')
ax.set_facecolor('#F3F3F4')

# Color coding based on which quadrant they fall into
def get_color(early, late):
    if early >= 0 and late >= 0: return '#73C78B'  # Top-Right (Green)
    if early < 0 and late >= 0: return '#5D9CEC'   # Top-Left (Blue)
    if early >= 0 and late < 0: return '#FC6E51'   # Bottom-Right (Orange)
    return '#AAB2BD'                               # Bottom-Left (Gray)

top_players['Color'] = top_players.apply(lambda row: get_color(row['Early_Game_Impact'], row['Late_Game_Impact']), axis=1)

# Plot the points
scatter = ax.scatter(top_players['Early_Game_Impact'], top_players['Late_Game_Impact'], 
                     c=top_players['Color'], s=120, edgecolors='black', linewidths=1.2, zorder=3)

# 5. Apply Labels with adjustText to prevent overlapping
texts = []
for _, row in top_players.iterrows():
    texts.append(ax.text(row['Early_Game_Impact'], row['Late_Game_Impact'], 
                         row['playername'], fontsize=10, fontweight='semibold', color='#222222'))

try:
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))
except NameError:
    print("adjustText failed or not installed. Standard labels applied.")

# 6. Draw the Average Baseline (Zero-Lines)
ax.axhline(0, color='gray', linestyle='--', linewidth=1.5, zorder=1)
ax.axvline(0, color='gray', linestyle='--', linewidth=1.5, zorder=1)
ax.grid(color='lightgray', linestyle='-', linewidth=0.5, zorder=0)

# 7. Formatting and Titles
x_range = max(top_players['Early_Game_Impact'].max() - top_players['Early_Game_Impact'].min(), 1)
y_range = max(top_players['Late_Game_Impact'].max() - top_players['Late_Game_Impact'].min(), 1)
ax.set_xlim(top_players['Early_Game_Impact'].min() - (x_range * 0.15), top_players['Early_Game_Impact'].max() + (x_range * 0.15))
ax.set_ylim(top_players['Late_Game_Impact'].min() - (y_range * 0.15), top_players['Late_Game_Impact'].max() + (y_range * 0.15))

ax.set_title('ERL Mid Laner Archetypes: Early Game vs. Late Game Impact', fontsize=18, fontweight='bold', pad=25)
ax.set_xlabel('Early Game Impact (Opponent-Adjusted RAPM Z-Score)', fontsize=13, fontweight='bold', color='#333333', labelpad=12)
ax.set_ylabel('Late Game Impact (Mechanics + Macro Z-Score)', fontsize=13, fontweight='bold', color='#333333', labelpad=12)

# 8. Add Quadrant Labels
ax.text(0.98, 0.98, "THE COMPLETE PACKAGE\n(Dominates Lane & Late Game)", transform=ax.transAxes, 
        fontsize=12, fontweight='bold', color='#3E8E41', ha='right', va='top', alpha=0.7)
ax.text(0.02, 0.98, "SCALING CARRIES\n(Weak Lane, Elite Late Game)", transform=ax.transAxes, 
        fontsize=12, fontweight='bold', color='#4A89DC', ha='left', va='top', alpha=0.7)
ax.text(0.98, 0.02, "LANE BULLIES\n(Elite Lane, Fades Late)", transform=ax.transAxes, 
        fontsize=12, fontweight='bold', color='#E9573F', ha='right', va='bottom', alpha=0.7)
ax.text(0.02, 0.02, "BELOW REPLACEMENT\n(Struggles All Phases)", transform=ax.transAxes, 
        fontsize=12, fontweight='bold', color='#656D78', ha='left', va='bottom', alpha=0.7)

plt.tight_layout()
output_filename = 'Mid_Laner_Archetypes_Quadrant.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"\n[SUCCESS] Quadrant chart generated and saved to: {output_filename}")