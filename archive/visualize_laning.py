import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the Master Evaluations
df = pd.read_csv('Final_Mid_Laner_Evaluations.csv')

# 2. Set up the plotting style
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(14, 9))

# 3. Create the Scatter Plot
# X-axis: Setup Difficulty (Right = Difficult, Left = Favourable)
# Y-axis: Laning Execution (Top = Strong, Bottom = Weak)
sns.scatterplot(
    data=df, 
    x='Z_Setup_Difficulty', 
    y='Z_Laning_Smoothed', 
    color='#a182e6', # Aesthetic purple from the reference
    s=100,           # Dot size
    edgecolor='white',
    alpha=0.8,
    ax=ax
)

# 4. Add Crosshairs (Quadrants)
ax.axhline(0, color='#444444', linewidth=1.5, zorder=0)
ax.axvline(0, color='#444444', linewidth=1.5, zorder=0)

# 5. Label the Top 15 Players (so the chart isn't unreadable)
top_players = df.sort_values(by='Holistic_Impact_Score', ascending=False).head(15)
for i, row in top_players.iterrows():
    ax.text(
        row['Z_Setup_Difficulty'] + 0.05, 
        row['Z_Laning_Smoothed'], 
        row['playername'], 
        fontsize=10, 
        color='white',
        va='center'
    )

# 6. Format the Axes and Titles
ax.set_title("ERL Mid Laners: RAPM Output vs. Draft Setup Difficulty", fontsize=16, pad=20, loc='left')
ax.set_xlabel("Favourable Setup  <---   Setup Difficulty   --->  Difficult Setup", fontsize=12, labelpad=15)
ax.set_ylabel("Lower  <---   Laning Output (RAPM)   --->  Higher", fontsize=12, labelpad=15)

# Add Quadrant Context Text
ax.text(0.02, 0.96, "STRONG PERFORMANCE\nFAVOURABLE SETUP", transform=ax.transAxes, color='#888888', fontsize=10)
ax.text(0.98, 0.96, "STRONG PERFORMANCE\nDIFFICULT SETUP", transform=ax.transAxes, color='#50c878', fontsize=10, ha='right')
ax.text(0.02, 0.04, "WEAK PERFORMANCE\nFAVOURABLE SETUP", transform=ax.transAxes, color='#ff6b6b', fontsize=10)
ax.text(0.98, 0.04, "WEAK PERFORMANCE\nDIFFICULT SETUP", transform=ax.transAxes, color='#888888', fontsize=10, ha='right')

# Remove grid and borders for a cleaner look
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)

# 7. Save and Show
plt.tight_layout()
plt.savefig('Laning_Context_Quadrant.png', dpi=300, bbox_inches='tight')
print("[SUCCESS] Chart saved as 'Laning_Context_Quadrant.png'")