import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from role_config import DATA_FILE, get_role_config, get_role_output_dir, load_league_weights


def effective_pool_size(counts) -> float:
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0 or len(counts) == 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log(probs))
    return float(np.exp(entropy))


def calculate_robust_z(series: pd.Series) -> pd.Series:
    med = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)
    if iqr == 0 or pd.isna(iqr):
        std = series.std()
        return (series - series.mean()) / (std if std > 0 else 1.0)
    return (series - med) / iqr


def run_champion_pool(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    _, erl_leagues = load_league_weights()

    # Load all 4 Stage-2 per-game raw pillar scores
    lan = pd.read_csv(os.path.join(out_dir, 'early_laning_rapm.csv'))[['gameid', 'side', 'playername', 'champion', 'raw_laning_adj']]
    eff = pd.read_csv(os.path.join(out_dir, 'efficiency_results.csv'))[['gameid', 'side', 'playername', 'raw_eff_score']]
    mac = pd.read_csv(os.path.join(out_dir, 'macro_results.csv'))[['gameid', 'side', 'playername', 'raw_macro_score']]
    sur = pd.read_csv(os.path.join(out_dir, 'survivability_results.csv'))[['gameid', 'side', 'playername', 'raw_surv_score']]

    for d in (lan, eff, mac, sur):
        d['side_norm'] = d['side'].str.lower()

    games = (
        lan.merge(eff[['gameid', 'side_norm', 'playername', 'raw_eff_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
           .merge(mac[['gameid', 'side_norm', 'playername', 'raw_macro_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
           .merge(sur[['gameid', 'side_norm', 'playername', 'raw_surv_score']], on=['gameid', 'side_norm', 'playername'], how='inner')
    )

    # Pull non-role teammates' average GD@15 to strip out winning-roster inflation
    raw = pd.read_csv(DATA_FILE, usecols=['gameid', 'league', 'side', 'position', 'playername', 'golddiffat15'], low_memory=False)
    erl_p = raw[raw['league'].isin(erl_leagues) & raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])].dropna(
        subset=['gameid', 'side', 'playername', 'golddiffat15']
    ).copy()
    erl_p['side_norm'] = erl_p['side'].str.lower()
    team_gd15 = erl_p.groupby(['gameid', 'side_norm'])['golddiffat15'].transform('sum')
    erl_p['teammate_avg_gd15'] = (team_gd15 - erl_p['golddiffat15']) / 4.0

    role_tm = erl_p[erl_p['position'] == pos][['gameid', 'side_norm', 'playername', 'teammate_avg_gd15']]
    games = games.merge(role_tm, on=['gameid', 'side_norm', 'playername'], how='inner')

    # Compute role-weighted game performance composite from the 4 pillars
    p_weights = [p['weight'] for p in cfg['pillars'].values()]
    raw_cols = ['raw_laning_adj', 'raw_eff_score', 'raw_macro_score', 'raw_surv_score']
    for c in raw_cols:
        games[f'z_{c}'] = (games[c] - games[c].mean()) / games[c].std()

    games['game_perf_raw'] = sum(w * games[f'z_{c}'] for w, c in zip(p_weights, raw_cols))

    # Residualize against other 4 teammates' GD@15 so roster dominance doesn't inflate champion viability
    reg_tm = LinearRegression()
    X_tm = games[['teammate_avg_gd15']].values
    reg_tm.fit(X_tm, games['game_perf_raw'].values)
    resid = games['game_perf_raw'].values - reg_tm.predict(X_tm)
    games['perf_z'] = (resid - resid.mean()) / resid.std()

    # Player-Champion breakdown with Bayesian shrinkage (C=2.0)
    C_PERF = 2.0
    player_means = games.groupby('playername')['perf_z'].mean().to_dict()

    champ_perf = games.groupby(['playername', 'champion']).agg(
        Champ_Games=('gameid', 'count'),
        Raw_Perf_Sum=('perf_z', 'sum'),
        Raw_Champ_Perf_Z=('perf_z', 'mean'),
    ).reset_index()

    champ_perf['Player_Avg_Perf'] = champ_perf['playername'].map(player_means)
    champ_perf['Shrunk_Champ_Perf_Z'] = champ_perf['Raw_Perf_Sum'] / (champ_perf['Champ_Games'] + C_PERF)
    champ_perf['Shrunk_Rel_Delta'] = (
        (champ_perf['Raw_Champ_Perf_Z'] - champ_perf['Player_Avg_Perf']) * champ_perf['Champ_Games']
        / (champ_perf['Champ_Games'] + C_PERF)
    )
    champ_perf['Is_Viable'] = champ_perf['Shrunk_Champ_Perf_Z'] >= -0.25
    champ_perf['Is_Consistent'] = champ_perf['Shrunk_Rel_Delta'] >= -0.30

    champ_perf.to_csv(os.path.join(out_dir, 'player_champion_breakdown.csv'), index=False)

    # Exact v1 player-level pool & comfort drop-off aggregation
    player_records = []
    for player, group in champ_perf.groupby('playername'):
        total_games = int(group['Champ_Games'].sum())
        if total_games < cfg['min_games']:
            continue

        raw_eff_pool = effective_pool_size(group['Champ_Games'])

        # League-viable pool (teammate-adjusted)
        viable_group = group[group['Is_Viable']]
        viable_eff_pool = effective_pool_size(viable_group['Champ_Games'])
        viable_share = viable_group['Champ_Games'].sum() / total_games

        # Player-consistent pool (independent of player's overall tier/team)
        consistent_group = group[group['Is_Consistent']]
        consistent_eff_pool = effective_pool_size(consistent_group['Champ_Games'])
        consistent_share = consistent_group['Champ_Games'].sum() / total_games

        # Comfort Drop-Off: Flex picks (3rd+ most played) minus Top 2 comfort picks
        group_sorted = group.sort_values(['Champ_Games', 'Raw_Champ_Perf_Z'], ascending=[False, False])
        top2 = group_sorted.iloc[:2]
        flex = group_sorted.iloc[2:]

        top2_perf = np.average(top2['Raw_Champ_Perf_Z'], weights=top2['Champ_Games'])
        if len(flex) > 0:
            flex_perf = np.average(flex['Raw_Champ_Perf_Z'], weights=flex['Champ_Games'])
            flex_dropoff = flex_perf - top2_perf
        else:
            flex_dropoff = np.nan

        player_records.append({
            'playername': player,
            'Pool_Games': total_games,
            'Unique_Champs': len(group),
            'Viable_Unique_Champs': len(viable_group),
            'Raw_Effective_Champs': round(raw_eff_pool, 2),
            'Viable_Effective_Champs': round(viable_eff_pool, 2),
            'Viable_Game_Share': round(viable_share, 3),
            'Consistent_Effective_Champs': round(consistent_eff_pool, 2),
            'Consistent_Game_Share': round(consistent_share, 3),
            'Consistency_Pool_Drop': round(raw_eff_pool - consistent_eff_pool, 2),
            'Flex_Dropoff_Z': round(flex_dropoff, 3) if pd.notna(flex_dropoff) else np.nan,
        })

    pool_df = pd.DataFrame(player_records)

    # Adjust Viable Effective Pool for Sample Size using log(Games)
    X_games = np.log(pool_df[['Pool_Games']])
    y_viable = pool_df['Viable_Effective_Champs']

    reg_pool = LinearRegression()
    reg_pool.fit(X_games, y_viable)

    pool_df['Expected_Viable_Pool'] = reg_pool.predict(X_games)
    pool_df['Viable_Pool_Residual'] = pool_df['Viable_Effective_Champs'] - pool_df['Expected_Viable_Pool']
    pool_df['Z_Viable_Pool_Depth'] = calculate_robust_z(pool_df['Viable_Pool_Residual']).round(3)

    export_cols = [
        'playername', 'Pool_Games', 'Unique_Champs', 'Viable_Unique_Champs',
        'Raw_Effective_Champs', 'Viable_Effective_Champs', 'Viable_Game_Share',
        'Consistent_Effective_Champs', 'Consistent_Game_Share', 'Consistency_Pool_Drop',
        'Flex_Dropoff_Z', 'Z_Viable_Pool_Depth',
    ]
    out_path = os.path.join(out_dir, 'champion_pool_results.csv')
    pool_df[export_cols].sort_values('Z_Viable_Pool_Depth', ascending=False).to_csv(out_path, index=False)

    print(f"[SUCCESS] {cfg['display_name']} Champion Pool Entropy built for {len(pool_df)} eligible players.")
    print(f"          Teammate GD@15 neutralization R^2={reg_tm.score(X_tm, games['game_perf_raw'].values):.3f} | "
          f"log(Games) Pool R^2={reg_pool.score(X_games, y_viable):.3f}")

    print(f"\n--- Top 5 Deepest Viable Pools (Sample-Size Adjusted DPT) ---")
    for _, r in pool_df.sort_values('Z_Viable_Pool_Depth', ascending=False).head(5).iterrows():
        print(f"  {r['playername']:<15} | {int(r['Pool_Games']):>3d}g | Raw: {r['Raw_Effective_Champs']:>5.2f} -> "
              f"Viable: {r['Viable_Effective_Champs']:>5.2f} | Adj Z: {r['Z_Viable_Pool_Depth']:>+5.2f} | Flex: {r['Flex_Dropoff_Z']:>+6.3f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_champion_pool(args.role)