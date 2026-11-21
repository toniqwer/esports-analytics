import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from role_config import DATA_FILE, get_role_config, get_role_output_dir, load_league_weights


def hill_number(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log(probs))
    return float(np.exp(entropy))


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
    reg = LinearRegression()
    X_tm = games[['teammate_avg_gd15']].values
    reg.fit(X_tm, games['game_perf_raw'].values)
    resid = games['game_perf_raw'].values - reg.predict(X_tm)
    games['perf_z'] = (resid - resid.mean()) / resid.std()

    # Player-Champion breakdown with Bayesian shrinkage (C=2.0)
    C_PERF = 2.0
    player_means = games.groupby('playername')['perf_z'].mean().to_dict()

    breakdown = games.groupby(['playername', 'champion']).agg(
        champ_games=('gameid', 'count'),
        raw_perf_sum=('perf_z', 'sum'),
        raw_perf_mean=('perf_z', 'mean'),
    ).reset_index()

    breakdown['player_avg_perf'] = breakdown['playername'].map(player_means)
    breakdown['Shrunk_Champ_Perf_Z'] = breakdown['raw_perf_sum'] / (breakdown['champ_games'] + C_PERF)
    breakdown['Shrunk_Rel_Delta'] = (
        (breakdown['raw_perf_mean'] - breakdown['player_avg_perf']) * breakdown['champ_games']
        / (breakdown['champ_games'] + C_PERF)
    )
    breakdown['is_viable'] = breakdown['Shrunk_Champ_Perf_Z'] >= -0.25
    breakdown['is_consistent'] = breakdown['Shrunk_Rel_Delta'] >= -0.30

    breakdown.to_csv(os.path.join(out_dir, 'player_champion_breakdown.csv'), index=False)

    # Aggregate player-level DPT, FLX, CON%
    rows = []
    for pname, grp in breakdown.groupby('playername'):
        tot_games = int(grp['champ_games'].sum())
        if tot_games < cfg['min_games']:
            continue

        all_counts = grp['champ_games'].values
        viable_grp = grp[grp['is_viable']]
        cons_grp = grp[grp['is_consistent']]

        raw_hill = hill_number(all_counts)
        viable_hill = hill_number(viable_grp['champ_games'].values) if len(viable_grp) > 0 else 0.0
        viable_share = viable_grp['champ_games'].sum() / tot_games
        cons_share = cons_grp['champ_games'].sum() / tot_games

        # Effective Viable Depth (DPT): viable Hill number scaled by viable game share
        eff_viable_pool = viable_hill * viable_share
        # Flexibility (FLX): blend of raw Hill versatility & viable consistency
        flex_index = raw_hill * (0.50 * viable_share + 0.50 * cons_share)

        rows.append({
            'playername': pname,
            'games': tot_games,
            'Total_Champs_Played': len(grp),
            'Viable_Champs_Count': len(viable_grp),
            'Raw_Hill_Pool': raw_hill,
            'Effective_Viable_Pool': eff_viable_pool,
            'Champion_Flexibility_Index': flex_index,
            'Consistent_Game_Share': cons_share,
        })

    res = pd.DataFrame(rows).sort_values('Effective_Viable_Pool', ascending=False)
    out_path = os.path.join(out_dir, 'champion_pool_results.csv')
    res.to_csv(out_path, index=False)

    print(f"[SUCCESS] {cfg['display_name']} Champion Pool Entropy built for {len(res)} eligible players.")
    print(f"          Teammate GD@15 neutralization R^2={reg.score(X_tm, games['game_perf_raw'].values):.3f}")
    print(f"\n--- Top 10 ERL {cfg['display_name']}rs (Effective Viable Pool DPT) ---")
    print(res[['playername', 'games', 'Total_Champs_Played', 'Viable_Champs_Count',
               'Effective_Viable_Pool', 'Champion_Flexibility_Index', 'Consistent_Game_Share']].head(10).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_champion_pool(args.role)