import argparse
import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import RidgeCV

from role_config import (
    DATA_FILE,
    apply_asymmetric_weight,
    compute_weight_components,
    get_role_config,
    get_role_output_dir,
    load_league_weights,
)


def run_laning_rapm(role: str):
    cfg = get_role_config(role)
    pos = cfg['position']
    out_dir = get_role_output_dir(role)
    weights, erl_leagues = load_league_weights()

    if pos not in {'top', 'mid', 'jng', 'bot', 'sup'}:
        raise NotImplementedError(f"Early RAPM supports top, mid, jng, bot, sup (got '{pos}').")

    lopo_path = os.path.join(out_dir, 'game_lopo_matchups.csv')
    if not os.path.exists(lopo_path):
        raise FileNotFoundError(f"Missing {lopo_path}. Run stage3_setup_difficulty.py --role {role} first.")

    cols = [
        'gameid', 'league', 'split', 'side', 'position', 'playername', 'teamname', 'champion',
        'golddiffat15', 'xpdiffat15', 'csdiffat15', 'killsat15', 'assistsat15'
    ]
    raw = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False)
    erl_all = raw[
        raw['league'].isin(erl_leagues) &
        raw['position'].isin(['top', 'jng', 'mid', 'bot', 'sup'])
    ].dropna(subset=['gameid', 'side', 'position', 'champion']).copy()
    erl_all['side_norm'] = erl_all['side'].str.lower()

    erl_all['role_champ'] = erl_all['position'] + '_' + erl_all['champion']
    comp_df = erl_all.groupby(['gameid', 'side_norm'])['role_champ'].apply(list).reset_index()
    comp_df = comp_df[comp_df['role_champ'].apply(len) == 5]

    blue_comps = comp_df[comp_df['side_norm'] == 'blue'].rename(columns={'role_champ': 'blue_champs'})[['gameid', 'blue_champs']]
    red_comps = comp_df[comp_df['side_norm'] == 'red'].rename(columns={'role_champ': 'red_champs'})[['gameid', 'red_champs']]

    # Compute Blue-side 4-laner average GD@15 (strictly zero-sum with Red; controls lane priority for Jungle)
    laners_blue_gd15 = (
        erl_all[(erl_all['side_norm'] == 'blue') & (erl_all['position'] != pos)]
        .dropna(subset=['golddiffat15'])
        .groupby('gameid')['golddiffat15']
        .mean()
        .reset_index(name='blue_laners_gd15')
    )

    req_stats = ['playername', 'golddiffat15', 'xpdiffat15', 'killsat15', 'assistsat15'] if pos == 'sup' else [
        'playername', 'golddiffat15', 'xpdiffat15', 'csdiffat15'
    ]
    role_df = erl_all[erl_all['position'] == pos].dropna(subset=req_stats).copy()

    lopo_df = pd.read_csv(lopo_path)[['gameid', 'side', 'playername', 'ltpo_expected_lane_comp']]
    lopo_df['side_norm'] = lopo_df['side'].str.lower()
    role_df = role_df.merge(
        lopo_df[['gameid', 'side_norm', 'playername', 'ltpo_expected_lane_comp']],
        on=['gameid', 'side_norm', 'playername'],
        how='inner',
    )

    for c in ['golddiffat15', 'xpdiffat15']:
        role_df[f'z_{c}'] = role_df[c] / role_df[c].std()

    if pos == 'sup':
        role_df['ka15'] = role_df['killsat15'] + role_df['assistsat15']
        gx15 = (role_df['z_golddiffat15'] + role_df['z_xpdiffat15']) / 2.0
        role_df['gx15_norm'] = gx15 / gx15.std()
    else:
        role_df['z_csdiffat15'] = role_df['csdiffat15'] / role_df['csdiffat15'].std()
        role_df['lane_comp'] = (role_df['z_golddiffat15'] + role_df['z_xpdiffat15'] + role_df['z_csdiffat15']) / 3.0

    blue_rows = role_df[role_df['side_norm'] == 'blue'].rename(
        columns={'playername': 'blue_player', 'teamname': 'blue_team', 'champion': 'blue_champ', 'ka15': 'blue_ka15'}
    )
    red_keep = ['gameid', 'playername', 'teamname', 'champion'] + (['ka15'] if pos == 'sup' else [])
    red_rows = role_df[role_df['side_norm'] == 'red'][red_keep].rename(
        columns={'playername': 'red_player', 'teamname': 'red_team', 'champion': 'red_champ', 'ka15': 'red_ka15'}
    )

    games = (
        blue_rows.merge(red_rows, on='gameid', how='inner')
        .merge(blue_comps, on='gameid', how='inner')
        .merge(red_comps, on='gameid', how='inner')
        .merge(laners_blue_gd15, on='gameid', how='inner')
        .reset_index(drop=True)
    )
    games['z_laners_gd15'] = games['blue_laners_gd15'] / games['blue_laners_gd15'].std()

    if pos == 'sup':
        ka15_diff = games['blue_ka15'] - games['red_ka15']
        z_ka15_diff = ka15_diff / ka15_diff.std()
        # Empirical 75/25 blend (GX@15 vs KA@15 diff); drops negative-signal CSD@15
        y_raw = 0.75 * games['gx15_norm'].values + 0.25 * z_ka15_diff.values
        games['lane_comp'] = y_raw / y_raw.std()

    lw_blue, split_rel, eff_w_blue = compute_weight_components(games, weights, team_col='blue_team')
    lw_red, _, eff_w_red = compute_weight_components(games, weights, team_col='red_team')
    eff_w = 0.5 * (eff_w_blue + eff_w_red)
    games['effective_weight'] = eff_w

    players = sorted(set(games['blue_player']) | set(games['red_player']))
    p_idx = {p: i for i, p in enumerate(players)}

    all_champs = sorted(
        {c for lst in games['blue_champs'] for c in lst} |
        {c for lst in games['red_champs'] for c in lst}
    )
    c_idx = {c: i for i, c in enumerate(all_champs)}
    n_games = len(games)

    p_rows = np.concatenate([np.arange(n_games), np.arange(n_games)])
    p_cols = np.concatenate([games['blue_player'].map(p_idx).values, games['red_player'].map(p_idx).values])
    p_vals = np.concatenate([np.ones(n_games), -np.ones(n_games)])
    X_players = csr_matrix((p_vals, (p_rows, p_cols)), shape=(n_games, len(players)))

    c_rows, c_cols, c_vals = [], [], []
    for i, (b_list, r_list) in enumerate(zip(games['blue_champs'], games['red_champs'])):
        for ch in b_list:
            c_rows.append(i); c_cols.append(c_idx[ch]); c_vals.append(1.0)
        for ch in r_list:
            c_rows.append(i); c_cols.append(c_idx[ch]); c_vals.append(-1.0)
    X_champs = csr_matrix((c_vals, (c_rows, c_cols)), shape=(n_games, len(all_champs)))
    X_ltpo = csr_matrix(games['ltpo_expected_lane_comp'].values.reshape(-1, 1))

    blocks = [X_players, X_champs, X_ltpo]
    if pos == 'jng':
        X_laners = csr_matrix(games['z_laners_gd15'].values.reshape(-1, 1))
        blocks.append(X_laners)

    X = hstack(blocks).tocsr()
    y = games['lane_comp'].values
    w = eff_w.values

    model = RidgeCV(alphas=np.logspace(0, 3, 25), fit_intercept=True)
    model.fit(X, y, sample_weight=w)

    n_p = len(players)
    n_c = len(all_champs)
    beta_players = model.coef_[:n_p]
    beta_champs = model.coef_[n_p:n_p + n_c]
    beta_ltpo = float(model.coef_[n_p + n_c])

    context_blue = model.intercept_ + X_champs.dot(beta_champs) + beta_ltpo * games['ltpo_expected_lane_comp'].values
    beta_laners = 0.0
    if pos == 'jng':
        beta_laners = float(model.coef_[n_p + n_c + 1])
        context_blue = context_blue + beta_laners * games['z_laners_gd15'].values

    blue_b = games['blue_player'].map(p_idx).map(lambda i: beta_players[i]).values
    red_b = games['red_player'].map(p_idx).map(lambda i: beta_players[i]).values

    raw_blue = y - context_blue + red_b
    raw_red = -y + context_blue + blue_b

    weighted_blue = apply_asymmetric_weight(raw_blue, lw_blue.values, split_rel.values)
    weighted_red = apply_asymmetric_weight(raw_red, lw_red.values, split_rel.values)

    blue_out = pd.DataFrame({
        'gameid': games['gameid'], 'league': games['league'], 'split': games['split'],
        'side': 'Blue', 'playername': games['blue_player'], 'champion': games['blue_champ'],
        'opp_player': games['red_player'], 'opp_champ': games['red_champ'],
        'effective_weight': eff_w_blue.values, 'raw_laning_adj': raw_blue,
        'weighted_laning_score': weighted_blue, 'rapm_coef': blue_b,
    })
    red_out = pd.DataFrame({
        'gameid': games['gameid'], 'league': games['league'], 'split': games['split'],
        'side': 'Red', 'playername': games['red_player'], 'champion': games['red_champ'],
        'opp_player': games['blue_player'], 'opp_champ': games['blue_champ'],
        'effective_weight': eff_w_red.values, 'raw_laning_adj': raw_red,
        'weighted_laning_score': weighted_red, 'rapm_coef': red_b,
    })

    out_df = pd.concat([blue_out, red_out], ignore_index=True)
    out_df.to_csv(os.path.join(out_dir, 'early_laning_rapm.csv'), index=False)

    r2 = model.score(X, y, sample_weight=w)
    extra = f" | Laners GD@15 Beta={beta_laners:+.3f}" if pos == 'jng' else ""
    print(f"[SUCCESS] {cfg['display_name']} Early RAPM fitted on {n_games:,} ERL games ({len(players)} players).")
    print(f"          Best alpha={model.alpha_:.2f} | Blue intercept={model.intercept_:+.3f} | "
          f"LTPO Beta={beta_ltpo:+.3f}{extra} | Weighted R^2={r2:.3f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, default='top')
    args = parser.parse_args()
    run_laning_rapm(args.role)