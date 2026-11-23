import argparse
import pandas as pd

C_EM = 10.0
PRIOR_WR = 0.50


def build_loto_league_weights(data_file: str, out_file: str):
    df = pd.read_csv(data_file, usecols=['gameid', 'league', 'position', 'teamname', 'result'], low_memory=False)
    teams_all = df[df['position'] == 'team'].dropna(subset=['league', 'teamname', 'result']).copy()

    em_code = 'EUM' if (teams_all['league'] == 'EUM').any() else 'EM'
    domestic_games = teams_all[teams_all['league'] != em_code]
    team_league_map = (
        domestic_games.groupby('teamname')['league']
        .agg(lambda x: x.mode().iloc[0] if not x.empty else 'Unknown')
        .reset_index()
        .rename(columns={'league': 'domestic_league'})
    )

    em_games = teams_all[teams_all['league'] == em_code].merge(team_league_map, on='teamname', how='inner')

    lg_tot = em_games.groupby('domestic_league').agg(
        lg_games=('gameid', 'count'),
        lg_wins=('result', 'sum'),
    ).reset_index()

    tm_tot = em_games.groupby(['domestic_league', 'teamname']).agg(
        tm_games=('gameid', 'count'),
        tm_wins=('result', 'sum'),
    ).reset_index()

    def wr_to_weight(wins: float, games: float) -> float:
        shrunk_wr = (wins + C_EM * PRIOR_WR) / (games + C_EM)
        return 0.25 + 1.50 * shrunk_wr  # Exact 1.000 at 50% EM WR; ~1.22 LFL, ~0.70 bottom ERL

    rows = []
    # Default league weights (for domestic teams that did not attend EM)
    for _, r in lg_tot.iterrows():
        rows.append({
            'domestic_league': r['domestic_league'],
            'teamname': '__DEFAULT__',
            'EM_Games': int(r['lg_games']),
            'EM_Wins': int(r['lg_wins']),
            'Dynamic_Weight': round(wr_to_weight(r['lg_wins'], r['lg_games']), 4),
        })

    # Team-specific LOTO weights (excludes team's own EM record from its domestic league weight)
    tm_merged = tm_tot.merge(lg_tot, on='domestic_league', how='left')
    for _, r in tm_merged.iterrows():
        clean_g = max(float(r['lg_games'] - r['tm_games']), 0.0)
        clean_w = max(float(r['lg_wins'] - r['tm_wins']), 0.0)
        rows.append({
            'domestic_league': r['domestic_league'],
            'teamname': r['teamname'],
            'EM_Games': int(clean_g),
            'EM_Wins': int(clean_w),
            'Dynamic_Weight': round(wr_to_weight(clean_w, clean_g), 4),
        })

    # EMEA Masters / EU Masters premier multiplier
    rows.append({
        'domestic_league': em_code,
        'teamname': '__DEFAULT__',
        'EM_Games': 0,
        'EM_Wins': 0,
        'Dynamic_Weight': 1.6000,
    })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_file, index=False)

    defaults = out_df[out_df['teamname'] == '__DEFAULT__'].sort_values('Dynamic_Weight', ascending=False)
    print(f"[SUCCESS] Saved Bayesian LOTO League Weights ({em_code}) -> {out_file}")
    for _, r in defaults.iterrows():
        wr = (r['EM_Wins'] / r['EM_Games'] * 100.0) if r['EM_Games'] > 0 else 100.0
        print(f"  {r['domestic_league']:<6} | EM Games: {r['EM_Games']:>3d} | Raw WR: {wr:>5.1f}% | Base Weight: {r['Dynamic_Weight']:.3f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-file', type=str, default='2026_LoL_esports_match_data_from_OraclesElixir.csv')
    parser.add_argument('--out-file', type=str, default='dynamic_league_weights.csv')
    args = parser.parse_args()
    build_loto_league_weights(args.data_file, args.out_file)