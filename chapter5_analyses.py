"""Supplementary analyses for Chapter 5 of the thesis.

Reads the stored pipeline outputs (no pipeline rerun) and writes four CSV files:
  ch5_rekkles_2025_case.csv        the 2025 Los Ratones case (scores with and without the tanh step)
  ch5_team_share_of_variance.csv   ICC(1) of each Stage 4 score within teams, 2022-2026
  ch5_top5_without_macro.csv       2026 top five per role: full composite vs P1, P2 and P4 only
  ch5_stage4_sensitivity.csv       backtest AUC, top-15 capture and LEC correlation under other Stage 4 constants

Usage (from the repository root):
  python chapter5_analyses.py | tee logs/chapter5_analyses.log
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROLES = ['top', 'jng', 'mid', 'bot', 'sup']
GUEST_2026 = {'Los Ratones', 'Karmine Corp Blue'}
SHRINK_C = 18
TANH_LIMIT = 2.5


def load_master(path, role):
    m = pd.read_csv(path)
    codes = [c[2:-4] for c in m.columns if c.startswith('Z_') and c.endswith('_Raw') and c != 'Z_Setup_Difficulty']
    m['Role'] = role
    for i, code in enumerate(codes, 1):
        m['raw%d' % i] = m['Z_%s_Raw' % code]
        m['Z%d' % i] = m['Z_%s_Smoothed' % code]
    return m


def load_season(folder):
    return pd.concat([load_master(os.path.join(folder, r, 'master_evaluation.csv'), r) for r in ROLES], ignore_index=True)


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def icc1(values, groups):
    """ICC(1), one-way random effects (Shrout & Fleiss, 1979), groups with 2+ members, n0 for unequal sizes."""
    df = pd.DataFrame({'v': np.asarray(values, float), 'g': np.asarray(groups)}).dropna()
    size = df['g'].value_counts()
    df = df[df['g'].isin(size[size >= 2].index)]
    k, n = df['g'].nunique(), len(df)
    st = df.groupby('g')['v'].agg(['mean', 'count'])
    grand = df['v'].mean()
    msb = (st['count'] * (st['mean'] - grand) ** 2).sum() / (k - 1)
    msw = ((df['v'] - df['g'].map(st['mean'])) ** 2).sum() / (n - k)
    n0 = (n - (st['count'] ** 2).sum() / n) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw), k, n


def composite(df, c=SHRINK_C, limit=TANH_LIMIT):
    sf = df['games'] / (df['games'] + c) if c else pd.Series(1.0, index=df.index)
    parts = [df['raw%d' % i] * sf for i in range(1, 5)]
    if limit is not None:
        parts = [limit * np.tanh(p / limit) for p in parts]
    return sum(parts) / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    root = a.root
    out = a.out or os.path.join(root, 'outputs_multiyear', 'summary', 'supplementary')
    os.makedirs(out, exist_ok=True)

    erl = {y: load_season(os.path.join(root, 'outputs_multiyear', 'erl_%d' % y)) for y in [2022, 2023, 2024, 2025]}
    erl[2026] = load_season(os.path.join(root, 'outputs'))
    lec = {y: load_season(os.path.join(root, 'outputs_multiyear', 'lec_%d' % y)) for y in [2023, 2024, 2025, 2026]}

    # stored scores must follow Equation (8)
    for y, d in erl.items():
        gap = np.abs(composite(d) - d['Holistic_Impact_Score']).max()
        assert gap < 1e-9, (y, gap)

    # backtest labels (same rule as run_multiyear_backtest.py)
    parts = []
    for y in [2022, 2023, 2024, 2025]:
        e = erl[y].copy()
        lm = lec[y + 1].set_index(['Role', 'playername'])['Team'].to_dict()
        e['callup'] = [((r, p) in lm) and not (y + 1 == 2026 and lm[(r, p)] in GUEST_2026)
                       for r, p in zip(e['Role'], e['playername'])]
        e['Year_ERL'] = y
        parts.append(e)
    bt = pd.concat(parts, ignore_index=True)
    coh = pd.read_csv(os.path.join(root, 'outputs_multiyear', 'summary', 'multiyear_cohort_players.csv'))
    bt = bt.merge(coh[['Role', 'playername', 'Year_ERL', 'Is_Pure_Callup', 'Holistic_Impact_Score_LEC']],
                  on=['Role', 'playername', 'Year_ERL'], how='left')
    bt['new_callup'] = bt['Is_Pure_Callup'].fillna(False).astype(bool) & bt['callup']
    print('Backtest: %d player-seasons, %d call-ups, %d new; full-model AUC %.3f'
          % (len(bt), bt.callup.sum(), bt.new_callup.sum(), auc(bt.Holistic_Impact_Score, bt.callup)))
    nw = bt[bt.new_callup]
    top2 = bt['League'].isin(['LFL', 'LVP SL'])
    print('New call-ups from LFL or LVP SL: %d of %d; SD of mean league weight: all %.3f, new call-ups %.3f'
          % (top2[bt.new_callup].sum(), len(nw), bt['avg_weight'].std(), nw['avg_weight'].std()))

    # 1. the 2025 Los Ratones case
    s = erl[2025][erl[2025].Role == 'sup'].copy()
    s['comp_tanh'] = s['Holistic_Impact_Score']
    s['comp_no_tanh'] = composite(s, limit=None)
    for c in ['comp_tanh', 'comp_no_tanh']:
        z = (s[c] - s[c].mean()) / s[c].std()
        s['sd_' + c] = z
        s['ovr_unclipped_' + c] = 62 + 5 * z
        s['rank_' + c] = s[c].rank(ascending=False, method='min')
    rk = s[s.playername == 'Rekkles'].iloc[0]
    sf = rk.games / (rk.games + SHRINK_C)
    shr = [rk['raw%d' % i] * sf for i in range(1, 5)]
    a_ = s.sort_values('comp_tanh', ascending=False)
    b_ = s.sort_values('comp_no_tanh', ascending=False)
    allp = pd.concat(list(erl.values()), ignore_index=True)
    shrunk = allp[['raw1', 'raw2', 'raw3', 'raw4']].mul(allp['games'] / (allp['games'] + SHRINK_C), axis=0).abs().max(axis=1)
    w = pd.read_csv(os.path.join(root, 'outputs_multiyear', 'loto_weights_2025.csv'))
    nlc = w[w.domestic_league == 'NLC'].set_index('teamname')
    case = {
        'supports_2025': len(s),
        'raw_z_p1': rk.raw1, 'raw_z_p2': rk.raw2, 'raw_z_p3': rk.raw3, 'raw_z_p4': rk.raw4,
        'shrink_factor': sf, 'shrunk_p4': shr[3],
        'composite_tanh': rk.comp_tanh, 'composite_no_tanh': rk.comp_no_tanh,
        'sd_above_mean_tanh': rk.sd_comp_tanh, 'sd_above_mean_no_tanh': rk.sd_comp_no_tanh,
        'ovr_unclipped_tanh': rk.ovr_unclipped_comp_tanh, 'ovr_unclipped_no_tanh': rk.ovr_unclipped_comp_no_tanh,
        'lead_sd_tanh': a_.sd_comp_tanh.iloc[0] - a_.sd_comp_tanh.iloc[1],
        'lead_sd_no_tanh': b_.sd_comp_no_tanh.iloc[0] - b_.sd_comp_no_tanh.iloc[1],
        'p4_share_no_tanh': shr[3] / sum(shr),
        'spearman_rankings': s['comp_tanh'].corr(s['comp_no_tanh'], method='spearman'),
        'player_seasons_2022_2026': len(allp),
        'pillar_scores_above_4': int((shrunk > 4).sum()),
        'second_highest_abs_pillar': shrunk.sort_values(ascending=False).iloc[1],
        'nlc_em_games': nlc.loc['__DEFAULT__', 'EM_Games'], 'nlc_em_wins': nlc.loc['__DEFAULT__', 'EM_Wins'],
        'nlc_weight_all_games': nlc.loc['__DEFAULT__', 'Dynamic_Weight'],
        'los_ratones_loto_weight': nlc.loc['Los Ratones', 'Dynamic_Weight'],
        'rest_of_nlc_em_games': nlc.loc['Los Ratones', 'EM_Games'], 'rest_of_nlc_em_wins': nlc.loc['Los Ratones', 'EM_Wins'],
    }
    pd.DataFrame([case]).round(4).to_csv(os.path.join(out, 'ch5_rekkles_2025_case.csv'), index=False)
    print('\n2025 case:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in case.items()})

    # 2. team share of variance
    rows = []
    for y, d in erl.items():
        d = d.copy()
        d['comp_z'] = d.groupby('Role')['Holistic_Impact_Score'].transform(lambda x: (x - x.mean()) / x.std())
        d['team'] = d['Team'].astype(str) + '|' + d['League'].astype(str)
        for lab, col in zip(['P1', 'P2', 'P3', 'P4', 'composite'], ['Z1', 'Z2', 'Z3', 'Z4', 'comp_z']):
            t, k, n = icc1(d[col], d['team'])
            centred = d[col] - d.groupby('League')[col].transform('mean')
            tw = icc1(centred, d['team'])[0]
            rows.append(dict(season=y, score=lab, icc_team=t, icc_team_within_league=tw, teams=k, players=n))
    icc = pd.DataFrame(rows)
    icc.round(4).to_csv(os.path.join(out, 'ch5_team_share_of_variance.csv'), index=False)
    print('\nTeam share of variance, 2026:\n', icc[icc.season == 2026].round(3).to_string(index=False))

    # 3. 2026 top five per role without the macro pillar
    e26 = erl[2026].copy()
    e26['indiv3'] = (e26['Z1'] + e26['Z2'] + e26['Z4']) / 3
    full = e26.sort_values('Holistic_Impact_Score', ascending=False).groupby('Role').head(5).assign(list='full')
    ind = e26.sort_values('indiv3', ascending=False).groupby('Role').head(5).assign(list='P1_P2_P4')
    pd.concat([full, ind])[['list', 'Role', 'playername', 'Team', 'League', 'Holistic_Impact_Score', 'indiv3', 'Z3']] \
        .round(3).to_csv(os.path.join(out, 'ch5_top5_without_macro.csv'), index=False)
    gs = e26[e26.Team.isin(['Galions', 'Solary'])]
    print('\nTop five per role, 2026: LFL %d (full) vs %d (P1, P2, P4); names in both: %d; Galions+Solary %d vs %d;'
          ' their mean P3 %.2f vs %.2f on P1, P2, P4'
          % ((full.League == 'LFL').sum(), (ind.League == 'LFL').sum(),
             len(set(zip(full.Role, full.playername)) & set(zip(ind.Role, ind.playername))),
             full.Team.isin(['Galions', 'Solary']).sum(), ind.Team.isin(['Galions', 'Solary']).sum(),
             gs.Z3.mean(), gs[['Z1', 'Z2', 'Z4']].mean(axis=1).mean()))

    # 4. sensitivity to the Stage 4 constants
    sens = []
    nwm = bt['new_callup'].to_numpy()
    for c in [0, 10, 18, 30, 50]:
        for limit in [None, 3.0, 2.5, 2.0, 1.5]:
            comp = composite(bt, c=c, limit=limit)
            rnk = comp.groupby([bt['Year_ERL'], bt['Role']]).rank(ascending=False, method='min')
            sens.append(dict(shrink_c=(c if c else 'none'), tanh_limit=('none' if limit is None else limit),
                             auc_all=auc(comp, bt.callup), top15=(rnk[bt.callup] <= 15).mean(),
                             r_lec_new=np.corrcoef(comp[nwm], bt.loc[nwm, 'Holistic_Impact_Score_LEC'])[0, 1]))
    sens = pd.DataFrame(sens)
    sens.round(4).to_csv(os.path.join(out, 'ch5_stage4_sensitivity.csv'), index=False)
    print('\nStage 4 sensitivity: AUC %.3f-%.3f, top-15 %.1f-%.1f%%, LEC r %.2f-%.2f'
          % (sens.auc_all.min(), sens.auc_all.max(), 100 * sens.top15.min(), 100 * sens.top15.max(),
             sens.r_lec_new.min(), sens.r_lec_new.max()))

    # 5. the 2026 guest players
    g = lec[2026][lec[2026].Team.isin(GUEST_2026)]
    print('\n2026 LEC guest players (LEC rank in role, 2025 ERL rank in role):')
    for _, p in g.sort_values(['Team', 'Role']).iterrows():
        L = lec[2026][lec[2026].Role == p.Role]
        E = erl[2025][erl[2025].Role == p.Role]
        m = E[E.playername == p.playername]
        er = '%d/%d' % ((E.Holistic_Impact_Score > m.Holistic_Impact_Score.iloc[0]).sum() + 1, len(E)) if len(m) else '-'
        print('  %-18s %-4s %-9s LEC %2d/%d (%.2f)  ERL 2025 %s'
              % (p.Team, p.Role, p.playername, (L.Holistic_Impact_Score > p.Holistic_Impact_Score).sum() + 1,
                 len(L), p.Holistic_Impact_Score, er))


if __name__ == '__main__':
    main()