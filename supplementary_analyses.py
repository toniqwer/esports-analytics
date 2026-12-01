"""Supplementary analyses reported in the thesis (Chapter 4).

Reproduces, from the saved pipeline outputs, the statistics that the main
scripts do not compute:

  1. Split-half reliability of the 2026 scores, league-weighted and unweighted
  2. Bootstrap 95% CI of the full model's selection AUC
  3. Player-clustered paired bootstrap of AUC differences
  4. ERL -> LEC pillar translation: Fisher-z CIs, Holm correction, cohort means
  5. Paired bootstrap of differences in correlation with LEC performance
  6. Break-even ERL score for an average LEC season (OLS + bootstrap CI)
  7. Call-up rates by OVR band

Run after run_role_pipeline.py and run_multiyear_backtest.py:
    python supplementary_analyses.py
Results are printed and saved to outputs_multiyear/summary/supplementary/.
Only numpy and pandas are needed for the statistics; all random seeds are fixed.
"""
import math
import os

import numpy as np
import pandas as pd

import run_multiyear_backtest as rmb

OUT_DIR = os.path.join(rmb.OUT_ROOT, 'summary', 'supplementary')
ROLES = rmb.ROLES


# ----------------------------------------------------------------------------- statistics (numpy only)
def _betacf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (tiny if abs(d) < tiny else d)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (tiny if abs(d) < tiny else d)
        c = 1 + aa / c; c = tiny if abs(c) < tiny else c
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (tiny if abs(d) < tiny else d)
        c = 1 + aa / c; c = tiny if abs(c) < tiny else c
        de = d * c
        h *= de
        if abs(de - 1) < 3e-16:
            break
    return h


def _betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b


def pearson(x, y):
    """Pearson r and two-sided p-value (t-test), same as scipy.stats.pearsonr."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = float(np.corrcoef(x, y)[0, 1])
    df = len(x) - 2
    t = r * math.sqrt(df / max(1e-300, 1 - r * r))
    return r, _betai(df / 2, 0.5, df / (df + t * t))


def rankdata(a):
    a = np.asarray(a)
    s = np.argsort(a, kind='mergesort')
    inv = np.empty(len(a), int); inv[s] = np.arange(len(a))
    a_s = a[s]
    obs = np.r_[True, a_s[1:] != a_s[:-1]]
    dense = np.cumsum(obs)[inv]
    cnt = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (cnt[dense] + cnt[dense - 1] + 1)


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y))


def auc(y, s):
    """ROC-AUC via the rank-sum identity (ties count one half), same as sklearn."""
    y = np.asarray(y).astype(int)
    r = rankdata(np.asarray(s, float))
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fisher_ci(r, n):
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return math.tanh(z - 1.959964 * se), math.tanh(z + 1.959964 * se)


def holm(pvals):
    pvals = np.asarray(pvals, float)
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * pvals[i]); adj[i] = min(1.0, run)
    return adj


def two_sided_p(d):
    return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))


# ----------------------------------------------------------------------------- pooled backtest tables
def build_pooled_tables():
    """Same pooling and cohort flags as run_multiyear_backtest.main()."""
    use_cols = ['gameid', 'side', 'position', 'playername', 'league', 'teamname',
                'result', 'kills', 'deaths', 'assists', 'golddiffat15', 'dpm', 'visionscore', 'gamelength']
    raw = {}
    for y in [2022, 2023, 2024, 2025, 2026]:
        df = pd.read_csv(f'{y}_LoL_esports_match_data_from_OraclesElixir.csv', usecols=use_cols, low_memory=False)
        df['side_norm'] = df['side'].str.lower()
        raw[y] = df
    erl_parts, trans_parts = [], []
    for y1, y2 in rmb.TRANSITIONS:
        e_df = rmb.build_season_table(os.path.join(rmb.OUT_ROOT, f'erl_{y1}'), raw[y1])
        l_df = rmb.build_season_table(os.path.join(rmb.OUT_ROOT, f'lec_{y2}'), raw[y2])
        e_df['Year_ERL'], e_df['Year_LEC'] = y1, y2
        lec_prev = raw[y1][(raw[y1]['league'] == 'LEC') & (raw[y1]['position'].isin(ROLES))].groupby(['position', 'playername']).size()
        l_map = l_df.set_index(['Role', 'playername'])['Team'].to_dict()
        strict, pure = [], []
        for r, p in zip(e_df['Role'], e_df['playername']):
            if (r, p) in l_map:
                guest = (y2 == 2026 and l_map[(r, p)] in rmb.LEC_2026_GUEST_TEAMS)
                strict.append(not guest)
                pure.append((not guest) and lec_prev.get((r, p), 0) < 10)
            else:
                strict.append(False); pure.append(False)
        e_df['Is_Strict_Franchise'], e_df['Is_Pure_Callup'] = strict, pure
        erl_parts.append(e_df)
        trans_parts.append(e_df.merge(l_df, on=['Role', 'playername'], how='inner', suffixes=('_ERL', '_LEC')))
    return pd.concat(erl_parts, ignore_index=True), pd.concat(trans_parts, ignore_index=True)


# ----------------------------------------------------------------------------- 1. split-half reliability
def split_half_reliability():
    dates = pd.read_csv('2026_LoL_esports_match_data_from_OraclesElixir.csv', usecols=['gameid', 'date'],
                        low_memory=False).drop_duplicates('gameid')
    files = [('early_laning_rapm.csv', 'raw_laning_adj', 'weighted_laning_score'),
             ('efficiency_results.csv', 'raw_eff_score', 'weighted_eff_score'),
             ('macro_results.csv', 'raw_macro_score', 'weighted_macro_score'),
             ('survivability_results.csv', 'raw_surv_score', 'weighted_surv_score')]
    sb = lambda r: 2 * r / (1 + r)
    rows = []
    for role in ROLES:
        m = None
        for f, rc, wc in files:
            d = pd.read_csv(os.path.join('outputs', role, f))[['gameid', 'side', 'playername', rc, wc]]
            d['side_norm'] = d['side'].str.lower(); d = d.drop(columns='side')
            m = d if m is None else m.merge(d, on=['gameid', 'side_norm', 'playername'], how='inner')
        m = m.merge(dates, on='gameid', how='left').sort_values(['playername', 'date', 'gameid'])
        m['g'] = m.groupby('playername').cumcount() + 1
        raw_c, wtd_c = [f[1] for f in files], [f[2] for f in files]
        m['comp_w'] = sum(0.25 * (m[c] - m[c].mean()) / m[c].std() for c in wtd_c)
        m['comp_r'] = sum(0.25 * (m[c] - m[c].mean()) / m[c].std() for c in raw_c)
        cols = raw_c + wtd_c + ['comp_w', 'comp_r']
        a = m[m.g % 2 == 1].groupby('playername').agg(na=('gameid', 'count'), **{c: (c, 'mean') for c in cols})
        b = m[m.g % 2 == 0].groupby('playername').agg(nb=('gameid', 'count'), **{c: (c, 'mean') for c in cols})
        s = a.join(b, lsuffix='_A', rsuffix='_B', how='inner')
        s = s[(s.na >= 5) & (s.nb >= 5)]
        for version, comp, pcols in [('weighted', 'comp_w', wtd_c), ('unweighted', 'comp_r', raw_c)]:
            row = {'role': role, 'version': version, 'n': len(s),
                   'composite_rsb': sb(s[comp + '_A'].corr(s[comp + '_B']))}
            for k, c in enumerate(pcols, 1):
                row[f'P{k}_rsb'] = sb(s[c + '_A'].corr(s[c + '_B']))
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 2-3. selection uncertainty
def selection_uncertainty(e):
    ci_rows, cl_rows = [], []
    players = e['playername'].values
    uniq = np.unique(players)
    idx_by = {p: np.where(players == p)[0] for p in uniq}
    comps = ['League_Wt_Only', 'Naive_WR_Z', 'Skill_Only_Z', 'Naive_Box_Comp_Z', 'Naive_KDA_Z']
    for flag in ['Is_Strict_Franchise', 'Is_Pure_Callup']:
        y = e[flag].values.astype(int)
        sf = e['Holistic_Impact_Score'].values
        rng = np.random.default_rng(7)
        boots = []
        for _ in range(3000):
            i = rng.integers(0, len(y), len(y))
            boots.append(auc(y[i], sf[i]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ci_rows.append({'cohort': flag, 'full_auc': auc(y, sf), 'ci_low': lo, 'ci_high': hi, 'resamples': 3000})
        rng = np.random.default_rng(11)
        diffs = {c: [] for c in comps}
        for _ in range(3000):
            pick = rng.choice(uniq, len(uniq), replace=True)
            i = np.concatenate([idx_by[p] for p in pick])
            yb = y[i]
            if yb.min() == yb.max():
                continue
            a_full = auc(yb, sf[i])
            for c in comps:
                diffs[c].append(a_full - auc(yb, e[c].values[i]))
        for c in comps:
            d = np.array(diffs[c]); lo, hi = np.percentile(d, [2.5, 97.5])
            cl_rows.append({'cohort': flag, 'comparison': f'Full - {c}', 'dAUC': auc(y, sf) - auc(y, e[c].values),
                            'ci_low': lo, 'ci_high': hi, 'p_two_sided': two_sided_p(d), 'resamples': 3000})
    return pd.DataFrame(ci_rows), pd.DataFrame(cl_rows)


# ----------------------------------------------------------------------------- 4-6. translation
def translation(tr):
    pillar_rows, diff_rows, be_rows = [], [], []
    cohorts = [('pure', tr[tr['Is_Pure_Callup']]), ('strict', tr[tr['Is_Strict_Franchise']])]
    for lab, d in cohorts:
        rows, ps = [], []
        for k in ['P1', 'P2', 'P3', 'P4']:
            x, y = d[f'Z_{k}_ERL'], d[f'Z_{k}_LEC']
            r, p = pearson(x, y); rho, prho = spearman(x, y); lo, hi = fisher_ci(r, len(d))
            ps.append(p)
            rows.append({'cohort': lab, 'metric': k, 'n': len(d), 'r': r, 'ci_low': lo, 'ci_high': hi, 'p': p,
                         'rho': rho, 'p_rho': prho, 'erl_mean_z': x.mean(), 'lec_mean_z': y.mean(),
                         'change': y.mean() - x.mean()})
        for row, pa in zip(rows, holm(ps)):
            row['p_holm'] = pa
        for name, c in [('Context Skill Only', 'Skill_Only_Z'), ('Full Pipeline', 'Holistic_Impact_Score')]:
            x, y = d[c + '_ERL'], d['Holistic_Impact_Score_LEC']
            r, p = pearson(x, y); rho, prho = spearman(x, y); lo, hi = fisher_ci(r, len(d))
            rows.append({'cohort': lab, 'metric': f'{name} -> LEC composite', 'n': len(d), 'r': r, 'ci_low': lo,
                         'ci_high': hi, 'p': p, 'rho': rho, 'p_rho': prho, 'erl_mean_z': x.mean(),
                         'lec_mean_z': y.mean(), 'change': y.mean() - x.mean(), 'p_holm': np.nan})
        pillar_rows += rows

        for a, b in [('Skill_Only_Z', 'Holistic_Impact_Score'), ('Skill_Only_Z', 'Naive_Box_Comp_Z'),
                     ('Skill_Only_Z', 'League_Wt_Only')]:
            X = d[[a + '_ERL', b + '_ERL', 'Holistic_Impact_Score_LEC']].values
            rng = np.random.default_rng(42); ds = []
            for _ in range(5000):
                s = X[rng.integers(0, len(X), len(X))]
                ds.append(np.corrcoef(s[:, 0], s[:, 2])[0, 1] - np.corrcoef(s[:, 1], s[:, 2])[0, 1])
            ds = np.array(ds); lo, hi = np.percentile(ds, [2.5, 97.5])
            obs = np.corrcoef(X[:, 0], X[:, 2])[0, 1] - np.corrcoef(X[:, 1], X[:, 2])[0, 1]
            diff_rows.append({'cohort': lab, 'comparison': f'r({a}) - r({b})', 'diff': obs, 'ci_low': lo,
                              'ci_high': hi, 'p_two_sided': two_sided_p(ds), 'resamples': 5000})

        for c in ['Holistic_Impact_Score', 'Skill_Only_Z']:
            x, y = d[c + '_ERL'].values, d['Holistic_Impact_Score_LEC'].values
            b1, b0 = np.polyfit(x, y, 1)
            rng = np.random.default_rng(3); be, slopes = [], []
            for _ in range(5000):
                i = rng.integers(0, len(x), len(x)); s1, s0 = np.polyfit(x[i], y[i], 1)
                slopes.append(s1); be.append(-s0 / s1 if s1 > 0 else np.inf)
            be = np.sort(np.array(be))  # resamples with slope <= 0 have no break-even point (+inf)
            lo, hi = be[int(0.025 * (len(be) - 1))], be[int(round(0.975 * (len(be) - 1)))]
            be_rows.append({'cohort': lab, 'predictor': c, 'intercept': b0, 'slope': b1, 'break_even_erl_z': -b0 / b1,
                            'ci_low': lo, 'ci_high': hi if np.isfinite(hi) else 'unbounded', 'share_slope_le_0': float((np.array(slopes) <= 0).mean()),
                            'resamples': 5000})
    return pd.DataFrame(pillar_rows), pd.DataFrame(diff_rows), pd.DataFrame(be_rows)


# ----------------------------------------------------------------------------- 7. OVR bands
def ovr_bands(e):
    z = e.groupby(['Year_ERL', 'Role'])['Holistic_Impact_Score'].transform(lambda s: (s - s.mean()) / s.std())
    e = e.assign(OVR=(62 + 5 * z).clip(40, 85).round())
    e['band'] = pd.cut(e['OVR'], [0, 64.5, 69.5, 74.5, 100], labels=['<65', '65-69', '70-74', '75+'])
    g = e.groupby('band', observed=True).agg(player_seasons=('OVR', 'size'), strict_callups=('Is_Strict_Franchise', 'sum'),
                                             new_callups=('Is_Pure_Callup', 'sum')).reset_index()
    g['strict_rate_pct'] = 100 * g['strict_callups'] / g['player_seasons']
    g['share_of_strict_callups_pct'] = 100 * g['strict_callups'] / g['strict_callups'].sum()
    return g


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.set_option('display.width', 200)
    results = {}
    print('[1/5] Split-half reliability (2026)...')
    results['reliability_split_half'] = split_half_reliability()
    print('[2/5] Building pooled backtest tables...')
    erl_all, trans_all = build_pooled_tables()
    print(f'      {len(erl_all)} ERL player-seasons, {int(erl_all.Is_Strict_Franchise.sum())} call-ups, '
          f'{int(erl_all.Is_Pure_Callup.sum())} new call-ups')
    print('[3/5] Selection uncertainty...')
    results['selection_auc_ci'], results['selection_clustered_bootstrap'] = selection_uncertainty(erl_all)
    print('[4/5] Translation statistics...')
    results['translation_pillars'], results['translation_r_differences'], results['translation_break_even'] = translation(trans_all)
    print('[5/5] OVR bands...')
    results['ovr_band_callup_rates'] = ovr_bands(erl_all)
    for name, df in results.items():
        df.to_csv(os.path.join(OUT_DIR, name + '.csv'), index=False)
        print(f'\n=== {name} ===')
        print(df.round(4).to_string(index=False))
    print(f'\nSaved {len(results)} tables to {OUT_DIR}/')


if __name__ == '__main__':
    main()
