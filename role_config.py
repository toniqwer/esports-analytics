import os
import numpy as np
import pandas as pd

DATA_FILE = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
LEAGUE_WEIGHTS_FILE = 'dynamic_league_weights.csv'

ROLE_CONFIGS = {
    'top': {
        'position': 'top',
        'display_name': 'Top Lane',
        'plural_name': 'Top Laners',
        'min_games': 10,
        'shrinkage_c': 18,
        'pillars': {
            'LAN': {'col': 'weighted_laning_score', 'weight': 0.25, 'label': 'Laning'},
            'EFF': {'col': 'weighted_eff_score',    'weight': 0.25, 'label': 'Combat Value'},
            'MAC': {'col': 'weighted_macro_score',  'weight': 0.25, 'label': 'Macro'},
            'SUR': {'col': 'weighted_surv_score',   'weight': 0.25, 'label': 'Survivability'},
        },
    },
    'jng': {
        'position': 'jng',
        'display_name': 'Jungle',
        'plural_name': 'Junglers',
        'min_games': 10,
        'shrinkage_c': 18,
        'pillars': {
            'TMP': {'col': 'weighted_laning_score', 'weight': 0.25, 'label': 'Early Tempo'},
            'EFF': {'col': 'weighted_eff_score',    'weight': 0.25, 'label': 'Combat Value'},
            'OBJ': {'col': 'weighted_macro_score',  'weight': 0.25, 'label': 'Objectives'},
            'SUR': {'col': 'weighted_surv_score',   'weight': 0.25, 'label': 'Survivability'},
        },
    },
    'mid': {
        'position': 'mid',
        'display_name': 'Mid Lane',
        'plural_name': 'Mid Laners',
        'min_games': 10,
        'shrinkage_c': 18,
        'pillars': {
            'LAN': {'col': 'weighted_laning_score', 'weight': 0.25, 'label': 'Laning'},
            'EFF': {'col': 'weighted_eff_score',    'weight': 0.25, 'label': 'Efficiency'},
            'MAC': {'col': 'weighted_macro_score',  'weight': 0.25, 'label': 'Macro'},
            'SUR': {'col': 'weighted_surv_score',   'weight': 0.25, 'label': 'Survivability'},
        },
    },
    'bot': {
        'position': 'bot',
        'display_name': 'Bot Lane',
        'plural_name': 'Bot Laners',
        'min_games': 10,
        'shrinkage_c': 18,
        'pillars': {
            'LAN': {'col': 'weighted_laning_score', 'weight': 0.25, 'label': 'Laning'},
            'EFF': {'col': 'weighted_eff_score',    'weight': 0.25, 'label': 'Damage Eff.'},
            'MAC': {'col': 'weighted_macro_score',  'weight': 0.25, 'label': 'Macro & Siege'},
            'SUR': {'col': 'weighted_surv_score',   'weight': 0.25, 'label': 'Survivability'},
        },
    },
    'sup': {
        'position': 'sup',
        'display_name': 'Support',
        'plural_name': 'Supports',
        'min_games': 10,
        'shrinkage_c': 18,
        'pillars': {
            'RME': {'col': 'weighted_laning_score', 'weight': 0.25, 'label': 'Lane / Roam'},
            'VIS': {'col': 'weighted_eff_score',    'weight': 0.25, 'label': 'Vision'},
            'PLY': {'col': 'weighted_macro_score',  'weight': 0.25, 'label': 'Playmaking'},
            'SUR': {'col': 'weighted_surv_score',   'weight': 0.25, 'label': 'Survivability'},
        },
    },
}


def get_role_config(role: str) -> dict:
    role = role.lower()
    if role not in ROLE_CONFIGS:
        raise ValueError(f"Unsupported role '{role}'. Choose from {list(ROLE_CONFIGS.keys())}")
    return ROLE_CONFIGS[role]


def get_role_output_dir(role: str) -> str:
    out_dir = os.path.join('outputs', role.lower())
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'scouting_cards'), exist_ok=True)
    return out_dir


def load_league_weights():
    """Returns (weights_dict, erl_leagues_set) from dynamic_league_weights.csv."""
    lw = pd.read_csv(LEAGUE_WEIGHTS_FILE)
    league_col = 'domestic_league' if 'domestic_league' in lw.columns else (
        'league' if 'league' in lw.columns else lw.columns[0]
    )
    weight_col = 'Dynamic_Weight' if 'Dynamic_Weight' in lw.columns else (
        'league_weight' if 'league_weight' in lw.columns else lw.columns[1]
    )

    weights = dict(zip(lw[league_col].astype(str), lw[weight_col].astype(float)))
    if 'EM' not in weights:
        weights['EM'] = max(weights.values()) if weights else 1.0

    erl_leagues = set(weights.keys()) | {'EM'}
    return weights, erl_leagues


def compute_weight_components(df: pd.DataFrame, weights: dict):
    """Returns (league_weight, split_relevance, effective_weight) Series."""
    league_w = df['league'].map(weights).fillna(min(weights.values())).astype(float)
    split_rel = pd.Series(1.0, index=df.index, dtype=float)
    if 'split' in df.columns:
        split_str = df['split'].fillna('').astype(str).str.lower()
        is_promo = split_str.str.contains(r'promo|qual|releg|play-in|playin', regex=True)
        split_rel = split_rel.where(~is_promo, 0.50)
    effective_w = league_w * split_rel
    return league_w, split_rel, effective_w


def compute_effective_weights(df: pd.DataFrame, weights: dict) -> pd.Series:
    """Backward-compatible wrapper returning regression sample weights."""
    _, _, effective_w = compute_weight_components(df, weights)
    return effective_w


def apply_asymmetric_weight(raw_scores, league_w, split_rel) -> np.ndarray:
    """Positive scores scale by league_w; negative scores divide by league_w; both scale by split_rel."""
    raw_arr = np.asarray(raw_scores, dtype=float)
    lw_arr = np.asarray(league_w, dtype=float)
    sr_arr = np.asarray(split_rel, dtype=float)
    return np.where(raw_arr >= 0.0, raw_arr * lw_arr, raw_arr / lw_arr) * sr_arr