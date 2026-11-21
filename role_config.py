import os
import pandas as pd

DATA_FILE = '2026_LoL_esports_match_data_from_OraclesElixir.csv'
LEAGUE_WEIGHTS_FILE = 'dynamic_league_weights.csv'

ROLE_CONFIGS = {
    'top': {
        'position': 'top',
        'display_name': 'Top Lane',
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
        'min_games': 10,
        'shrinkage_c': 18,
        'pillars': {
            'TMP': {'col': 'weighted_laning_score', 'weight': 0.25, 'label': 'Early Tempo'},
            'EFF': {'col': 'weighted_eff_score',    'weight': 0.20, 'label': 'Combat Value'},
            'OBJ': {'col': 'weighted_macro_score',  'weight': 0.35, 'label': 'Objectives'},
            'SUR': {'col': 'weighted_surv_score',   'weight': 0.20, 'label': 'Survivability'},
        },
    },
    'mid': {
        'position': 'mid',
        'display_name': 'Mid Lane',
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
        'min_games': 10,
        'shrinkage_c': 18,
        'pillars': {
            'LAN': {'col': 'weighted_laning_score', 'weight': 0.20, 'label': 'Laning'},
            'EFF': {'col': 'weighted_eff_score',    'weight': 0.35, 'label': 'Damage Eff.'},
            'MAC': {'col': 'weighted_macro_score',  'weight': 0.20, 'label': 'Macro'},
            'SUR': {'col': 'weighted_surv_score',   'weight': 0.25, 'label': 'Survivability'},
        },
    },
    'sup': {
        'position': 'sup',
        'display_name': 'Support',
        'min_games': 10,
        'shrinkage_c': 18,
        'pillars': {
            'RME': {'col': 'weighted_laning_score', 'weight': 0.20, 'label': 'Lane / Roam'},
            'VIS': {'col': 'weighted_eff_score',    'weight': 0.30, 'label': 'Vision'},
            'PLY': {'col': 'weighted_macro_score',  'weight': 0.30, 'label': 'Playmaking'},
            'SUR': {'col': 'weighted_surv_score',   'weight': 0.20, 'label': 'Survivability'},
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


def compute_effective_weights(df: pd.DataFrame, weights: dict) -> pd.Series:
    """Applies dynamic league weight and 50% penalty on promotion/qualifier splits."""
    base_w = df['league'].map(weights).fillna(min(weights.values()))
    if 'split' in df.columns:
        split_str = df['split'].fillna('').astype(str).str.lower()
        is_promo = split_str.str.contains(r'promo|qual|releg|play-in|playin', regex=True)
        base_w = base_w.where(~is_promo, base_w * 0.50)
    return base_w