"""Lecture des bougies et des caractéristiques de l'actif depuis MT5."""

from pathlib import Path

import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:          # serveur Linux (GitHub) : pas de MT5, seules DUREES servent
    mt5 = None

# Unités de temps utilisées par la stratégie FIBO2.0 (docs/04, § 3a)
UNITES = {
    "W1": mt5.TIMEFRAME_W1,
    "D1": mt5.TIMEFRAME_D1,
    "H4": mt5.TIMEFRAME_H4,
    "M15": mt5.TIMEFRAME_M15,
} if mt5 else {}

# Durée d'une bougie, pour repérer les trous dans l'historique
DUREES = {
    "W1": pd.Timedelta(weeks=1),
    "D1": pd.Timedelta(days=1),
    "H4": pd.Timedelta(hours=4),
    "M15": pd.Timedelta(minutes=15),
}


def lire_bougies(symbole: str, unite: str, nombre: int) -> pd.DataFrame:
    """Lit les `nombre` dernières bougies (la plus récente est en cours).

    Les heures sont celles du serveur du broker.
    """
    brut = mt5.copy_rates_from_pos(symbole, UNITES[unite], 0, nombre)
    # MT5 refuse les demandes trop grandes (« Invalid params ») :
    # on redemande avec deux fois moins de bougies, jusqu'à 1 000.
    while (brut is None or len(brut) == 0) and nombre > 1_000:
        nombre //= 2
        brut = mt5.copy_rates_from_pos(symbole, UNITES[unite], 0, nombre)
    if brut is None or len(brut) == 0:
        code, message = mt5.last_error()
        raise RuntimeError(f"Pas de bougies {unite} pour {symbole} ({code} : {message}).")

    bougies = pd.DataFrame(brut)
    bougies["heure"] = pd.to_datetime(bougies["time"], unit="s")
    bougies = bougies.rename(
        columns={
            "open": "ouverture",
            "high": "haut",
            "low": "bas",
            "close": "cloture",
            "tick_volume": "volume_ticks",
        }
    )
    return bougies[["heure", "ouverture", "haut", "bas", "cloture", "volume_ticks", "spread"]]


def sans_bougie_en_cours(bougies: pd.DataFrame) -> pd.DataFrame:
    """Retire la dernière bougie, qui n'est pas encore clôturée."""
    return bougies.iloc[:-1].reset_index(drop=True)


def trous(bougies: pd.DataFrame, unite: str) -> pd.DataFrame:
    """Liste les endroits où il manque des bougies (le Step Index tourne 24 h/24)."""
    ecarts = bougies["heure"].diff()
    masque = ecarts > DUREES[unite]
    return pd.DataFrame(
        {"apres": bougies["heure"].shift(1)[masque], "avant": bougies["heure"][masque], "ecart": ecarts[masque]}
    )


def caracteristiques_actif(symbole: str) -> dict:
    """Caractéristiques lues chez le broker (docs/04, § 3b)."""
    info = mt5.symbol_info(symbole)
    if info is None:
        raise RuntimeError(f"Actif introuvable : {symbole}")
    return {
        "symbole": info.name,
        "description": info.description,
        "taille_point": info.point,
        "decimales": info.digits,
        "valeur_tick": info.trade_tick_value,
        "taille_tick": info.trade_tick_size,
        "taille_contrat": info.trade_contract_size,
        "volume_min": info.volume_min,
        "volume_max": info.volume_max,
        "pas_volume": info.volume_step,
        "distance_stop_min_points": info.trade_stops_level,
        "spread_actuel_points": info.spread,
        "mode_remplissage": info.filling_mode,
    }


def enregistrer_csv(bougies: pd.DataFrame, dossier: Path, symbole: str, unite: str) -> Path:
    """Enregistre les bougies dans `dossier`, par exemple `Step_Index_H4.csv`."""
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{symbole.replace(' ', '_')}_{unite}.csv"
    bougies.to_csv(chemin, index=False)
    return chemin
