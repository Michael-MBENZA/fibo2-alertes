"""Indicateurs utilisés par la stratégie FIBO2.0 (docs/03, points 0 et 5).

Les formules reproduisent celles de MetaTrader 5, pour que le laboratoire
Python et le robot MQL5 donnent les mêmes valeurs :
- ATR : moyenne SIMPLE du « true range » (c'est ainsi que MT5 calcule iATR) ;
- RSI : lissage de Wilder, la première valeur étant une moyenne simple (iRSI) ;
- TDI : construit à partir du RSI avec des moyennes simples et un écart-type
  « population » (comme les bandes de Bollinger de MT5).

Toutes les fonctions prennent un tableau de bougies (colonnes `haut`, `bas`,
`cloture`) et renvoient une série alignée sur ces bougies. Les premières
valeurs, pas encore calculables, valent NaN.
"""

import numpy as np
import pandas as pd

PERIODE_ATR = 14
PERIODE_RSI = 14

# Réglages standards du TDI (docs/03, point 5b)
TDI_PERIODE_RSI = 13
TDI_LIGNE_RAPIDE = 2
TDI_LIGNE_LENTE = 7
TDI_PERIODE_BANDES = 34
TDI_ECARTS_TYPES = 1.6185


def true_range(bougies: pd.DataFrame) -> pd.Series:
    """Plus grande des trois distances : haut-bas, |haut - clôture précédente|, |bas - clôture précédente|."""
    cloture_prec = bougies["cloture"].shift(1)
    tr = pd.concat(
        [
            bougies["haut"] - bougies["bas"],
            (bougies["haut"] - cloture_prec).abs(),
            (bougies["bas"] - cloture_prec).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Première bougie : pas de clôture précédente, on garde haut - bas (comme MT5)
    tr.iloc[0] = bougies["haut"].iloc[0] - bougies["bas"].iloc[0]
    return tr


def atr(bougies: pd.DataFrame, periode: int = PERIODE_ATR) -> pd.Series:
    """Average True Range : moyenne simple du true range sur `periode` bougies."""
    return true_range(bougies).rolling(periode).mean().rename("atr")


def rsi(cloture: pd.Series, periode: int = PERIODE_RSI) -> pd.Series:
    """RSI de Wilder, identique au iRSI de MT5."""
    valeurs = cloture.to_numpy(dtype=float)
    resultat = np.full(len(valeurs), np.nan)
    if len(valeurs) <= periode:
        return pd.Series(resultat, index=cloture.index, name="rsi")

    variations = np.diff(valeurs)
    hausses = np.where(variations > 0, variations, 0.0)
    baisses = np.where(variations < 0, -variations, 0.0)

    # Première valeur : moyenne simple des `periode` premières variations
    moy_hausse = hausses[:periode].mean()
    moy_baisse = baisses[:periode].mean()
    resultat[periode] = _rsi_depuis_moyennes(moy_hausse, moy_baisse)

    # Ensuite : lissage de Wilder
    for i in range(periode, len(variations)):
        moy_hausse = (moy_hausse * (periode - 1) + hausses[i]) / periode
        moy_baisse = (moy_baisse * (periode - 1) + baisses[i]) / periode
        resultat[i + 1] = _rsi_depuis_moyennes(moy_hausse, moy_baisse)

    return pd.Series(resultat, index=cloture.index, name="rsi")


def _rsi_depuis_moyennes(moy_hausse: float, moy_baisse: float) -> float:
    if moy_baisse == 0:
        return 100.0 if moy_hausse > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + moy_hausse / moy_baisse)


def tdi(cloture: pd.Series) -> pd.DataFrame:
    """Traders Dynamic Index.

    Colonnes :
    - `rsi`            : RSI 13 de la clôture ;
    - `ligne_rapide`   : moyenne simple 2 du RSI (le signal d'entrée) ;
    - `ligne_lente`    : moyenne simple 7 du RSI ;
    - `ligne_centrale` : moyenne simple 34 du RSI ;
    - `bande_haute`, `bande_basse` : ligne centrale ± 1,6185 écart-type (34).
    """
    r = rsi(cloture, TDI_PERIODE_RSI)
    centrale = r.rolling(TDI_PERIODE_BANDES).mean()
    ecart = r.rolling(TDI_PERIODE_BANDES).std(ddof=0)
    return pd.DataFrame(
        {
            "rsi": r,
            "ligne_rapide": r.rolling(TDI_LIGNE_RAPIDE).mean(),
            "ligne_lente": r.rolling(TDI_LIGNE_LENTE).mean(),
            "ligne_centrale": centrale,
            "bande_haute": centrale + TDI_ECARTS_TYPES * ecart,
            "bande_basse": centrale - TDI_ECARTS_TYPES * ecart,
        }
    )


def croise_vers_le_haut(rapide: pd.Series, reference: pd.Series) -> pd.Series:
    """Vrai sur la bougie où `rapide` passe de « en dessous ou égal » à « au-dessus » de `reference`."""
    dessus = rapide > reference
    dessus_avant = rapide.shift(1) > reference.shift(1)
    return (dessus & ~dessus_avant & rapide.shift(1).notna() & reference.shift(1).notna()).rename("croisement_haut")


def croise_vers_le_bas(rapide: pd.Series, reference: pd.Series) -> pd.Series:
    """Vrai sur la bougie où `rapide` passe de « au-dessus ou égal » à « en dessous » de `reference`."""
    dessous = rapide < reference
    dessous_avant = rapide.shift(1) < reference.shift(1)
    return (dessous & ~dessous_avant & rapide.shift(1).notna() & reference.shift(1).notna()).rename("croisement_bas")
