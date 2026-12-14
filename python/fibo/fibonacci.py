"""Zones de Fibonacci : Golden Areas en cascade sur H4 (docs/03, points 3, 6 et 10).

Les règles sont écrites pour l'ACHAT : H est un sommet, L1, L2, L3 sont des
creux de plus en plus bas. Pour la VENTE tout est symétrique : H est un creux,
L1, L2, L3 des sommets de plus en plus hauts. Le code utilise `sens` :
+1 = achat, -1 = vente. Un « prix vu dans le sens du trade » vaut prix × sens,
ce qui permet d'écrire une seule fois chaque règle.

Un SCÉNARIO commence quand un point H est confirmé par le ZigZag H4, et se
suit ensuite bougie H4 par bougie H4 (clôtures uniquement) :
- la GA active est la première de la cascade ;
- une clôture au-delà de son 0,618 l'abandonne → GA suivante ;
- fin du scénario : clôture au-delà du « dernier creux utilisé », c'est-à-dire
  le creux de départ de la GA la plus profonde de la cascade,
  nouveau plus haut au-delà de H, plus de GA, ou nouveau point H confirmé.
"""

from dataclasses import dataclass, field

import pandas as pd

from fibo.zigzag import CREUX, SOMMET

NIVEAUX = (0.236, 0.382, 0.5, 0.618, 0.786, 1.0)

M_IMPULSION = 4.0          # point 3 : impulsion L1 → H d'au moins 4 × ATR(H4)
NOMBRE_MAX_GA = 3          # point 6
RECUL_MAX_BOUGIES = 300    # point 6 : recul maximal pour chercher L2 et L3
MARGE_STOP = 0.1           # point 10 : stop = 0,786 − 0,1 × ATR(H4)

# Raisons de fin d'un scénario
FIN_NOUVEL_EXTREME = "nouveau plus haut au-delà de H"
FIN_SOUS_ORIGINE = "clôture au-delà du creux de départ"
FIN_PLUS_DE_GA = "toutes les GA abandonnées"
FIN_NOUVEAU_H = "nouveau H confirmé"
FIN_DONNEES = "fin des données"


def niveau(h: float, l: float, x: float) -> float:
    """Retracement x du mouvement L → H (fonctionne dans les deux sens)."""
    return h - x * (h - l)


@dataclass
class GoldenArea:
    numeros: list          # [1], [2], [1, 2] si fusionnées…
    origine: float         # L : le creux (ou sommet) de départ du mouvement
    haut_zone: float       # niveau 0,5 (le bord le plus proche de H)
    bas_zone: float        # niveau 0,618 (le bord le plus profond)
    niveau_786: float
    stop: float            # niveau 0,786 moins la marge


@dataclass
class Scenario:
    sens: int              # +1 achat, -1 vente
    indice_h: int          # bougie H4 du point H
    prix_h: float
    indice_debut: int      # bougie H4 dont la clôture a confirmé H
    atr: float             # ATR(H4) à la confirmation
    gas: list = field(default_factory=list)


def _cascade(points: pd.DataFrame, j_h: int, sens: int, atr: float) -> list:
    """GA1 à GA3 pour le point H situé à la ligne j_h du ZigZag."""
    h = points.loc[j_h]
    type_origine = CREUX if sens == 1 else SOMMET
    origines = []
    for j in range(j_h - 1, -1, -1):
        p = points.loc[j]
        if h["indice"] - p["indice"] > RECUL_MAX_BOUGIES:
            break
        if p["type"] != type_origine:
            continue
        # L1 = le point juste avant H ; ensuite, chaque L doit être plus profond que le précédent
        if not origines or p["prix"] * sens < origines[-1] * sens:
            origines.append(p["prix"])
        if len(origines) == NOMBRE_MAX_GA:
            break

    gas = []
    for numero, l in enumerate(origines, start=1):
        n786 = niveau(h["prix"], l, 0.786)
        gas.append(GoldenArea([numero], l, niveau(h["prix"], l, 0.5), niveau(h["prix"], l, 0.618),
                              n786, n786 - sens * MARGE_STOP * atr))
    return _fusionner(gas, sens)


def _fusionner(gas: list, sens: int) -> list:
    """Fusionne les GA qui se chevauchent. La zone fusionnée garde le bord haut
    de la première et, pour tout le reste (0,618, 0,786, stop, origine), la plus profonde."""
    fusion = []
    for ga in gas:
        if fusion and ga.haut_zone * sens >= fusion[-1].bas_zone * sens:   # chevauchement
            prec = fusion[-1]
            fusion[-1] = GoldenArea(prec.numeros + ga.numeros, ga.origine, prec.haut_zone,
                                    ga.bas_zone, ga.niveau_786, ga.stop)
        else:
            fusion.append(ga)
    return fusion


def scenarios(points: pd.DataFrame, sens_voulu: int | None = None) -> list:
    """Tous les scénarios valides (point 3 + point 6), du plus ancien au plus récent."""
    points = points.reset_index(drop=True)
    resultat = []
    for j in range(1, len(points)):
        p = points.loc[j]
        sens = 1 if p["type"] == SOMMET else -1
        if sens_voulu is not None and sens != sens_voulu:
            continue
        impulsion = abs(p["prix"] - points.loc[j - 1, "prix"])
        if impulsion < M_IMPULSION * p["atr_confirmation"]:
            continue
        gas = _cascade(points, j, sens, p["atr_confirmation"])
        if gas:
            resultat.append(Scenario(sens, int(p["indice"]), float(p["prix"]),
                                     int(p["indice_confirmation"]), float(p["atr_confirmation"]), gas))
    return resultat


def suivre(scenario: Scenario, bougies: pd.DataFrame, indice_fin_max: int | None = None) -> pd.DataFrame:
    """Suit un scénario bougie H4 par bougie H4, à partir de la confirmation de H.

    Renvoie une ligne par bougie : `ga_active` (rang dans la liste, ou None),
    `touchee` (la bougie a atteint le niveau 0,5 de la GA active) et, sur la
    dernière ligne, `fin` = la raison de la fin du scénario.
    """
    s = scenario.sens
    haut, bas, cloture = bougies["haut"].to_numpy(), bougies["bas"].to_numpy(), bougies["cloture"].to_numpy()
    fin_max = len(bougies) - 1 if indice_fin_max is None else min(indice_fin_max, len(bougies) - 1)
    lignes = []
    rang = 0
    for i in range(scenario.indice_debut, fin_max + 1):
        extreme_vu = haut[i] * s if s == 1 else -bas[i]          # le plus haut, vu dans le sens du trade
        cloture_vue = cloture[i] * s
        # Abandon des GA dépassées par la clôture (on peut en sauter plusieurs d'un coup)
        while rang < len(scenario.gas) and cloture_vue < scenario.gas[rang].bas_zone * s:
            rang += 1
        ga = scenario.gas[rang] if rang < len(scenario.gas) else None
        fin = None
        if i > scenario.indice_debut and extreme_vu > scenario.prix_h * s:
            fin = FIN_NOUVEL_EXTREME
        elif cloture_vue < scenario.gas[-1].origine * s:      # « dernier creux utilisé » = le plus profond
            fin = FIN_SOUS_ORIGINE
        elif ga is None:
            fin = FIN_PLUS_DE_GA
        touchee = ga is not None and fin is None and (bas[i] * s if s == 1 else -haut[i]) <= ga.haut_zone * s
        lignes.append({"indice": i, "ga_active": None if fin else rang, "touchee": touchee, "fin": fin})
        if fin:
            break
    else:
        if not lignes:
            return pd.DataFrame(columns=["indice", "ga_active", "touchee", "fin"])
        lignes[-1]["fin"] = FIN_NOUVEAU_H if indice_fin_max is not None and fin_max == indice_fin_max else FIN_DONNEES
    return pd.DataFrame(lignes)


def suivre_tous(liste: list, bougies: pd.DataFrame) -> list:
    """Suit chaque scénario jusqu'à sa fin ou jusqu'à la confirmation du H suivant de même sens."""
    suivis = []
    for k, sc in enumerate(liste):
        suivant = next((x for x in liste[k + 1:] if x.sens == sc.sens), None)
        limite = suivant.indice_debut - 1 if suivant else None
        suivis.append(suivre(sc, bougies, limite))
    return suivis
