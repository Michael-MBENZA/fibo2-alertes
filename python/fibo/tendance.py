"""Tendance selon la théorie de Dow (docs/03, point 2).

Règle :
- hausse claire : les n derniers sommets confirmés sont chacun plus hauts que
  le précédent, ET les n derniers creux aussi ;
- baisse claire : l'inverse ;
- sinon : range, pas de trade.

Avec n = 2, il faut donc 3 sommets montants et 3 creux montants (2 hausses
successives de chaque côté). Le filtre ADX prévu en option est désactivé
au départ, comme décidé à l'étape 3 : il n'est pas codé ici.
"""

import pandas as pd

from fibo.zigzag import CREUX, SOMMET

N_PAR_DEFAUT = 2

HAUSSE = "hausse"
BAISSE = "baisse"
RANGE = "range"


def _monte(prix: list, n: int) -> bool:
    """Vrai si les n dernières valeurs sont chacune plus hautes que la précédente."""
    if len(prix) < n + 1:
        return False
    derniers = prix[-(n + 1):]
    return all(b > a for a, b in zip(derniers, derniers[1:]))


def _descend(prix: list, n: int) -> bool:
    if len(prix) < n + 1:
        return False
    derniers = prix[-(n + 1):]
    return all(b < a for a, b in zip(derniers, derniers[1:]))


def tendance_des_points(points: pd.DataFrame, n: int = N_PAR_DEFAUT) -> str:
    """Tendance donnée par une liste de sommets/creux déjà confirmés."""
    sommets = points.loc[points["type"] == SOMMET, "prix"].tolist()
    creux = points.loc[points["type"] == CREUX, "prix"].tolist()
    if _monte(sommets, n) and _monte(creux, n):
        return HAUSSE
    if _descend(sommets, n) and _descend(creux, n):
        return BAISSE
    return RANGE


def tendance_par_bougie(nombre_bougies: int, points: pd.DataFrame, n: int = N_PAR_DEFAUT) -> pd.Series:
    """Tendance connue à la clôture de chaque bougie (sans regarder le futur).

    La tendance ne peut changer qu'au moment où un nouveau point est confirmé :
    on la recalcule à chaque confirmation, puis on la prolonge jusqu'à la suivante.
    """
    points = points.sort_values("indice_confirmation").reset_index(drop=True)
    sommets, creux, changements = [], [], {}
    for type_point, prix, i_conf in zip(points["type"], points["prix"], points["indice_confirmation"]):
        (sommets if type_point == SOMMET else creux).append(prix)
        if _monte(sommets, n) and _monte(creux, n):
            changements[int(i_conf)] = HAUSSE
        elif _descend(sommets, n) and _descend(creux, n):
            changements[int(i_conf)] = BAISSE
        else:
            changements[int(i_conf)] = RANGE
    resultat = pd.Series(changements, dtype=object).reindex(range(nombre_bougies)).ffill().fillna(RANGE)
    return resultat.rename("tendance")
