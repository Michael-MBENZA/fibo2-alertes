"""Clusters de Fibonacci (même définition que l'indicateur Fibo2_Zones).

Un cluster = 3 niveaux (0,236 à 1), un venant de chacun des Fibonacci L1 → H,
L2 → H et L3 → H, serrés dans une bande de 0,3 × ATR. Tout est « vu dans le
sens du trade » (prix × sens), comme dans fibo.fibonacci.
"""

from itertools import product

from fibo.fibonacci import NIVEAUX, NOMBRE_MAX_GA, RECUL_MAX_BOUGIES
from fibo.zigzag import CREUX, SOMMET

LARGEUR = 0.3       # × ATR


def origines(points, sc) -> list:
    """L1, L2, L3 (avant fusion des GA), vus dans le sens du trade."""
    s, res = sc.sens, []
    for p in points[points["indice"] < sc.indice_h].iloc[::-1].itertuples():
        if sc.indice_h - p.indice > RECUL_MAX_BOUGIES:
            break
        if p.type == (CREUX if s == 1 else SOMMET) and (not res or p.prix * s < res[-1]):
            res.append(p.prix * s)
        if len(res) == NOMBRE_MAX_GA:
            break
    return res


def clusters(h: float, ls: list, atr: float) -> list:
    """Liste de [bas, haut, nombre de combinaisons], prix vus ; vide s'il manque un L."""
    bandes = []
    if len(ls) < 3:
        return bandes
    for trio in product(NIVEAUX, repeat=3):
        x = [h - n * (h - l) for n, l in zip(trio, ls)]
        lo, hi = min(x), max(x)
        if hi - lo > LARGEUR * atr:
            continue
        for k in bandes:
            if lo <= k[1] and hi >= k[0]:
                k[0], k[1], k[2] = min(k[0], lo), max(k[1], hi), k[2] + 1
                break
        else:
            bandes.append([lo, hi, 1])
    return bandes
