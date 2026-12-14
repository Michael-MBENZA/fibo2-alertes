"""Supports et résistances (docs/03, point 7b), utilisés comme OBSTACLES (point 8).

Zone de résistance = au moins 2 sommets confirmés (H4 ou Daily) à moins de
s × ATR les uns des autres. Pour la vente, mêmes règles avec les creux
(zones de support).

Le robot ne peut utiliser que des sommets déjà confirmés au moment du signal,
et on se limite aux sommets des 300 dernières bougies H4 (même recul que pour
la cascade de GA, point 6).

Les autres confluences du point 7 (cluster, droite de tendance, chandelier)
viendront plus tard : elles ne servent qu'à noter un signal, pas à gérer la position.
"""

import pandas as pd

from fibo.zigzag import CREUX, SOMMET

TOLERANCE_SR = 0.5          # s × ATR
RECUL = pd.Timedelta(hours=4 * 300)


def zones(prix: list, largeur: float) -> list:
    """Regroupe des prix proches : chaque groupe d'au moins 2 prix tenant dans
    `largeur` devient une zone (bas, haut). Les prix sont triés du plus bas au plus haut."""
    prix = sorted(prix)
    resultat, groupe = [], []
    for p in prix:
        if groupe and p - groupe[0] > largeur:
            if len(groupe) >= 2:
                resultat.append((groupe[0], groupe[-1]))
            groupe = []
        groupe.append(p)
    if len(groupe) >= 2:
        resultat.append((groupe[0], groupe[-1]))
    return resultat


def points_connus(listes_points: list, heure_signal, sens: int) -> list:
    """Prix « vus dans le sens du trade » des sommets (achat) ou creux (vente)
    confirmés avant `heure_signal`, dans la fenêtre de recul.

    `listes_points` : liste de (points ZigZag, durée d'une bougie) — par exemple H4 et Daily.
    """
    type_voulu = SOMMET if sens == 1 else CREUX
    prix = []
    for points, duree in listes_points:
        confirme = pd.to_datetime(points["heure_confirmation"]) + duree <= heure_signal
        recent = pd.to_datetime(points["heure"]) >= heure_signal - RECUL
        choisis = points[confirme & recent & (points["type"] == type_voulu)]
        prix += (choisis["prix"] * sens).tolist()
    return prix


def premier_obstacle(prix_vus: list, entree_vue: float, objectif_vu: float, atr: float):
    """Bas (vu) de la première zone de résistance entre l'entrée et l'objectif, ou None."""
    candidates = [bas for bas, _ in zones(prix_vus, TOLERANCE_SR * atr) if entree_vue < bas < objectif_vu]
    return min(candidates) if candidates else None
