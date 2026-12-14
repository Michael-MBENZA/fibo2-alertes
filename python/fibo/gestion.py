"""Gestion d'une position ouverte (docs/04, § 7 ; docs/03, points 8, 9 et 10).

En pourcentage de la position de départ :
| événement                           | action                                   | total fermé |
| +30 points                          | stop au prix d'entrée, fermer 25 %       | 25 %        |
| premier obstacle                    | fermer 25 %                              | 50 %        |
| objectif = (H + B) / 2              | fermer 25 % (50 % s'il n'y a pas d'obstacle) | 75 %    |
| reste                               | 25 % courent, stop au prix d'entrée      | —           |
Stop dynamique : AVANT le break-even, une clôture M15 sous le 0,618 de la GA
ferme toute la position.

Simulation bougie M15 par bougie M15, tout « vu dans le sens du trade ».
Dans une même bougie, on regarde d'abord le stop (prudent), puis break-even,
obstacle, objectif (touchés par les mèches), puis le stop dynamique (clôture).
"""

from dataclasses import dataclass, field

SEUIL_BREAK_EVEN = 3.0      # 30 points du Step Index (1 point = 0,1)
SPREAD = 0.1                # coût d'un trade : 1 point
DUREE_MAX = 2000            # bougies M15 (~3 semaines) : limite du test pour les 25 % qui courent


@dataclass
class Resultat:
    r: float                         # gain total divisé par le risque de départ (spread déduit)
    sorties: list = field(default_factory=list)   # (raison, part, prix vu)
    duree_bougies: int = 0


def gerer(o, haut, bas, clo, i_entree, entree, stop, objectif, n618, obstacle=None,
          break_even=True, seuil_be=SEUIL_BREAK_EVEN, duree_max=DUREE_MAX, spread=SPREAD) -> Resultat | None:
    """Tous les prix et tableaux sont « vus dans le sens du trade » (achat)."""
    if not (stop < entree < objectif):
        return None
    risque = entree - stop
    reste, gain, sorties = 1.0, 0.0, []
    be_fait, obstacle_fait, objectif_fait = False, obstacle is None, False

    def fermer(part, prix, raison):
        nonlocal reste, gain
        part = min(part, reste)
        if part > 0:
            gain += part * (prix - entree)
            reste -= part
            sorties.append((raison, part, prix))

    fin = min(len(o), i_entree + duree_max)
    i = i_entree
    for i in range(i_entree, fin):
        if bas[i] <= stop:
            fermer(reste, min(stop, o[i]), "stop au prix d'entrée" if be_fait or objectif_fait else "stop 0,786")
            break
        if break_even and not be_fait and haut[i] >= entree + seuil_be:
            fermer(0.25, entree + seuil_be, "break-even")
            stop, be_fait = entree, True
        if not obstacle_fait and haut[i] >= obstacle:
            fermer(0.25, obstacle, "obstacle")
            obstacle_fait = True
        if not objectif_fait and haut[i] >= objectif:
            # Sans break-even ni obstacle avant, on complète pour atteindre 75 % fermés au total
            fermer(reste - 0.25, objectif, "objectif")
            objectif_fait = True
            stop = max(stop, entree)
        if not be_fait and not objectif_fait and clo[i] < n618:
            fermer(reste, clo[i], "stop dynamique")
            break
        if reste <= 1e-9:
            break
    if reste > 1e-9:
        fermer(reste, clo[i], "fin du test")
    return Resultat((gain - spread) / risque, sorties, i - i_entree + 1)


def vues(m15, sens: int):
    """Tableaux M15 vus dans le sens du trade : ouverture, haut, bas, clôture."""
    if sens == 1:
        return (m15["ouverture"].to_numpy(), m15["haut"].to_numpy(), m15["bas"].to_numpy(), m15["cloture"].to_numpy())
    return (-m15["ouverture"].to_numpy(), -m15["bas"].to_numpy(), -m15["haut"].to_numpy(), -m15["cloture"].to_numpy())
