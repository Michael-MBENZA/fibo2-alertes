"""ZigZag fondé sur l'ATR (docs/03, point 1).

Règle :
- on suit le plus haut atteint depuis le dernier creux ; dès qu'une bougie
  CLÔTURE plus bas que ce plus haut moins k × ATR, ce plus haut devient un
  sommet confirmé ;
- même principe à l'envers pour un creux confirmé ;
- sommets et creux alternent toujours.

Chaque point est daté deux fois :
- `indice` / `heure` : la bougie où se trouve le sommet ou le creux ;
- `indice_confirmation` / `heure_confirmation` : la bougie dont la clôture l'a
  confirmé. Le robot ne « voit » le point qu'à partir de cette bougie.
  C'est ce qui évite de tricher avec le futur dans les tests.
"""

import numpy as np
import pandas as pd

from fibo.indicateurs import PERIODE_ATR, atr

# Sensibilité k par unité de temps (docs/03, point 1)
K_PAR_UNITE = {"W1": 1.5, "H4": 2.0, "M15": 1.5}

SOMMET = "sommet"
CREUX = "creux"

COLONNES = ["indice", "heure", "type", "prix", "indice_confirmation", "heure_confirmation", "atr_confirmation"]


def zigzag(bougies: pd.DataFrame, k: float, periode_atr: int = PERIODE_ATR) -> pd.DataFrame:
    """Renvoie les sommets et creux confirmés, du plus ancien au plus récent."""
    haut = bougies["haut"].to_numpy(dtype=float)
    bas = bougies["bas"].to_numpy(dtype=float)
    cloture = bougies["cloture"].to_numpy(dtype=float)
    valeurs_atr = atr(bougies, periode_atr).to_numpy()
    heures = bougies["heure"].to_numpy() if "heure" in bougies else np.arange(len(bougies))

    points = []

    def ajouter(type_point, i_point, prix, i_conf):
        points.append((i_point, heures[i_point], type_point, prix, i_conf, heures[i_conf], valeurs_atr[i_conf]))

    debut = int(np.argmax(~np.isnan(valeurs_atr))) if np.any(~np.isnan(valeurs_atr)) else len(bougies)
    if debut >= len(bougies):
        return pd.DataFrame(columns=COLONNES)

    # Au départ, on ne sait pas encore si on cherche un sommet ou un creux :
    # on suit les deux, et le premier confirmé décide.
    cherche = None
    i_max, i_min = debut, debut

    for i in range(debut, len(bougies)):
        seuil = k * valeurs_atr[i]

        if cherche is None:
            if haut[i] > haut[i_max]:
                i_max = i
            if bas[i] < bas[i_min]:
                i_min = i
            if cloture[i] < haut[i_max] - seuil:
                ajouter(SOMMET, i_max, haut[i_max], i)
                cherche = CREUX
                i_min = i_max + int(np.argmin(bas[i_max:i + 1]))
            elif cloture[i] > bas[i_min] + seuil:
                ajouter(CREUX, i_min, bas[i_min], i)
                cherche = SOMMET
                i_max = i_min + int(np.argmax(haut[i_min:i + 1]))

        elif cherche == SOMMET:
            if haut[i] > haut[i_max]:
                i_max = i
            if cloture[i] < haut[i_max] - seuil:
                ajouter(SOMMET, i_max, haut[i_max], i)
                cherche = CREUX
                i_min = i_max + int(np.argmin(bas[i_max:i + 1]))

        else:  # cherche == CREUX
            if bas[i] < bas[i_min]:
                i_min = i
            if cloture[i] > bas[i_min] + seuil:
                ajouter(CREUX, i_min, bas[i_min], i)
                cherche = SOMMET
                i_max = i_min + int(np.argmax(haut[i_min:i + 1]))

    return pd.DataFrame(points, columns=COLONNES)


def points_connus_a(points: pd.DataFrame, indice_bougie: int) -> pd.DataFrame:
    """Points déjà confirmés quand la bougie `indice_bougie` vient de clôturer."""
    return points[points["indice_confirmation"] <= indice_bougie]
