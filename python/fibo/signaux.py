"""Signaux d'entrée en M15 dans une Golden Area H4 (docs/03, points 4 mode B et 5).

Pour chaque scénario H4 (fibo.fibonacci), on parcourt les bougies M15 :
1. la GA active est celle connue à la dernière clôture H4 ;
2. le prix « entre » dans la GA : une bougie M15 touche son niveau 0,5 ;
3. on attend l'un des signaux :
   - 5a + 5b : divergence RSI(14) entre deux creux M15 C1 et C2, puis la ligne
     rapide du TDI croise la ligne centrale vers le haut ;
   - 5c : double creux ou épaule-tête-épaule inversée, puis clôture M15
     au-dessus de la ligne de cou ;
4. entrée au marché à l'ouverture de la bougie M15 suivante.
Au plus un signal par GA. Les creux comptés doivent être dans la GA ou
juste en dessous (jusqu'au 0,786) et formés après le sommet H.

Comme dans fibo.fibonacci, tout est écrit pour l'achat et la vente est
traitée « en miroir » : prix × sens, et RSI vu comme 100 − RSI.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fibo.donnees import DUREES
from fibo.fibonacci import FIN_DONNEES
from fibo.indicateurs import atr, croise_vers_le_haut, rsi, tdi
from fibo.zigzag import CREUX, K_PAR_UNITE, SOMMET, zigzag

ECART_RSI_MIN = 2.0                      # d
DISTANCE_CREUX = (5, 60)                 # bougies M15 entre C1 et C2
TOLERANCE_DOUBLE_CREUX = 0.5             # t × ATR(M15)

DIVERGENCE = "divergence + TDI"
DOUBLE_CREUX = "double creux"
ETE_INVERSEE = "épaule-tête-épaule inversée"


@dataclass
class Signal:
    sens: int
    type: str
    rang_ga: int               # 0 = première GA de la liste du scénario
    indice_signal: int         # bougie M15 dont la clôture donne le signal
    indice_entree: int         # bougie M15 suivante (entrée à son ouverture)
    prix_entree: float
    stop: float
    prix_h: float
    prix_b: float              # plus bas (achat) atteint depuis H jusqu'au signal
    indice_h4_h: int


class PreparationM15:
    """Calculs M15 faits une seule fois, puis vus « en miroir » pour chaque sens."""

    def __init__(self, m15: pd.DataFrame):
        self.heures = m15["heure"].to_numpy()
        self.atr = atr(m15).to_numpy()
        points = zigzag(m15, K_PAR_UNITE["M15"])
        r = rsi(m15["cloture"]).to_numpy()
        t = tdi(m15["cloture"])
        self.vues = {}
        for sens in (1, -1):
            vue = {
                "ouverture": m15["ouverture"].to_numpy() * sens,
                "bas": (m15["bas"] if sens == 1 else -m15["haut"]).to_numpy(),
                "haut": (m15["haut"] if sens == 1 else -m15["bas"]).to_numpy(),
                "cloture": m15["cloture"].to_numpy() * sens,
                "rsi": r if sens == 1 else 100 - r,
                "croisement": croise_vers_le_haut(t["ligne_rapide"] * sens + (0 if sens == 1 else 100),
                                                  t["ligne_centrale"] * sens + (0 if sens == 1 else 100)).to_numpy(),
            }
            type_creux = CREUX if sens == 1 else SOMMET
            pts = points.assign(prix_vu=points["prix"] * sens)
            # Pour chaque bougie de confirmation : le creux confirmé et le sommet qui le précède
            vue["creux_par_confirmation"] = {}
            precedent = None
            for p in pts.itertuples():
                if p.type == type_creux:
                    vue["creux_par_confirmation"][p.indice_confirmation] = (p.indice, p.prix_vu, precedent)
                else:
                    precedent = p.prix_vu
            self.vues[sens] = vue


def _ga_par_bougie_m15(prep, scenario, suivi, h4):
    """Rang de la GA active pour chaque bougie M15 (ou -1), d'après les clôtures H4."""
    cloture_h4 = (h4["heure"].iloc[suivi["indice"]] + DUREES["H4"]).to_numpy()
    etat = suivi["ga_active"].fillna(-1).astype(int).to_numpy()
    debut = np.searchsorted(prep.heures, cloture_h4[0])
    fin = np.searchsorted(prep.heures, cloture_h4[-1])          # la dernière clôture H4 termine tout
    if suivi["fin"].iloc[-1] == FIN_DONNEES:                    # scénario toujours en cours (direct) :
        fin = len(prep.heures)                                  # la GA reste active après la dernière clôture
    j = np.arange(debut, fin)
    k = np.searchsorted(cloture_h4, prep.heures[j], side="right") - 1
    return debut, etat[k]


def signaux_du_scenario(prep: PreparationM15, scenario, suivi: pd.DataFrame, h4: pd.DataFrame) -> list:
    s = scenario.sens
    v = prep.vues[s]
    if suivi.empty:
        return []
    debut, rangs = _ga_par_bougie_m15(prep, scenario, suivi, h4)
    heure_h = h4["heure"].iloc[scenario.indice_h]
    j_h = np.searchsorted(prep.heures, np.datetime64(heure_h))
    prix_h = scenario.prix_h * s

    resultat = []
    creux_zone = []           # (indice, prix vu, sommet précédent vu) des creux dans la zone de la GA active
    rang_courant, touchee, divergence, lignes_de_cou, deja_signal = None, False, False, [], set()
    plus_bas = np.min(v["bas"][j_h:debut]) if debut > j_h else np.inf

    for pas, rang in enumerate(rangs):
        j = debut + pas
        plus_bas = min(plus_bas, v["bas"][j])
        if rang < 0:
            continue
        if rang != rang_courant:                              # nouvelle GA active : on repart de zéro
            rang_courant, touchee, divergence, lignes_de_cou, creux_zone = rang, False, False, [], []
        ga = scenario.gas[rang]
        haut_zone, n786 = ga.haut_zone * s, ga.niveau_786 * s
        if v["bas"][j] <= haut_zone:
            touchee = True

        nouveau = v["creux_par_confirmation"].get(j)
        if nouveau and nouveau[0] >= j_h and n786 <= nouveau[1] <= haut_zone:
            creux_zone.append(nouveau)
            divergence = divergence or _divergence(creux_zone, v["rsi"])
            ligne = _ligne_de_cou(creux_zone, prep.atr[j])
            if ligne:
                lignes_de_cou.append(ligne)

        if not touchee or rang in deja_signal or j + 1 >= len(prep.heures):
            continue
        type_signal = None
        if divergence and v["croisement"][j]:
            type_signal = DIVERGENCE
        else:
            for nom, niveau_cou in lignes_de_cou:
                if v["cloture"][j] > niveau_cou:
                    type_signal = nom
                    break
        if type_signal:
            deja_signal.add(rang)
            resultat.append(Signal(s, type_signal, rang, j, j + 1, v["ouverture"][j + 1] * s, ga.stop,
                                   scenario.prix_h, plus_bas * s, scenario.indice_h))
    return resultat


def _divergence(creux_zone, rsi_vu) -> bool:
    if len(creux_zone) < 2:
        return False
    (i1, p1, _), (i2, p2, _) = creux_zone[-2], creux_zone[-1]
    return (p2 < p1 and rsi_vu[i2] - rsi_vu[i1] >= ECART_RSI_MIN
            and DISTANCE_CREUX[0] <= i2 - i1 <= DISTANCE_CREUX[1])


def _ligne_de_cou(creux_zone, atr_m15):
    """Ligne de cou d'un double creux ou d'une ETE inversée formée par le dernier creux."""
    tolerance = TOLERANCE_DOUBLE_CREUX * atr_m15
    if len(creux_zone) >= 3:
        (_, g, _), (_, tete, s1), (_, d, s2) = creux_zone[-3:]
        if tete < g and tete < d and abs(g - d) <= tolerance and s1 is not None and s2 is not None:
            return (ETE_INVERSEE, max(s1, s2))
    if len(creux_zone) >= 2:
        (_, c1, _), (_, c2, sommet_entre) = creux_zone[-2:]
        if abs(c1 - c2) <= tolerance and sommet_entre is not None:
            return (DOUBLE_CREUX, sommet_entre)
    return None


def tous_les_signaux(scenarios: list, suivis: list, h4: pd.DataFrame, m15: pd.DataFrame) -> pd.DataFrame:
    """Signaux de tous les scénarios couverts par l'historique M15."""
    prep = PreparationM15(m15)
    premier = m15["heure"].iloc[0] + pd.Timedelta(days=2)
    lignes = []
    for sc, sv in zip(scenarios, suivis):
        if h4["heure"].iloc[sc.indice_h] < premier:
            continue
        lignes += [vars(x) for x in signaux_du_scenario(prep, sc, sv, h4)]
    return pd.DataFrame(lignes)
