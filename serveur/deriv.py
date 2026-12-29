"""Lecture des bougies (Step Index, or, EURUSD) sur l'API publique de Deriv (lecture seule).

Adresse publique de Deriv (décembre 2026) : aucune clé ni app_id n'est demandé
pour lire l'historique. L'ancienne adresse (ws.derivws.com/websockets/v3)
refuse désormais les connexions (erreur 520).
Ce module ne peut PAS passer d'ordre : il n'envoie que des demandes d'historique.
"""

import json
import os
import time

import pandas as pd

ADRESSE = os.environ.get("DERIV_ADRESSE", "wss://api.derivws.com/trading/v1/options/ws/public")
SYMBOLE_DERIV = "stpRNG"           # Step Index chez Deriv (par défaut ; l'or : frxXAUUSD, l'EURUSD : frxEURUSD)
SECONDES = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
MAX_PAR_DEMANDE = 2000             # Deriv renvoie au plus 2000 bougies par demande


def _demande(ws, unite, nombre, fin, symbole=None):
    ws.send(json.dumps({"ticks_history": symbole or SYMBOLE_DERIV, "style": "candles", "end": fin,
                        "granularity": SECONDES[unite], "count": nombre}))
    reponse = json.loads(ws.recv())
    if "error" in reponse:
        raise RuntimeError(f"Deriv refuse la demande {unite} : {reponse['error'].get('message')}")
    return reponse.get("candles", [])


def lire_bougies(ws, unite: str, nombre: int, symbole: str | None = None) -> pd.DataFrame:
    """Les `nombre` dernières bougies (la dernière peut être en cours), en plusieurs demandes si besoin."""
    bougies, fin = [], "latest"
    while len(bougies) < nombre:
        paquet = _demande(ws, unite, min(MAX_PAR_DEMANDE, nombre - len(bougies)), fin, symbole)
        if not paquet:
            break
        bougies = paquet + bougies
        if len(paquet) < MAX_PAR_DEMANDE:
            break
        fin = paquet[0]["epoch"] - 1
    b = pd.DataFrame(bougies).drop_duplicates("epoch").sort_values("epoch")
    b = b[b["epoch"] % SECONDES[unite] == 0]            # la plus ancienne peut être incomplète
    b["heure"] = pd.to_datetime(b["epoch"], unit="s")
    b = b.rename(columns={"open": "ouverture", "high": "haut", "low": "bas", "close": "cloture"})
    return b[["heure", "ouverture", "haut", "bas", "cloture"]].astype(
        {"ouverture": float, "haut": float, "bas": float, "cloture": float}).reset_index(drop=True)


TENTATIVES = 3                     # Deriv a parfois de courtes pannes (« internal server error »)
PAUSE = 10                         # secondes entre deux tentatives


def lire_tout(nombres: dict, symbole: str | None = None) -> dict:
    """Comme _lire_tout, mais réessaie (nouvelle connexion) si Deriv répond par une
    erreur ou si la connexion échoue. Après la dernière tentative, l'erreur remonte."""
    for essai in range(1, TENTATIVES + 1):
        try:
            return _lire_tout(nombres, symbole)
        except Exception as erreur:          # erreur Deriv, coupure réseau, délai dépassé
            if essai == TENTATIVES:
                raise
            print(f"Tentative {essai}/{TENTATIVES} échouée ({erreur}) : nouvel essai dans {PAUSE} s")
            time.sleep(PAUSE)


def _lire_tout(nombres: dict, symbole: str | None = None) -> dict:
    """Plusieurs unités sur une seule connexion : bougies closes (clé « H4 »…)
    et bougie en cours à part (clé « H4_en_cours »…)."""
    import websocket  # paquet « websocket-client »

    ws = websocket.create_connection(ADRESSE, timeout=30)
    try:
        maintenant = pd.Timestamp(time.time(), unit="s")
        resultat = {"maintenant": maintenant}
        for unite, nombre in nombres.items():
            b = lire_bougies(ws, unite, nombre + 1, symbole)
            fin = b["heure"] + pd.Timedelta(seconds=SECONDES[unite])
            resultat[unite] = b[fin <= maintenant].reset_index(drop=True)
            resultat[unite + "_en_cours"] = b[fin > maintenant].reset_index(drop=True)
        return resultat
    finally:
        ws.close()
