"""Connexion au terminal MetaTrader 5 déjà ouvert.

Aucun identifiant n'est écrit dans le code : on utilise le compte sur lequel
le terminal MT5 est déjà connecté (compte démo Deriv).
"""

from contextlib import contextmanager

import MetaTrader5 as mt5

SYMBOLE_PAR_DEFAUT = "Step Index"


class ErreurConnexion(RuntimeError):
    """Problème de connexion à MT5 ou à l'actif."""


def ouvrir_connexion() -> None:
    """Se connecte au terminal MT5 ouvert sur cet ordinateur."""
    if not mt5.initialize():
        code, message = mt5.last_error()
        raise ErreurConnexion(
            f"Connexion à MT5 impossible ({code} : {message}). "
            "Vérifie que MetaTrader 5 est ouvert et connecté à ton compte."
        )


def fermer_connexion() -> None:
    """Ferme la connexion à MT5."""
    mt5.shutdown()


@contextmanager
def connexion_mt5():
    """Permet d'écrire : `with connexion_mt5(): ...` (fermeture automatique)."""
    ouvrir_connexion()
    try:
        yield
    finally:
        fermer_connexion()


def infos_compte() -> dict:
    """Renvoie les informations utiles du compte connecté."""
    compte = mt5.account_info()
    if compte is None:
        raise ErreurConnexion("Aucun compte connecté dans MT5.")
    return {
        "serveur": compte.server,
        "devise": compte.currency,
        "solde": compte.balance,
        "capital": compte.equity,
        "levier": compte.leverage,
        "est_demo": compte.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
    }


def selectionner_actif(symbole: str = SYMBOLE_PAR_DEFAUT) -> None:
    """Rend l'actif visible dans MT5 (obligatoire avant de lire ses données)."""
    if mt5.symbol_info(symbole) is None:
        raise ErreurConnexion(
            f"L'actif « {symbole} » est introuvable chez ce broker. "
            "Vérifie son nom exact dans la fenêtre « Observation du marché »."
        )
    if not mt5.symbol_select(symbole, True):
        raise ErreurConnexion(f"Impossible d'afficher « {symbole} » dans MT5.")
