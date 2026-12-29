"""Alertes Telegram des 7 indicateurs du cours Forex (docs/08), sur le Step Index.

Appelé par surveiller.py à chaque passage (toutes les 5 minutes), après FIBO2.0 :
1. lit les bougies H4 et D1 sur l'API publique de Deriv ;
2. complète l'historique Weekly (historique/W1_*.csv, départ = données MT5, puis semaines
   construites avec les bougies D1 de Deriv, qui ne donne qu'un an d'historique) ;
3. applique les règles de fibo/forex.py, les mêmes que le test et que les indicateurs MT5 :
   supports / résistances, droites de tendance, RSI, MACD, TDI, moyennes 50 / 200 (H4)
   et stochastique (D1) ;
4. annonce chaque nouveau signal une seule fois (texte puis image du graphique).
Il ne passe AUCUN ordre : c'est à l'utilisateur de juger sur le graphique.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "python"))

from fibo import forex as F  # noqa: E402
from fibo.indicateurs import tdi  # noqa: E402

DOSSIER_W1 = Path(__file__).with_name("historique")
# Actifs surveillés : nom affiché -> (symbole Deriv, nom des fichiers, chiffres après la virgule).
# L'utilisateur trade le Step Index (29/12/2026). Pour ajouter un actif plus tard, par exemple
# "Or (XAUUSD)": ("frxXAUUSD", "XAUUSD", 2) ou "EURUSD": ("frxEURUSD", "EURUSD", 5), il faut aussi
# son historique Weekly de départ dans historique/W1_<nom>.csv (au moins 200 semaines).
ACTIFS = {"Step Index": ("stpRNG", "Step_Index", 1)}
NOMBRES = {"H4": 2000, "D1": 400}
DUREE = {"H4": pd.Timedelta(hours=4), "D1": pd.Timedelta(days=1), "W1": pd.Timedelta(days=7)}
FRAICHEUR = {"H4": pd.Timedelta(hours=8), "D1": pd.Timedelta(hours=30)}   # GitHub saute parfois des passages
GARDER = 600                                                             # signaux mémorisés (pas de doublon)
DECALAGE = pd.Timedelta(hours=float(os.environ.get("DECALAGE_HEURE", "1")))

NOMS = {"SR": "SUPPORTS / RÉSISTANCES", "DT": "DROITES DE TENDANCE", "RSI": "RSI", "MACD": "MACD",
        "TDI": "TDI", "MM": "MOYENNES 50 / 200", "STO": "STOCHASTIQUE"}
COURT = {"SR": "S/R", "DT": "Droites", "RSI": "RSI", "MACD": "MACD", "TDI": "TDI", "MM": "MM 50/200",
         "STO": "Stochastique"}
TESTS = {"SR": "rebond −0,06 R, cassure −0,01 R par trade (pas d'avantage)",
         "DT": "cassure −0,05 R, rebond −0,09 R par trade (pas d'avantage)",
         "RSI": "+0,08 R par trade, 36 % gagnants (non prouvé)",
         "MACD": "+0,08 R par trade, 37 % gagnants (non prouvé)",
         "TDI": "+0,01 R par trade, 34 % gagnants (pas d'avantage)",
         "MM": "+0,16 R par trade, 39 % gagnants (non prouvé)",
         "STO": "+0,23 R par trade, 43 % gagnants (positif, peu de trades)"}


def heure(t):
    return f"{t + DECALAGE:%d/%m %H:%M} (MT5 : {t:%H:%M})"


# ---------------------------------------------------------------- historique Weekly
def semaines(d1, maintenant):
    """Clôtures Weekly (semaine du dimanche, comme MT5) des semaines terminées, à partir des bougies D1."""
    jour = d1["heure"].dt.normalize()
    dimanche = jour - pd.to_timedelta((jour.dt.day_of_week + 1) % 7, unit="D")
    w = d1.groupby(dimanche)["cloture"].last().rename_axis("heure").reset_index()
    return w[w["heure"] + DUREE["W1"] <= maintenant].reset_index(drop=True)


def historique_w1(fichier, d1, maintenant, enregistrer=True):
    """Historique Weekly : fichier de départ + semaines terminées depuis (ajoutées au fichier)."""
    chemin = DOSSIER_W1 / f"W1_{fichier}.csv"
    base = pd.read_csv(chemin, parse_dates=["heure"])
    base = base[base["heure"] + DUREE["W1"] <= maintenant]
    nouvelles = semaines(d1, maintenant)
    nouvelles = nouvelles[nouvelles["heure"] > base["heure"].max()]
    if len(nouvelles):
        base = pd.concat([base, nouvelles], ignore_index=True)
        if enregistrer:
            base.to_csv(chemin, index=False, date_format="%Y-%m-%d")
    return base.reset_index(drop=True)


# ---------------------------------------------------------------- signaux
def detecter(h4, d1, w1):
    """Tous les signaux des 7 indicateurs : liste (code, unité, i, sens, stop, objectif, détail).
    h4 et d1 contiennent les bougies closes ; i = bougie close du signal."""
    k = F.K_ZIGZAG["H4"]
    res = []
    sr = F.sr_et_droites(h4, k)
    for nom, code in (("S/R rebond", "SR"), ("S/R cassure", "SR"), ("Droite cassure", "DT"), ("Droite rebond", "DT")):
        for i, s, stop, obj in sr[nom]:
            if code == "SR":
                detail = ("rebond sur un support" if s == 1 else "rejet sur une résistance") if "rebond" in nom else \
                         ("cassure d'une résistance" if s == 1 else "cassure d'un support")
            else:
                detail = ("cassure de la droite baissière" if s == 1 else "cassure de la droite haussière") if "cassure" in nom \
                    else ("rebond sur la droite haussière" if s == 1 else "rejet sur la droite baissière")
            res.append((code, "H4", i, s, stop, obj, detail + " ; objectif = zone suivante"))
    for i, s, stop, obj in F.divergence_rsi(h4, k):
        res.append(("RSI", "H4", i, s, stop, obj, f"divergence {'haussière' if s == 1 else 'baissière'} du RSI 14 "
                                                  "+ cassure de la petite droite"))
    c4 = h4["cloture"]
    macd = (c4.ewm(span=12, adjust=False).mean() - c4.ewm(span=26, adjust=False).mean()).to_numpy()
    signal = F.sma(macd, 9)
    t_macd = F.vers_unite(F.tendance_macd(w1), w1, h4)
    for i, s, stop, obj in F.croisements(h4, t_macd, macd, signal, k):
        res.append(("MACD", "H4", i, s, stop, obj, f"le MACD croise son signal vers le {'haut' if s == 1 else 'bas'}, "
                                                   f"tendance Weekly (MACD) en {'hausse' if s == 1 else 'baisse'}"))
    t_mm = F.vers_unite(F.tendance_mm(w1), w1, h4)
    d = tdi(c4)
    for i, s, stop, obj in F.croisements(h4, t_mm, d["ligne_rapide"].to_numpy(), d["ligne_centrale"].to_numpy(), k):
        res.append(("TDI", "H4", i, s, stop, obj, f"la ligne verte passe {'au-dessus' if s == 1 else 'en dessous'} de la jaune, "
                                                  f"tendance Weekly (MM 50/200) en {'hausse' if s == 1 else 'baisse'}"))
    for i, s, stop, obj in F.moyennes_50_200(h4, t_mm, k)[0]:
        res.append(("MM", "H4", i, s, stop, obj, f"la MM 50 croise la MM 200 vers le {'haut' if s == 1 else 'bas'}, "
                                                 f"tendance Weekly en {'hausse' if s == 1 else 'baisse'}"))
    t_sto = F.vers_unite(F.tendance_sto(w1), w1, d1)
    for i, s, stop, obj in F.signaux_stochastique(d1, t_sto):
        res.append(("STO", "D1", i, s, stop, obj, f"la stochastique 5-3-3 sort de la {'survente (20)' if s == 1 else 'zone de surachat (80)'}, "
                                                  f"tendance Weekly en {'hausse' if s == 1 else 'baisse'}"))
    return res


def evenements_actif(nom, d, w1, maintenant):
    """Signaux récents d'un actif : liste (clé, texte, vue du graphique)."""
    _, fichier, dec = ACTIFS[nom]
    series = {u: (d[u], pd.concat([d[u], d[u + "_en_cours"]], ignore_index=True)) for u in ("H4", "D1")}
    out = []
    for code, unite, i, s, stop, obj, detail in detecter(series["H4"][0], series["D1"][0], w1):
        clos, tout = series[unite]
        fin_bougie = clos["heure"].iloc[i] + DUREE[unite]
        if maintenant - fin_bougie > FRAICHEUR[unite]:
            continue
        entree = float(tout["ouverture"].iloc[i + 1]) if i + 1 < len(tout) else float(clos["cloture"].iloc[i])
        risque = (entree - stop) * s
        if obj is None:
            obj = entree + s * F.RATIO * risque
        if risque <= 0 or (obj - entree) * s <= 0:
            continue
        sens_txt = "ACHAT" if s == 1 else "VENTE"
        r = (obj - entree) * s / risque
        f = f"{{:.{dec}f}}".format
        cle = f"forex_{code}_{fichier}_{clos['heure'].iloc[i]:%Y%m%d%H%M}_{s}"
        de_sens = "D'ACHAT" if s == 1 else "DE VENTE"
        texte = (f"🔔 <b>{NOMS[code]} — SIGNAL {de_sens}</b>\n"
                 f"<b>{nom}</b> · {unite} · bougie close à {heure(fin_bougie)}\n"
                 f"{detail[0].upper() + detail[1:]}.\n\n"
                 f"Entrée vers <b>{f(entree)}</b> · Stop-loss <b>{f(stop)}</b> · Objectif <b>{f(obj)}</b> ({r:.1f} R)\n\n"
                 f"📊 Test sur l'historique : {TESTS[code]}\n"
                 f"➡️ À toi de juger sur le graphique avant de prendre position (compte démo).\n"
                 f"⚠️ Un signal n'est pas une garantie.")
        h_ext = float(clos["haut" if s == 1 else "bas"].iloc[i])
        vue = {"sens": s, "bougies": tout, "unite_affichee": unite, "duree": DUREE[unite],
               "t_h": clos["heure"].iloc[i], "h": h_ext, "t_l": None, "l": h_ext,
               "haut_zone": entree, "bas_zone": entree, "entree": entree, "stop": float(stop), "objectif": float(obj),
               "clusters": [], "prix": float(tout["cloture"].iloc[-1]), "t_signal": clos["heure"].iloc[i],
               "decimales": dec, "titre": f"{nom} · {unite} · {COURT[code]} · {sens_txt}",
               "sous_titre": f"Signal : bougie close à {heure(fin_bougie)}"}
        out.append((cle, texte, vue))
    return out


def tendances(w1):
    """Ligne « tendance Weekly » pour le résumé."""
    mots = {1: "hausse", -1: "baisse", 0: "neutre"}
    return (f"MM 50/200 {mots[int(F.tendance_mm(w1)[-1])]}, MACD {mots[int(F.tendance_macd(w1)[-1])]}, "
            f"stochastique {mots[int(F.tendance_sto(w1)[-1])]}")


# ---------------------------------------------------------------- passage
def surveiller(etat, envoyer, envoyer_image, resume=False, lire=None, enregistrer=True, maintenant=None):
    """Un passage complet ; `etat["forex"]` garde les signaux déjà annoncés.
    `lire(symbole)` renvoie les bougies (par défaut : Deriv)."""
    if lire is None:
        import deriv
        lire = lambda symbole: deriv.lire_tout(NOMBRES, symbole)  # noqa: E731
    deja = etat.setdefault("forex", [])
    lignes = []
    for nom, (symbole, fichier, _) in ACTIFS.items():
        try:
            d = lire(symbole)
            quand = maintenant if maintenant is not None else d["maintenant"]
            w1 = historique_w1(fichier, d["D1"], quand, enregistrer)
            lignes.append(f"• <b>{nom}</b> : {tendances(w1)}")
            for cle, texte, vue in evenements_actif(nom, d, w1, quand):
                if cle not in deja and envoyer(texte):
                    deja.append(cle)
                    envoyer_image(vue)
        except Exception as e:                       # un actif en panne ne bloque pas les autres
            print(f"(FOREX {nom} : {type(e).__name__} {e})")
            lignes.append(f"• <b>{nom}</b> : lecture impossible")
    etat["forex"] = deja[-GARDER:]
    if resume:
        envoyer("📈 <b>Indicateurs du cours Forex — tendance Weekly</b>\n" + "\n".join(lignes) +
                "\n\nUn message 🔔 part à chaque nouveau signal (H4 ; stochastique en Daily).")
