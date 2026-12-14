"""Surveillance du Step Index et alertes Telegram (même logique que Fibo2_Zones, H4 + M15).

Lancé toutes les 5 minutes par GitHub Actions (.github/workflows/alertes.yml) :
1. lit les bougies H4, D1 et M15 sur l'API publique de Deriv ;
2. tendance H4 (Dow, n = 1), scénario H4 en cours dans le sens de la tendance,
   Golden Area active, plan de trade méthode 1 (entrée 0,618, stop, objectif, obstacle) ;
3. envoie un message Telegram quand :
   - le prix entre dans la GA active (une fois par GA),
   - un signal d'entrée M15 apparaît dans la GA (divergence RSI + TDI, double creux,
     épaule-tête-épaule inversée), une fois par signal.
Il ne passe AUCUN ordre.

Utilisation :
    python serveur/surveiller.py               # tour normal (Deriv + Telegram)
    python serveur/surveiller.py --resume      # envoie aussi l'état actuel (pour tester)
    python serveur/surveiller.py --rejouer "2024-05-10 12:00"   # sur les CSV du labo, sans rien envoyer
Variables d'environnement : TELEGRAM_TOKEN, TELEGRAM_CHAT_ID (secrets GitHub).
Sans elles, le message est seulement affiché.
"""

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "python"))

from fibo.confluences import points_connus, premier_obstacle  # noqa: E402
from fibo.donnees import DUREES  # noqa: E402
from fibo.fibonacci import FIN_DONNEES, scenarios, suivre_tous  # noqa: E402
from fibo.indicateurs import atr  # noqa: E402
from fibo.signaux import PreparationM15, signaux_du_scenario  # noqa: E402
from fibo.tendance import BAISSE, HAUSSE, tendance_par_bougie  # noqa: E402
from fibo.zigzag import K_PAR_UNITE, zigzag  # noqa: E402

FICHIER_ETAT = Path(__file__).with_name("etat.json")
NOMBRES = {"H4": 2500, "D1": 1000, "M15": 5000}
N_TENDANCE = 1
K_D1 = 1.5
FRAICHEUR_SIGNAL = pd.Timedelta(hours=2)   # un signal plus vieux n'est plus annoncé (retard de GitHub)
NOM_ACTIF = "Step Index"


def chiffre(x):
    return f"{x:.1f}"


def nom_ga(ga):
    return "GA" + "+".join(str(n) for n in ga.numeros)


# ---------------------------------------------------------------- analyse
def analyser(h4, d1, m15, m15_en_cours, maintenant):
    """Renvoie (résumé texte, liste d'événements (clé, message))."""
    zz_h4 = zigzag(h4, K_PAR_UNITE["H4"])
    tendance = tendance_par_bougie(len(h4), zz_h4, N_TENDANCE).iloc[-1]
    prix = float((m15_en_cours if len(m15_en_cours) else m15)["cloture"].iloc[-1])
    entete = f"FIBO2.0 {NOM_ACTIF} H4 | tendance {tendance} | prix {chiffre(prix)}"
    if tendance not in (HAUSSE, BAISSE):
        return entete + "\nPas de zone : attendre une tendance.", []
    s = 1 if tendance == HAUSSE else -1

    liste = scenarios(zz_h4)
    suivis = suivre_tous(liste, h4)
    en_cours = [(sc, sv) for sc, sv in zip(liste, suivis)
                if sc.sens == s and not sv.empty and sv["fin"].iloc[-1] == FIN_DONNEES
                and not pd.isna(sv["ga_active"].iloc[-1])]
    if not en_cours:
        return entete + "\nPas de Golden Area active (nouveau plus haut ou GA abandonnées).", []
    sc, sv = en_cours[-1]
    ga = sc.gas[int(sv["ga_active"].iloc[-1])]
    sens_txt = "ACHAT" if s == 1 else "VENTE"

    # Plan de trade (méthode 1), comme le panneau de l'indicateur
    entree, stop = ga.bas_zone, ga.stop
    depuis_h = h4.iloc[sc.indice_h:]
    m15_depuis = m15[m15["heure"] >= h4["heure"].iloc[sc.indice_h]]
    b_vu = min((depuis_h["bas"] if s == 1 else -depuis_h["haut"]).min(),
               (m15_depuis["bas"] if s == 1 else -m15_depuis["haut"]).min(), entree * s)
    objectif = (sc.prix_h * s + b_vu) / 2 * s
    rr = (objectif - entree) * s / ((entree - stop) * s)
    points = [(zz_h4, DUREES["H4"]), (zigzag(d1, K_D1), DUREES["D1"])]
    obstacle = premier_obstacle(points_connus(points, maintenant, s), entree * s, objectif * s,
                                float(atr(h4).iloc[-1]))
    extreme = "sommet" if s == 1 else "creux"
    resume = (f"{entete}\n{sens_txt} {nom_ga(ga)} : zone {chiffre(ga.haut_zone)} – {chiffre(ga.bas_zone)} "
              f"({extreme} H {chiffre(sc.prix_h)}, départ L {chiffre(ga.origine)})\n"
              f"Entrée {chiffre(entree)} | SL {chiffre(stop)} | objectif {chiffre(objectif)} | {rr:.1f} R")
    if obstacle is not None:
        resume += f"\nObstacle {chiffre(obstacle * s)} : fermer 50 %"

    evenements = []
    # 1. Le prix entre dans la GA (une des 2 dernières bougies M15 closes l'a touchée)
    dernieres = m15.tail(2)
    touche = ((dernieres["bas"] if s == 1 else -dernieres["haut"]) <= ga.haut_zone * s).any()
    if touche and prix * s >= ga.niveau_786 * s:
        cle = f"zone_{s}_{chiffre(sc.prix_h)}_{nom_ga(ga)}"
        evenements.append((cle, f"🟧 Le prix entre dans la Golden Area\n{resume}\n"
                                f"Attendre un signal M15 avant d'entrer (cours)."))

    # 2. Signal d'entrée M15 dans la GA
    tout_m15 = pd.concat([m15, m15_en_cours], ignore_index=True)
    dernier_clos = len(m15) - 1
    for sg in signaux_du_scenario(PreparationM15(tout_m15), sc, sv, h4):
        if sg.indice_signal > dernier_clos:
            continue
        fin_bougie = tout_m15["heure"].iloc[sg.indice_signal] + DUREES["M15"]
        if maintenant - fin_bougie > FRAICHEUR_SIGNAL:
            continue
        g = sc.gas[sg.rang_ga]
        obj = (sg.prix_h + sg.prix_b) / 2
        r = (obj - sg.prix_entree) * s / ((sg.prix_entree - sg.stop) * s)
        cle = f"signal_{s}_{chiffre(sc.prix_h)}_{sg.rang_ga}_{fin_bougie:%Y%m%d%H%M}"
        evenements.append((cle, f"🔔 SIGNAL {sens_txt} M15 ({sg.type}) dans {nom_ga(g)} H4\n"
                                f"Bougie M15 close à {fin_bougie:%d/%m %H:%M} UTC\n"
                                f"Entrée au marché ~{chiffre(sg.prix_entree)} | SL {chiffre(sg.stop)} | "
                                f"objectif {chiffre(obj)} | {r:.1f} R\n"
                                f"Compte démo. Un signal n'est pas une garantie."))
    return resume, evenements


# ---------------------------------------------------------------- envoi et mémoire
def envoyer(texte):
    jeton, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    print("---- message ----\n" + texte)
    if not (jeton and chat):
        print("(TELEGRAM_TOKEN / TELEGRAM_CHAT_ID absents : message non envoyé)")
        return False
    donnees = urllib.parse.urlencode({"chat_id": chat, "text": texte}).encode()
    with urllib.request.urlopen(f"https://api.telegram.org/bot{jeton}/sendMessage", donnees, timeout=30) as r:
        if r.status != 200:
            raise RuntimeError(f"Telegram a répondu {r.status}")
    return True


def lire_etat():
    if FICHIER_ETAT.exists():
        return json.loads(FICHIER_ETAT.read_text(encoding="utf-8"))
    return {"envoyes": []}


def ecrire_etat(etat):
    etat["envoyes"] = etat["envoyes"][-200:]
    FICHIER_ETAT.write_text(json.dumps(etat, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- données
def donnees_rejouees(quand):
    """Coupe les CSV du labo à l'instant `quand` (bougies closes + bougie en cours)."""
    dossier = RACINE / "python" / "donnees"
    res = {}
    for unite in ("H4", "D1", "M15"):
        b = pd.read_csv(dossier / f"Step_Index_{unite}.csv", parse_dates=["heure"])
        fin = b["heure"] + DUREES[unite]
        res[unite] = b[fin <= quand].tail(NOMBRES[unite]).reset_index(drop=True)
        res[unite + "_en_cours"] = b[(b["heure"] <= quand) & (fin > quand)].reset_index(drop=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true", help="envoyer aussi l'état actuel")
    p.add_argument("--rejouer", help="instant passé (UTC) à rejouer sur les CSV du labo, sans envoi")
    a = p.parse_args()

    if a.rejouer:
        maintenant = pd.Timestamp(a.rejouer)
        d = donnees_rejouees(maintenant)
    else:
        import deriv
        d = deriv.lire_tout(NOMBRES)
        maintenant = d["maintenant"]
    resume, evenements = analyser(d["H4"], d["D1"], d["M15"], d["M15_en_cours"], maintenant)
    print(f"[{maintenant:%Y-%m-%d %H:%M} UTC]\n{resume}")

    if a.rejouer:
        for cle, texte in evenements:
            print(f"\n[{cle}]\n{texte}")
        return
    etat = lire_etat()
    if a.resume:
        envoyer("📊 État actuel\n" + resume)
    for cle, texte in evenements:
        if cle not in etat["envoyes"] and envoyer(texte):     # mémorisé seulement s'il est parti
            etat["envoyes"].append(cle)
    ecrire_etat(etat)


if __name__ == "__main__":
    main()
