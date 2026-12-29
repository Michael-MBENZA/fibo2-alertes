"""Surveillance du Step Index et alertes Telegram (même logique que Fibo2_Zones, H4 + M15).

Lancé toutes les 5 minutes par GitHub Actions (.github/workflows/alertes.yml) :
1. lit les bougies H4, D1 et M15 sur l'API publique de Deriv ;
2. tendance H4 (Dow, n = 1), scénario H4 en cours dans le sens de la tendance,
   Golden Area active, plan de trade méthode 1 (entrée 0,618, stop, objectif, obstacle) ;
3. envoie un message Telegram quand :
   - le prix entre dans la GA active (une fois par GA),
   - un signal d'entrée M15 apparaît dans la GA (divergence RSI + TDI, double creux,
     épaule-tête-épaule inversée), une fois par signal.
Chaque alerte est suivie d'une image du graphique (graphique.py).
Ensuite, forex.py surveille les 7 indicateurs du cours Forex (Step Index).
Il ne passe AUCUN ordre.

Utilisation :
    python serveur/surveiller.py               # tour normal (Deriv + Telegram)
    python serveur/surveiller.py --resume      # envoie aussi l'état actuel (pour tester)
    python serveur/surveiller.py --bilan       # envoie le bilan du journal (sinon : chaque dimanche soir)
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
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "python"))

from fibo.clusters import clusters, origines  # noqa: E402
from fibo.confluences import points_connus, premier_obstacle  # noqa: E402
from fibo.donnees import DUREES  # noqa: E402
from fibo.fibonacci import FIN_DONNEES, scenarios, suivre_tous  # noqa: E402
from fibo.indicateurs import atr  # noqa: E402
from fibo.signaux import PreparationM15, signaux_du_scenario  # noqa: E402
from fibo.tendance import BAISSE, HAUSSE, tendance_par_bougie  # noqa: E402
from fibo.zigzag import K_PAR_UNITE, zigzag  # noqa: E402

import journal as carnet  # noqa: E402

FICHIER_ETAT = Path(__file__).with_name("etat.json")
NOMBRES = {"H4": 2500, "D1": 1000, "H1": 2000, "M15": 5000}
# Unités de l'indicateur Fibo2_Zones : sensibilité k du ZigZag et durée d'une bougie
K_INDICATEUR = {"W1": 1.5, "D1": 1.5, "H4": 2.0, "H1": 1.5, "M15": 1.5}
DUREE = {**DUREES, "H1": pd.Timedelta(hours=1)}
ANNONCER_NOUVELLE = ("W1", "D1", "H4")   # zones annoncées dès leur apparition ; H1 et M15 : à l'entrée du prix
N_TENDANCE = 1
K_D1 = 1.5
FRAICHEUR_SIGNAL = pd.Timedelta(hours=2)   # un signal plus vieux n'est plus annoncé (retard de GitHub)
NOM_ACTIF = "Step Index"


DECALAGE = pd.Timedelta(hours=float(os.environ.get("DECALAGE_HEURE", "1")))   # heure du téléphone = UTC + 1
SEUIL_BE = 3.0             # break-even : +30 points du Step Index (1 point = 0,1)


def chiffre(x):
    return f"{x:.1f}"


def nom_ga(ga):
    return "GA" + "+".join(str(n) for n in ga.numeros)


def nom_signal(type_signal, s):
    """Les figures sont écrites pour l'achat : en vente, on les nomme à l'envers."""
    if s == 1:
        return type_signal
    return {"double creux": "double sommet", "épaule-tête-épaule inversée": "épaule-tête-épaule"}.get(
        type_signal, type_signal)


def heure(t):
    """Heure du téléphone, et heure UTC (celle des graphiques MT5 Deriv)."""
    return f"{t + DECALAGE:%H:%M} (MT5 : {t:%H:%M})"


def bloc_gestion(s, entree, stop, objectif, obstacle, n618):
    """Les étapes de la gestion du cours, avec les prix."""
    be = entree + s * SEUIL_BE
    lignes = [f"• à <b>{chiffre(be)}</b> (+30 points) : stop au prix d'entrée {chiffre(entree)}, fermer 25 %"]
    if obstacle is not None:
        lignes.append(f"• à <b>{chiffre(obstacle)}</b> (obstacle) : fermer 25 %")
        lignes.append(f"• à <b>{chiffre(objectif)}</b> (objectif) : fermer 25 %")
    else:
        lignes.append(f"• à <b>{chiffre(objectif)}</b> (objectif) : fermer 50 %")
    lignes.append("• les 25 % restants courent, stop au prix d'entrée")
    cote = "sous" if s == 1 else "au-dessus de"
    lignes.append(f"• avant le break-even : si une bougie M15 clôture {cote} {chiffre(n618)} (0,618 de la GA), "
                  "tout fermer")
    return "\n".join(lignes)


# ---------------------------------------------------------------- analyse
def vue(unite, bougies, sc, ga, d, maintenant, signal=None):
    """Tout ce qu'il faut pour dessiner le graphique d'une zone ; pour un signal : bougies M15 et plan du signal."""
    s, m15, ec = sc.sens, d["M15"], d["M15_en_cours"]
    t_h = bougies["heure"].iloc[sc.indice_h]
    cote = "bas" if s == 1 else "haut"
    avant = bougies.iloc[max(0, sc.indice_h - 400):sc.indice_h]
    trouve = avant[(avant[cote] - ga.origine).abs() < 1e-6]
    if signal is None:
        depuis = [bougies.iloc[sc.indice_h:], m15[m15["heure"] >= t_h]]
        b_vu = min([(x[cote] * s).min() for x in depuis if len(x)] + [ga.bas_zone * s])
        entree, stop, objectif = ga.bas_zone, ga.stop, (sc.prix_h * s + b_vu) / 2 * s
        affichee, t_signal = unite, None
        montre = pd.concat([bougies, d.get(unite + "_en_cours")], ignore_index=True)
    else:
        entree, stop, objectif, t_signal = signal
        affichee, montre = "M15", pd.concat([m15, ec], ignore_index=True)
    hi, lo = ga.haut_zone * s, ga.bas_zone * s
    bandes = [(a * s, z * s) for a, z, _ in clusters(sc.prix_h * s, origines(zigzag(bougies, K_INDICATEUR[unite]), sc), sc.atr)
              if a <= hi and z >= lo]
    return {"sens": s, "bougies": montre, "unite_affichee": affichee, "duree": DUREE[unite], "t_h": t_h, "h": sc.prix_h,
            "t_l": trouve["heure"].iloc[-1] if len(trouve) else None, "l": ga.origine,
            "haut_zone": ga.haut_zone, "bas_zone": ga.bas_zone, "entree": entree, "stop": stop, "objectif": objectif,
            "clusters": bandes, "prix": float((ec if len(ec) else m15)["cloture"].iloc[-1]), "t_signal": t_signal,
            "titre": f"{NOM_ACTIF} · {affichee} · {'ACHAT' if s == 1 else 'VENTE'}",
            "sous_titre": f"Golden Area {unite} : {chiffre(ga.haut_zone)} – {chiffre(ga.bas_zone)}   |   {heure(maintenant)}"}


def analyser(h4, d1, m15, m15_en_cours, maintenant):
    """Renvoie (message « état actuel », liste d'événements (clé, message, vue du graphique))."""
    d = {"M15": m15, "M15_en_cours": m15_en_cours}
    zz_h4 = zigzag(h4, K_PAR_UNITE["H4"])
    tendance = tendance_par_bougie(len(h4), zz_h4, N_TENDANCE).iloc[-1]
    prix = float((m15_en_cours if len(m15_en_cours) else m15)["cloture"].iloc[-1])
    fleche = {HAUSSE: "HAUSSE ↗️", BAISSE: "BAISSE ↘️"}.get(tendance, "RANGE ↔️ (pas de tendance)")
    entete = (f"📊 <b>{NOM_ACTIF} — état à {heure(maintenant)}</b>\n"
              f"Prix : <b>{chiffre(prix)}</b>\nTendance H4 : <b>{fleche}</b>")
    if tendance not in (HAUSSE, BAISSE):
        return entete + "\n\n➡️ <b>Rien à faire en H4.</b> Pas de tendance claire : attendre.", []
    s = 1 if tendance == HAUSSE else -1
    sens_txt = "ACHAT" if s == 1 else "VENTE"
    sens_de = "D'ACHAT" if s == 1 else "DE VENTE"

    liste = scenarios(zz_h4)
    suivis = suivre_tous(liste, h4)
    en_cours = [(sc, sv) for sc, sv in zip(liste, suivis)
                if sc.sens == s and not sv.empty and sv["fin"].iloc[-1] == FIN_DONNEES
                and not pd.isna(sv["ga_active"].iloc[-1])]
    if not en_cours:
        attente = "un nouveau sommet puis une baisse" if s == 1 else "un nouveau creux puis une hausse"
        return (entete + "\nGolden Area : <b>aucune active</b>\n\n"
                f"➡️ <b>Rien à faire en H4.</b> Attendre {attente} : une nouvelle zone sera annoncée."), []
    sc, sv = en_cours[-1]
    ga = sc.gas[int(sv["ga_active"].iloc[-1])]

    # Plan de trade (méthode 1), comme le panneau de l'indicateur
    entree, stop = ga.bas_zone, ga.stop
    depuis_h = h4.iloc[sc.indice_h:]
    m15_depuis = m15[m15["heure"] >= h4["heure"].iloc[sc.indice_h]]
    b_vu = min((depuis_h["bas"] if s == 1 else -depuis_h["haut"]).min(),
               (m15_depuis["bas"] if s == 1 else -m15_depuis["haut"]).min(), entree * s)
    objectif = (sc.prix_h * s + b_vu) / 2 * s
    points = [(zz_h4, DUREES["H4"]), (zigzag(d1, K_D1), DUREES["D1"])]
    connus = points_connus(points, maintenant, s)
    atr_h4 = float(atr(h4).iloc[-1])

    def obstacle_entre(e, o):
        x = premier_obstacle(connus, e * s, o * s, atr_h4)
        return None if x is None else x * s

    if prix * s > ga.haut_zone * s:
        position = "au-dessus de la zone" if s == 1 else "sous la zone"
    elif prix * s >= ga.bas_zone * s:
        position = "DANS la zone"
    else:
        position = "entre le 0,618 et le stop" if prix * s > stop * s else "au-delà du stop"
    zone_txt = f"{nom_ga(ga)} de <b>{sens_txt}</b> : <b>{chiffre(ga.haut_zone)} – {chiffre(ga.bas_zone)}</b>"
    risque = abs(entree - stop)
    resume = (f"{entete}\nGolden Area : {zone_txt}\nLe prix est <b>{position}</b>.\n\n"
              f"<b>Plan prévu (méthode 1 du cours)</b>\n"
              f"Entrée : {chiffre(entree)} · Stop-loss : {chiffre(stop)} · Objectif : {chiffre(objectif)} "
              f"({abs(objectif - entree) / risque:.1f} R)\n\n"
              + ("➡️ <b>Que faire :</b> le prix est dans la zone : attendre le <b>signal M15</b> 🔔 "
                 "avant d'entrer." if position == "DANS la zone" else
                 "➡️ <b>Que faire :</b> attendre que le prix revienne dans la zone, puis le "
                 "<b>signal M15</b> 🔔. Ne pas entrer avant."))

    evenements = []
    # 1. Le prix entre dans la GA (une des 2 dernières bougies M15 closes l'a touchée)
    dernieres = m15.tail(2)
    touche = ((dernieres["bas"] if s == 1 else -dernieres["haut"]) <= ga.haut_zone * s).any()
    if touche and prix * s >= ga.niveau_786 * s:
        cle = f"zone_{s}_{chiffre(sc.prix_h)}_{nom_ga(ga)}"
        evenements.append((cle,
            f"🟧 <b>ZONE ATTEINTE — {NOM_ACTIF}</b>\n"
            f"Le prix ({chiffre(prix)}) entre dans la {zone_txt}.\n"
            f"Tendance H4 : {fleche}\n\n"
            f"➡️ <b>Ne pas entrer tout de suite.</b> Attendre le message 🔔 SIGNAL "
            f"(confirmation en M15).\n\n"
            f"Pour info, le plan prévu : entrée {chiffre(entree)}, stop-loss {chiffre(stop)}, "
            f"objectif {chiffre(objectif)}.",
            vue("H4", h4, sc, ga, d, maintenant)))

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
        e, sl = sg.prix_entree, sg.stop
        obj = (sg.prix_h + sg.prix_b) / 2
        r = abs(obj - e) / abs(e - sl)
        obs = obstacle_entre(e, obj)
        cle = f"signal_{s}_{chiffre(sc.prix_h)}_{sg.rang_ga}_{fin_bougie:%Y%m%d%H%M}"
        evenements.append((cle,
            f"🔔 <b>SIGNAL {sens_de} — {NOM_ACTIF}</b>\n"
            f"Confirmation M15 : {nom_signal(sg.type, s)}, bougie close à {heure(fin_bougie)}, "
            f"dans la {nom_ga(g)} H4.\n\n"
            f"<b>Ordre à passer (compte démo)</b>\n"
            f"1. <b>{sens_txt}</b> au marché, vers <b>{chiffre(e)}</b>\n"
            f"2. Stop-loss : <b>{chiffre(sl)}</b> (risque {abs(e - sl):.1f})\n"
            f"3. Take-profit : <b>{chiffre(obj)}</b> ({r:.1f} R)\n"
            f"Taille : celle qui fait perdre 2 % du compte si le stop est touché.\n\n"
            f"<b>Ensuite (gestion du cours)</b>\n{bloc_gestion(s, e, sl, obj, obs, g.bas_zone)}\n\n"
            f"⏱ Si le prix est déjà loin de {chiffre(e)} quand tu lis ce message, laisse passer.\n"
            f"⚠️ Un signal n'est pas une garantie.",
            vue("H4", h4, sc, g, d, maintenant, (e, sl, obj, tout_m15["heure"].iloc[sg.indice_signal]))))
    return resume, evenements


# ---------------------------------------------------------------- toutes les unités de l'indicateur
def semaines(d1, maintenant):
    """Bougies W1 closes (semaine du dimanche, comme MT5) construites avec les bougies D1."""
    jour = d1["heure"].dt.normalize()
    dimanche = jour - pd.to_timedelta((jour.dt.day_of_week + 1) % 7, unit="D")
    w = d1.groupby(dimanche).agg(ouverture=("ouverture", "first"), haut=("haut", "max"), bas=("bas", "min"),
                                 cloture=("cloture", "last"), n=("heure", "size"))
    w = w[w["n"] == 7].drop(columns="n").rename_axis("heure").reset_index()
    return w[w["heure"] + DUREE["W1"] <= maintenant].reset_index(drop=True)


def zone_active(bougies, k):
    """(tendance, scénario, GA active) ; scénario et GA valent None s'il n'y a pas de zone."""
    zz = zigzag(bougies, k)
    tendance = tendance_par_bougie(len(bougies), zz, N_TENDANCE).iloc[-1]
    if tendance not in (HAUSSE, BAISSE):
        return tendance, None, None
    s = 1 if tendance == HAUSSE else -1
    liste = [sc for sc in scenarios(zz) if sc.sens == s]
    if not liste:
        return tendance, None, None
    sv = suivre_tous(liste[-1:], bougies)[0]
    if sv.empty or sv["fin"].iloc[-1] != FIN_DONNEES or pd.isna(sv["ga_active"].iloc[-1]):
        return tendance, None, None
    return tendance, liste[-1], liste[-1].gas[int(sv["ga_active"].iloc[-1])]


def series_par_unite(d, maintenant):
    return {"W1": semaines(d["D1"], maintenant), **{u: d[u] for u in ("D1", "H4", "H1", "M15")}}


def toutes_les_zones(d, maintenant):
    """Les zones de chaque unité, comme le tableau de l'indicateur : (texte, événements, vues par unité)."""
    m15, ec = d["M15"], d["M15_en_cours"]
    prix = float((ec if len(ec) else m15)["cloture"].iloc[-1])
    recentes = pd.concat([m15.tail(2), ec], ignore_index=True)
    series = series_par_unite(d, maintenant)
    lignes, evenements, vues = [], [], {}
    for unite, bougies in series.items():
        tendance, sc, ga = zone_active(bougies, K_INDICATEUR[unite])
        if ga is None:
            lignes.append(f"• <b>{unite}</b> : {tendance}, pas de zone")
            continue
        s = sc.sens
        vues[unite] = vue(unite, bougies, sc, ga, d, maintenant)
        sens_txt = "ACHAT" if s == 1 else "VENTE"
        zone = f"{chiffre(ga.haut_zone)} – {chiffre(ga.bas_zone)}"
        touche = ((recentes["bas"] if s == 1 else -recentes["haut"]) <= ga.haut_zone * s).any()
        dedans = touche and prix * s >= ga.niveau_786 * s
        lignes.append(f"• <b>{unite}</b> : {tendance}, {sens_txt} {nom_ga(ga)} <b>{zone}</b>"
                      + (" ← zone atteinte" if dedans else ""))
        cle = f"{unite}_{s}_{chiffre(sc.prix_h)}_{nom_ga(ga)}"
        details = (f"{sens_txt} {nom_ga(ga)} : <b>{zone}</b>\nStop prévu : {chiffre(ga.stop)}\n"
                   f"Prix actuel : {chiffre(prix)} ({heure(maintenant)})")
        if dedans and unite != "H4":                      # H4 : message détaillé déjà fait par analyser()
            evenements.append(("zone_" + cle, f"🟧 <b>LE PRIX ATTEINT LA GOLDEN AREA {unite} — {NOM_ACTIF}</b>\n{details}\n\n"
                               "➡️ Attendre une confirmation avant d'entrer. "
                               "Le signal 🔔 n'est calculé que pour les zones H4.", vues[unite]))
        elif not dedans and unite in ANNONCER_NOUVELLE:
            evenements.append(("nouvelle_" + cle, f"🆕 <b>GOLDEN AREA {unite} — {NOM_ACTIF}</b>\n{details}\n\n"
                               "➡️ Rien à faire pour l'instant : tu seras prévenu quand le prix y entrera.", vues[unite]))
    return "\n".join(lignes), evenements, vues


# ---------------------------------------------------------------- envoi et mémoire
def envoyer(texte):
    jeton, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    print("---- message ----\n" + texte)
    if not (jeton and chat):
        print("(TELEGRAM_TOKEN / TELEGRAM_CHAT_ID absents : message non envoyé)")
        return False
    donnees = urllib.parse.urlencode({"chat_id": chat, "text": texte, "parse_mode": "HTML"}).encode()
    with urllib.request.urlopen(f"https://api.telegram.org/bot{jeton}/sendMessage", donnees, timeout=30) as r:
        if r.status != 200:
            raise RuntimeError(f"Telegram a répondu {r.status}")
    return True


def envoyer_image(v):
    """Envoie le graphique après le message. Un échec est signalé mais ne bloque jamais les alertes."""
    jeton, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if v is None or not (jeton and chat):
        return False
    try:
        import graphique
        png = graphique.dessiner(v, DECALAGE)
        lim = uuid.uuid4().hex
        champs = {"chat_id": chat, "caption": f"{v['titre']} — photo au moment de l'alerte", "disable_notification": "true"}
        corps = "".join(f'--{lim}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{x}\r\n' for k, x in champs.items())
        corps += (f'--{lim}\r\nContent-Disposition: form-data; name="photo"; filename="graphique.png"\r\n'
                  "Content-Type: image/png\r\n\r\n")
        demande = urllib.request.Request(f"https://api.telegram.org/bot{jeton}/sendPhoto",
                                         corps.encode() + png + f"\r\n--{lim}--\r\n".encode(),
                                         {"Content-Type": f"multipart/form-data; boundary={lim}"})
        with urllib.request.urlopen(demande, timeout=60) as r:
            print(f"(image envoyée : {v['titre']}, {len(png) // 1024} Ko, réponse {r.status})")
        return True
    except Exception as e:                                # le message texte est déjà parti
        print(f"(IMAGE NON ENVOYÉE : {type(e).__name__} {e})")
        return False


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
    p.add_argument("--bilan", action="store_true", help="envoyer le bilan du journal")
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
    vues = {}
    if not a.rejouer:                                     # les CSV du labo n'ont pas de H1
        tableau, autres, vues = toutes_les_zones(d, maintenant)
        resume += "\n\n<b>Golden Areas par unité</b>\n" + tableau
        evenements += autres
    print(f"[{maintenant:%Y-%m-%d %H:%M} UTC]\n{resume}")

    if a.rejouer:
        for cle, texte, _ in evenements:
            print(f"\n[{cle}]\n{texte}")
        return
    etat = lire_etat()
    if a.resume:
        envoyer(resume)
        # une seule image : la zone H4, sinon la première unité qui a une zone
        envoyer_image(next((vues[u] for u in ("H4", "H1", "M15", "D1", "W1") if u in vues), None))
    for cle, texte, v in evenements:
        if cle not in etat["envoyes"] and envoyer(texte):     # mémorisé seulement s'il est parti
            etat["envoyes"].append(cle)
            envoyer_image(v)
    # Indicateurs du cours Forex (Step Index) : une panne ne bloque jamais FIBO2.0
    try:
        import forex
        forex.surveiller(etat, envoyer, envoyer_image, resume=a.resume)
    except Exception as e:
        print(f"(FOREX EN PANNE : {type(e).__name__} {e})")
    ecrire_etat(etat)

    # Journal : zones, clusters et signaux suivis jusqu'à leur résultat ; bilan le dimanche soir
    journal = carnet.lire()
    carnet.mettre_a_jour(journal, d, series_par_unite(d, maintenant), K_INDICATEUR, maintenant)
    carnet.ecrire(journal)                                # enregistré même si l'envoi du bilan échoue
    du = carnet.bilan_du(journal, maintenant)
    if (a.bilan or du) and envoyer(carnet.bilan(journal, maintenant, NOM_ACTIF)) and du:
        journal["dernier_bilan"] = du
        carnet.ecrire(journal)


if __name__ == "__main__":
    main()
