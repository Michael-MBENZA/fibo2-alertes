"""Journal automatique : ce qui a été repéré, puis ce que le prix a fait ensuite.

Trois sortes de lignes, enregistrées dans `journal.json` :
- ZONE (W1, D1, H4, H1, M15) : ordre limite au 0,618 dès que la Golden Area devient active, stop sous
  le 0,786, objectif = moitié de la correction (H + entrée) / 2. Résultat : objectif ou stop, en R ;
- CLUSTER dans la GA active : au premier contact, « tenu » si le prix repart de 2 ATR dans le sens du
  trade avant d'aller 2 ATR contre (le hasard donne environ 50 %) ;
- SIGNAL M15 dans une GA H4 : entrée à l'ouverture suivante, stop et objectif du signal, en R.
Sans break-even ni sorties partielles : on mesure la qualité des niveaux, pas la gestion.

Rien ne regarde le futur : une ligne commence à la clôture de la bougie qui l'a rendue visible. Le suivi se
fait sur les bougies M15 closes, donc un lancement en retard de GitHub ne change pas les résultats
(rattrapage jusqu'à 3 jours). Si stop et objectif sont touchés dans la même bougie, on compte le stop.
"""

import json
from pathlib import Path

import pandas as pd

from fibo.clusters import clusters, origines
from fibo.donnees import DUREES
from fibo.fibonacci import scenarios, suivre_tous
from fibo.signaux import tous_les_signaux
from fibo.tendance import BAISSE, HAUSSE, tendance_par_bougie
from fibo.zigzag import zigzag

FICHIER = Path(__file__).with_name("journal.json")
DUREE = {**DUREES, "H1": pd.Timedelta(hours=1)}
RATTRAPAGE = pd.Timedelta(days=3)
DISTANCE = 2.0                         # × ATR, pour juger un cluster
SPREAD = 0.1
HEURE_BILAN = 18                       # dimanche, heure UTC
ASSEZ = 30                             # en dessous, trop peu de cas pour conclure
OUVERTS = ("attente", "en cours")


def lire():
    if FICHIER.exists():
        return json.loads(FICHIER.read_text(encoding="utf-8"))
    return {"debut": None, "dernier_bilan": None, "lignes": {}}


def ecrire(journal):
    FICHIER.write_text(json.dumps(journal, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- repérage
def zones_actives(unite, b, k):
    """Toutes les périodes où une GA est active : liste de dict avec debut, fin (None = encore active)."""
    zz = zigzag(b, k)
    tend = tendance_par_bougie(len(b), zz, 1).to_numpy()
    close = (b["heure"] + DUREE[unite]).tolist()
    liste = scenarios(zz)
    periodes = []
    for sc, sv in zip(liste, suivre_tous(liste, b)):
        voulu = HAUSSE if sc.sens == 1 else BAISSE
        courant = None
        for ligne in sv.itertuples():
            i = ligne.indice
            rang = int(ligne.ga_active) if not pd.isna(ligne.ga_active) and tend[i] == voulu else None
            if courant and rang != courant["rang"]:
                courant["fin"] = close[i]
                courant = None
            if rang is not None and courant is None:
                courant = {"unite": unite, "sc": sc, "rang": rang, "debut": close[i], "fin": None}
                periodes.append(courant)
        if courant and int(sv["indice"].iloc[-1]) < len(b) - 1:
            courant["fin"] = close[int(sv["indice"].iloc[-1]) + 1]
    return periodes, zz


def cle(p):
    return f"{p['unite']}_{p['sc'].sens}_{p['sc'].prix_h:.1f}_{p['rang']}"


def ajouter(journal, d, series, sensibilites, maintenant):
    """Nouvelles lignes, et fin des zones disparues avant d'avoir été touchées."""
    lignes = journal["lignes"]
    premier = journal["debut"] is None
    if premier:
        journal["debut"] = maintenant.isoformat()
    depuis = max(pd.Timestamp(journal["debut"]), maintenant - RATTRAPAGE)

    for unite, b in series.items():
        periodes, zz = zones_actives(unite, b, sensibilites[unite])
        for p in periodes:
            debut = maintenant if premier and p["fin"] is None else p["debut"]
            if not (premier and p["fin"] is None) and p["debut"] <= depuis:
                continue
            sc, s = p["sc"], p["sc"].sens
            ga = sc.gas[p["rang"]]
            base = {"cle": cle(p), "unite": unite, "sens": s, "h": sc.prix_h, "debut": debut.isoformat(),
                    "curseur": debut.isoformat(), "retiree": None, "etat": "attente"}
            nom = f"{cle(p)}_{p['debut']:%Y%m%d%H%M}"
            lignes.setdefault("zone_" + nom, {"sorte": "zone", **base, "haut": ga.haut_zone, "entree": ga.bas_zone,
                                              "stop": ga.stop})
            hi, lo = ga.haut_zone * s, ga.bas_zone * s
            for a, z, _ in clusters(sc.prix_h * s, origines(zz, sc), sc.atr):
                if a <= hi and z >= lo:
                    milieu = round((a + z) / 2 * s, 2)
                    lignes.setdefault(f"cluster_{nom}_{milieu}", {"sorte": "cluster", **base, "entree": milieu,
                                                                  "distance": DISTANCE * sc.atr})
        for x in lignes.values():
            if x["unite"] != unite or x["etat"] != "attente" or x["retiree"]:
                continue
            for p in periodes:
                if cle(p) == x["cle"] and p["fin"] is not None and p["debut"] <= pd.Timestamp(x["debut"]) < p["fin"]:
                    x["retiree"] = p["fin"].isoformat()

    # Signaux M15 dans les GA H4, dans le sens de la tendance H4
    h4 = series["H4"]
    tout = pd.concat([d["M15"], d["M15_en_cours"]], ignore_index=True)
    zz = zigzag(h4, sensibilites["H4"])
    tend = tendance_par_bougie(len(h4), zz, 1).to_numpy()
    closes = h4["heure"] + DUREE["H4"]
    liste = scenarios(zz)
    for x in tous_les_signaux(liste, suivre_tous(liste, h4), h4, tout).itertuples():
        heure = tout["heure"].iloc[x.indice_signal] + DUREE["M15"]
        if x.indice_signal >= len(d["M15"]) or heure <= depuis:
            continue
        k = int(closes.searchsorted(heure, side="right")) - 1
        if tend[k] != (HAUSSE if x.sens == 1 else BAISSE):
            continue
        lignes.setdefault(f"signal_{x.sens}_{x.prix_h:.1f}_{heure:%Y%m%d%H%M}", {
            "sorte": "signal", "cle": "", "unite": "M15", "sens": x.sens, "h": x.prix_h, "debut": heure.isoformat(),
            "curseur": heure.isoformat(), "retiree": None, "etat": "en cours", "contact": heure.isoformat(),
            "entree": x.prix_entree, "stop": x.stop, "objectif": (x.prix_h + x.prix_b) / 2})


# ---------------------------------------------------------------- suivi
def suivre(x, m15):
    """Fait avancer une ligne sur les bougies M15 closes, jusqu'à son résultat.

    `curseur` = première bougie à lire au prochain lancement ; il avance à l'entrée en position, pour ne
    jamais juger le trade sur des bougies antérieures à l'entrée."""
    s = x["sens"]
    suite = m15[m15["heure"] >= pd.Timestamp(x["curseur"])]
    retiree = pd.Timestamp(x["retiree"]) if x["retiree"] else None

    def finir(etat, quand, r=None):
        x.update(etat=etat, fin=(quand + DUREE["M15"]).isoformat())
        if r is not None:
            x["r"] = round(r, 2)

    for b in suite.itertuples():
        o, haut, bas = (b.ouverture, b.haut, b.bas) if s == 1 else (-b.ouverture, -b.bas, -b.haut)
        e = x["entree"] * s
        if x["etat"] == "attente":
            if retiree is not None and b.heure >= retiree:
                return finir("annulé", b.heure - DUREE["M15"])
            if x["sorte"] == "zone" and "touchee" not in x and bas <= x["haut"] * s:
                x["touchee"] = b.heure.isoformat()
            if bas > e:
                if haut > x["h"] * s:
                    return finir("annulé", b.heure)
                continue
            if x["sorte"] == "cluster":
                if o <= e and b.heure < pd.Timestamp(x["debut"]) + DUREE["M15"]:
                    return finir("annulé", b.heure)           # déjà dépassé quand la zone est apparue
                x.update(etat="en cours", contact=b.heure.isoformat(), curseur=(b.heure + DUREE["M15"]).isoformat())
                if bas <= e - x["distance"]:
                    return finir("perdu", b.heure)
                continue
            e = min(o, e)                                      # exécuté au 0,618, ou mieux si déjà dessous
            if e <= x["stop"] * s:
                return finir("annulé", b.heure)
            x.update(etat="en cours", contact=b.heure.isoformat(), curseur=(b.heure + DUREE["M15"]).isoformat(), entree=e * s, objectif=(x["h"] + e * s) / 2)
            if bas <= x["stop"] * s:
                return finir("perdu", b.heure, -1 - SPREAD / (e - x["stop"] * s))
            continue
        if x["sorte"] == "cluster":
            if bas <= e - x["distance"]:
                return finir("perdu", b.heure)
            if haut >= e + x["distance"]:
                return finir("gagné", b.heure)
            continue
        stop, objectif = x["stop"] * s, x["objectif"] * s
        if bas <= stop:
            return finir("perdu", b.heure, (min(o, stop) - e - SPREAD) / (e - stop))
        if haut >= objectif:
            return finir("gagné", b.heure, (objectif - e - SPREAD) / (e - stop))
    if len(suite) and m15["heure"].iloc[-1] - pd.Timestamp(x["curseur"]) > pd.Timedelta(days=7):
        x["curseur"] = (m15["heure"].iloc[-1] + DUREE["M15"]).isoformat()      # rarement : évite un fichier qui change sans cesse


def mettre_a_jour(journal, d, series, sensibilites, maintenant):
    ajouter(journal, d, series, sensibilites, maintenant)
    for x in journal["lignes"].values():
        if x["etat"] in OUVERTS:
            suivre(x, d["M15"])


# ---------------------------------------------------------------- bilan
def _compte(lignes, en_r):
    finies = [x for x in lignes if x["etat"] in ("gagné", "perdu")]
    if not finies:
        return "aucun résultat pour l'instant"
    g = sum(x["etat"] == "gagné" for x in finies)
    if en_r:
        total = sum(x["r"] for x in finies)
        return f"{g} objectif{'s' * (g > 1)}, {len(finies) - g} stop{'s' * (len(finies) - g > 1)}, <b>{total:+.1f} R</b>"
    return f"{g} sur {len(finies)} {'ont' if g > 1 else 'a'} tenu (<b>{100 * g / len(finies):.0f} %</b>)"


def _bloc(lignes):
    par = {s: [x for x in lignes if x["sorte"] == s] for s in ("zone", "cluster", "signal")}
    texte = ["<b>Golden Areas</b> (entrée au 0,618)"]
    unites = [u for u in ("W1", "D1", "H4", "H1", "M15") if any(x["unite"] == u and x["etat"] in ("gagné", "perdu") for x in par["zone"])]
    texte += [f"• {u} : {_compte([x for x in par['zone'] if x['unite'] == u], True)}" for u in unites] or ["• aucun résultat pour l'instant"]
    texte.append(f"<b>Clusters</b> : {_compte(par['cluster'], False)}")
    texte.append(f"<b>Signaux M15</b> : {_compte(par['signal'], True)}")
    return "\n".join(texte)


def bilan(journal, maintenant, nom_actif):
    lignes = list(journal["lignes"].values())
    semaine = [x for x in lignes if "fin" in x and pd.Timestamp(x["fin"]) > maintenant - pd.Timedelta(days=7)]
    suivies = [x for x in lignes if x["etat"] in OUVERTS]
    finis = sum(x["etat"] in ("gagné", "perdu") for x in lignes)
    texte = (f"📒 <b>BILAN DE LA SEMAINE — {nom_actif}</b>\n\n<b>7 DERNIERS JOURS</b>\n{_bloc(semaine)}\n\n"
             f"<b>DEPUIS LE {pd.Timestamp(journal['debut']):%d/%m/%Y}</b>\n{_bloc(lignes)}\n\n"
             f"En cours de suivi : {sum(x['sorte'] == 'zone' for x in suivies)} zone(s), "
             f"{sum(x['sorte'] == 'cluster' for x in suivies)} cluster(s), {sum(x['sorte'] == 'signal' for x in suivies)} signal(aux)\n\n"
             "<b>Repère</b> : au hasard, un cluster tient environ 50 % du temps et les zones donnent environ 0 R.")
    if finis < ASSEZ:
        texte += f"\n⚠️ {finis} résultat(s) seulement : trop peu pour conclure."
    return texte


def bilan_du(journal, maintenant):
    """Date du bilan à envoyer (dimanche 18 h UTC passé, pas encore envoyé), ou None."""
    dimanche = maintenant.normalize() - pd.Timedelta(days=(maintenant.dayofweek + 1) % 7) + pd.Timedelta(hours=HEURE_BILAN)
    if dimanche > maintenant:
        dimanche -= pd.Timedelta(days=7)
    if dimanche <= pd.Timestamp(journal["debut"]) or journal["dernier_bilan"] == dimanche.isoformat():
        return None
    return dimanche.isoformat()
