"""Règles des stratégies du cours Forex (docs/08_REGLES_INDICATEURS_FOREX.md).

Utilisé par le test sur l'historique (scripts/tester_strategies_forex.py) et par le
serveur d'alertes Telegram (serveur/forex.py) : les deux appliquent exactement le même code,
vérifié identique aux indicateurs MT5 (scripts/comparer_signaux_forex.py, 29/12/2026).

Chaque fonction de signaux renvoie une liste (i, sens, stop, objectif) : signal sur la bougie
close i, entrée à l'ouverture de i + 1, objectif None = 2 × le stop. Les sommets et creux
viennent du ZigZag ATR et ne sont utilisés qu'une fois confirmés.
"""

import numpy as np
import pandas as pd

from fibo.indicateurs import atr, rsi
from fibo.zigzag import zigzag

K_ZIGZAG = {"H1": 1.5, "H4": 2.0}     # comme FIBO (H1 : valeur du M15)
TOL_ZONE, TOL_DROITE, RATIO = 0.5, 0.3, 2.0
NB_POINTS = 80                        # sommets / creux récents pris pour les zones


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def vers_unite(valeurs_w1, w1, b):
    """Valeur de la dernière semaine CLOSE avant chaque bougie de `b`."""
    fin = (w1["heure"] + pd.Timedelta(days=7)).to_numpy()
    k = np.searchsorted(fin, b["heure"].to_numpy(), side="right") - 1
    v = np.asarray(valeurs_w1)[np.clip(k, 0, None)]
    return np.where(k >= 0, v, 0)


def tendance_mm(w1):
    """Moyennes 50 / 200 Weekly (leçon 56) : +1, −1, 0."""
    c = w1["cloture"].to_numpy()
    m50, m200 = sma(c, 50), sma(c, 200)
    t = np.where(m50 > m200, 1, np.where(m50 < m200, -1, 0))
    t[np.isnan(m200)] = 0
    return t


def tendance_macd(w1):
    """MACD Weekly (leçon 54) : histogramme ET signal au-dessus de 0 = +1, tous deux dessous = −1."""
    c = w1["cloture"]
    main = (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()).to_numpy()
    sig = sma(main, 9)
    t = np.where((main > 0) & (sig > 0), 1, np.where((main < 0) & (sig < 0), -1, 0))
    t[: 26 + 9] = 0
    return t


class Points:
    """Sommets et creux confirmés, dans l'ordre où on les découvre."""

    def __init__(self, b, k):
        z = zigzag(b, k).sort_values("indice_confirmation").reset_index(drop=True)
        self.z, self.pos = z, 0
        self.som, self.cre = [], []          # listes (indice, prix)

    def avancer(self, i):
        """Ajoute les points confirmés jusqu'à la bougie i ; renvoie True si un nouveau point est apparu."""
        neuf = False
        while self.pos < len(self.z) and self.z.at[self.pos, "indice_confirmation"] <= i:
            r = self.z.iloc[self.pos]
            (self.som if r["type"] == "sommet" else self.cre).append((int(r["indice"]), float(r["prix"])))
            self.pos, neuf = self.pos + 1, True
        return neuf


def zones(prix, tol):
    """Groupe les prix proches (< tol) ; garde les groupes d'au moins 2 contacts : (bas, haut, contacts)."""
    if len(prix) < 2:
        return []
    p = np.sort(np.asarray(prix))
    groupes, debut = [], 0
    for j in range(1, len(p) + 1):
        if j == len(p) or p[j] - p[j - 1] > tol:
            if j - debut >= 2:
                groupes.append((p[debut], p[j - 1], j - debut))
            debut = j
    return groupes



# ---------------------------------------------------------------- stratégies
def sr_et_droites(b, k):
    """Supports / résistances (rebond, cassure) et droites de tendance (cassure, rebond) : 4 listes de signaux."""
    c, o, h, l = (b[x].to_numpy() for x in ("cloture", "ouverture", "haut", "bas"))
    a = atr(b).to_numpy()
    pts = Points(b, k)
    out = {"S/R rebond": [], "S/R cassure": [], "Droite cassure": [], "Droite rebond": []}
    zs, zr, haussiere, baissiere = [], [], None, None
    for i in range(1, len(b)):
        if np.isnan(a[i]):
            continue
        if pts.avancer(i):
            tol = TOL_ZONE * a[i]
            zs = zones([p for _, p in pts.cre[-NB_POINTS:]], tol)
            zr = zones([p for _, p in pts.som[-NB_POINTS:]], tol)
            haussiere = meilleure_droite(pts.cre[-12:], c, i, +1, TOL_DROITE * a[i]) or haussiere
            baissiere = meilleure_droite(pts.som[-12:], c, i, -1, TOL_DROITE * a[i]) or baissiere
        dernier_creux = pts.cre[-1][1] if pts.cre else None
        dernier_sommet = pts.som[-1][1] if pts.som else None

        def prochaine_res(x):
            v = [z[0] for z in zr if z[0] > x]
            return min(v) if v else None

        def prochain_sup(x):
            v = [z[1] for z in zs if z[1] < x]
            return max(v) if v else None

        # --- S/R : rebond
        for bas_z, haut_z, _ in zs:
            if l[i] <= haut_z and l[i] >= bas_z - TOL_ZONE * a[i] and c[i] > haut_z and c[i] > o[i]:
                cible = prochaine_res(c[i])
                if cible:
                    out["S/R rebond"].append((i, 1, min(l[i], bas_z), cible))
                break
        for bas_z, haut_z, _ in zr:
            if h[i] >= bas_z and h[i] <= haut_z + TOL_ZONE * a[i] and c[i] < bas_z and c[i] < o[i]:
                cible = prochain_sup(c[i])
                if cible:
                    out["S/R rebond"].append((i, -1, max(h[i], haut_z), cible))
                break
        # --- S/R : cassure
        for bas_z, haut_z, _ in zr:
            if c[i] > haut_z >= c[i - 1] and dernier_creux is not None:
                cible = prochaine_res(c[i])
                if cible:
                    out["S/R cassure"].append((i, 1, dernier_creux, cible))
                break
        for bas_z, haut_z, _ in zs:
            if c[i] < bas_z <= c[i - 1] and dernier_sommet is not None:
                cible = prochain_sup(c[i])
                if cible:
                    out["S/R cassure"].append((i, -1, dernier_sommet, cible))
                break
        # --- droites
        for droite, sens in ((haussiere, 1), (baissiere, -1)):
            if droite is None:
                continue
            v = droite(i)
            if (c[i] - v) * sens < 0:              # cassure : clôture de l'autre côté
                if sens == 1 and dernier_sommet is not None:
                    cible = prochain_sup(c[i])
                    if cible:
                        out["Droite cassure"].append((i, -1, dernier_sommet, cible))
                    haussiere = None
                elif sens == -1 and dernier_creux is not None:
                    cible = prochaine_res(c[i])
                    if cible:
                        out["Droite cassure"].append((i, 1, dernier_creux, cible))
                    baissiere = None
            elif sens == 1 and l[i] <= v + TOL_DROITE * a[i] and c[i] > o[i]:
                cible = prochaine_res(c[i])
                if cible:
                    out["Droite rebond"].append((i, 1, min(l[i], v - TOL_DROITE * a[i]), cible))
            elif sens == -1 and h[i] >= v - TOL_DROITE * a[i] and c[i] < o[i]:
                cible = prochain_sup(c[i])
                if cible:
                    out["Droite rebond"].append((i, -1, max(h[i], v + TOL_DROITE * a[i]), cible))
    return out


def meilleure_droite(points, c, i, sens, tol):
    """Droite la plus récente qui passe par 2 points (creux montants ou sommets descendants), touchée au moins
    3 fois, jamais clôturée de l'autre côté depuis son 1er point. Renvoie une fonction indice -> prix."""
    meilleur = None
    for x in range(len(points)):
        for y in range(x + 1, len(points)):
            (ia, pa), (ib, pb) = points[x], points[y]
            if (pb - pa) * sens <= 0:
                continue
            pente = (pb - pa) / (ib - ia)
            idx = np.arange(ia, i + 1)
            ligne = pa + pente * (idx - ia)
            if np.any((c[ia:i + 1] - ligne) * sens < -tol):
                continue
            contacts = sum(1 for (iz, pz) in points[x:] if abs(pz - (pa + pente * (iz - ia))) <= tol)
            if contacts >= 3 and (meilleur is None or ib > meilleur[0]):
                meilleur = (ib, pa, ia, pente)
    if meilleur is None:
        return None
    _, pa, ia, pente = meilleur
    return lambda j: pa + pente * (j - ia)


def divergence_rsi(b, k):
    """Divergence RSI 14 entre les 2 derniers creux (sommets) + cassure de la petite droite des sommets (creux)."""
    c = b["cloture"].to_numpy()
    r = rsi(b["cloture"]).to_numpy()
    pts, out, attente, utilises = Points(b, k), [], None, set()
    for i in range(1, len(b)):
        if pts.avancer(i):
            for sens, liste in ((1, pts.cre), (-1, pts.som)):
                if len(liste) >= 2:
                    (i1, p1), (i2, p2) = liste[-2], liste[-1]
                    if (p2 - p1) * sens < 0 and (r[i2] - r[i1]) * sens > 0 and i2 not in utilises:
                        attente = (sens, p2, i, i2)
                        utilises.add(i2)
        if attente is None:
            continue
        sens, extreme, depuis, _ = attente
        if (c[i] - extreme) * sens < 0 or i - depuis > 30:      # divergence annulée ou trop vieille
            attente = None
            continue
        autres = pts.som if sens == 1 else pts.cre
        if len(autres) < 1:
            continue
        if len(autres) >= 2 and (autres[-1][1] - autres[-2][1]) * sens < 0:
            (ia, pa), (ib, pb) = autres[-2], autres[-1]
            niveau = pa + (pb - pa) / (ib - ia) * (i - ia)
        else:
            niveau = autres[-1][1]
        if (c[i] - niveau) * sens > 0:
            out.append((i, sens, extreme, None))
            attente = None
    return out


def croisements(b, tend, rapide, lente, k, filtre=None):
    """Croisement rapide / lente dans le sens de `tend` ; stop au dernier creux / sommet ; objectif 2R."""
    pts, out = Points(b, k), []
    for i in range(1, len(b)):
        pts.avancer(i)
        s = tend[i]
        if s == 0 or np.isnan(rapide[i - 1]) or np.isnan(lente[i - 1]):
            continue
        ok = lambda j: (rapide[j] - lente[j]) * s > 0 and (filtre is None or filtre(j, s))  # noqa: E731
        if ok(i) and not ok(i - 1):
            ext = (pts.cre if s == 1 else pts.som)
            if ext:
                out.append((i, s, ext[-1][1], None))
    return out


def moyennes_50_200(b, tend, k):
    """Leçon 56 : croisement 50 / 200 dans le sens de la tendance, sur une bougie qui clôture au-delà des deux."""
    c = b["cloture"].to_numpy()
    m50, m200 = sma(c, 50), sma(c, 200)
    pts, out, croise = Points(b, k), [], 0
    for i in range(1, len(b)):
        pts.avancer(i)
        if np.isnan(m200[i - 1]):
            continue
        if (m50[i] - m200[i]) * (m50[i - 1] - m200[i - 1]) <= 0 and m50[i] != m200[i]:
            croise = 1 if m50[i] > m200[i] else -1       # nouveau croisement : une seule entrée possible
        s = croise
        if s == 0 or tend[i] != s or (m50[i] - m200[i]) * s <= 0:
            continue
        if (c[i] - max(m50[i], m200[i])) * s > 0 if s == 1 else (min(m50[i], m200[i]) - c[i]) > 0:
            ext = (pts.cre if s == 1 else pts.som)
            if ext:
                out.append((i, s, ext[-1][1], None))
            croise = 0
    return out, m50



# ---------------------------------------------------------------- stochastique (leçon 55)
def stochastique(b, k=5, ralenti=3, d=3):
    """Stochastique 5-3-3 comme MT5 : (%K, %D)."""
    plus_bas = b["bas"].rolling(k).min()
    plus_haut = b["haut"].rolling(k).max()
    num = (b["cloture"] - plus_bas).rolling(ralenti).sum()
    den = (plus_haut - plus_bas).rolling(ralenti).sum()
    pk = 100 * num / den.replace(0, np.nan)
    return pk.to_numpy(), pk.rolling(d).mean().to_numpy()


def tendance_sto(w1):
    """Tendance Weekly de la leçon 55 : MM 14 et 50 au-dessus de la 200 et clôture au-dessus des trois."""
    c = w1["cloture"]
    m14, m50, m200 = (c.rolling(n).mean() for n in (14, 50, 200))
    hausse = (m14 > m200) & (m50 > m200) & (c > m14) & (c > m50) & (c > m200)
    baisse = (m14 < m200) & (m50 < m200) & (c < m14) & (c < m50) & (c < m200)
    t = np.where(hausse, 1, np.where(baisse, -1, 0))
    t[m200.isna().to_numpy()] = 0
    return t


def signaux_stochastique(d1, tend, bas=20, haut=80):
    """Sortie de survente (surachat) dans le sens Weekly ; stop au plus bas (haut) de l'épisode."""
    pk, pd_ = stochastique(d1)
    l, h = d1["bas"].to_numpy(), d1["haut"].to_numpy()
    out = []
    for t in range(1, len(d1)):
        if np.isnan(pk[t - 1]) or np.isnan(pd_[t - 1]):
            continue
        s = tend[t]
        if s == 1:
            ok = pk[t] > bas and pd_[t] > bas and (pk[t - 1] <= bas or pd_[t - 1] <= bas) and pk[t] > pd_[t]
            zone = lambda j: pk[j] <= bas or pd_[j] <= bas  # noqa: E731
        elif s == -1:
            ok = pk[t] < haut and pd_[t] < haut and (pk[t - 1] >= haut or pd_[t - 1] >= haut) and pk[t] < pd_[t]
            zone = lambda j: pk[j] >= haut or pd_[j] >= haut  # noqa: E731
        else:
            continue
        if not ok:
            continue
        a = t - 1
        while a > 0 and zone(a - 1):
            a -= 1
        out.append((t, s, l[a:t + 1].min() if s == 1 else h[a:t + 1].max(), None))
    return out
