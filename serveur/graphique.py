"""Image du graphique jointe aux alertes : même vue que l'affichage simple de Fibo2_Zones.

Bougies, Golden Area (jaune), clusters (violet), entrée, stop, objectif et mouvement mesuré L → H.
Photo prise au moment de l'alerte ; format carré, textes assez gros pour un téléphone.
"""

import io

import matplotlib

matplotlib.use("Agg")                       # pas d'écran sur GitHub
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection, PatchCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FOND, TEXTE, GRIS, GRILLE = "#ffffff", "#1e1e1e", "#6e6e6e", "#ececec"
ZONE, CLUSTER = "#ffe08a", "#9c27b0"
VERT, ROUGE, BLEU = "#00823c", "#c81e1e", "#005fc8"
MIN_BOUGIES, MAX_BOUGIES = 60, 130


def _position(b, t, duree, prix, colonne):
    """Rang (dans b) de la bougie qui porte l'extrême `prix` de la bougie commencée à t ; None si hors de b."""
    dans = b[(b["heure"] >= t) & (b["heure"] < t + duree)]
    if dans.empty:
        return None
    return int((dans[colonne] - prix).abs().idxmin())


def _etiquettes(ax, textes, x, y_min, y_max):
    """Prix écrits à droite, rangés de haut en bas et écartés s'ils se touchent."""
    ecart = (y_max - y_min) * 0.056
    textes = sorted(textes, key=lambda e: -e[0])
    y = [p for p, _, _ in textes]
    for k in range(1, len(y)):
        y[k] = min(y[k], y[k - 1] - ecart)
    bas = y_min + ecart / 2
    if y[-1] < bas:                          # la pile déborde en bas : on la remonte
        y[-1] = bas
        for k in range(len(y) - 2, -1, -1):
            y[k] = max(y[k], y[k + 1] + ecart)
    marge = ax.get_xlim()[1] - x
    for (p, texte, c), yy in zip(textes, y):
        ax.plot([x, x + marge * 0.10], [p, yy], color=c, lw=1.2, clip_on=False, zorder=6)
        ax.text(x + marge * 0.12, yy, texte, color="white", fontsize=13, fontweight="bold", va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc=c, ec="none"), zorder=7, clip_on=False)


def dessiner(v, decalage):
    """Renvoie l'image PNG (octets). `v` = dictionnaire préparé par surveiller.vue()."""
    s, b = v["sens"], v["bougies"].reset_index(drop=True)
    dec = v.get("decimales", 1)                # chiffres après la virgule (EURUSD : 5)
    cote, oppose = ("bas", "haut") if s == 1 else ("haut", "bas")
    i_h = _position(b, v["t_h"], v["duree"], v["h"], oppose)
    i_l = None if v["t_l"] is None else _position(b, v["t_l"], v["duree"], v["l"], cote)
    n = len(b)
    voulu = n - (i_l if i_l is not None else i_h if i_h is not None else 0) + 8
    debut = max(0, n - min(max(voulu, MIN_BOUGIES), MAX_BOUGIES))
    w = b.iloc[debut:]
    x = np.arange(debut, n)
    x1 = max(debut, i_h) if i_h is not None else debut
    fin = n + 2                                # fin des traits ; les prix sont écrits après

    niveaux = [v["entree"], v["stop"], v["objectif"], v["haut_zone"], v["bas_zone"]]
    bas, haut = min(w["bas"].min(), *niveaux), max(w["haut"].max(), *niveaux)
    marge = (haut - bas) * 0.05
    bas, haut = bas - marge, haut + marge

    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=150, facecolor=FOND)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.865, bottom=0.065)
    ax.set_xlim(debut - 1, fin + (n - debut) * 0.47)
    ax.set_ylim(bas, haut)
    ax.set_facecolor(FOND)
    ax.set_yticks([])
    for bord in ax.spines.values():
        bord.set_visible(False)

    # Golden Area, clusters, mouvement mesuré
    ax.add_patch(Rectangle((x1, min(v["haut_zone"], v["bas_zone"])), fin - x1, abs(v["haut_zone"] - v["bas_zone"]),
                           fc=ZONE, ec="none", zorder=1))
    textes = []
    for a, z in v["clusters"]:
        milieu, demi = (a + z) / 2, max(abs(z - a) / 2, (haut - bas) * 0.004)
        ax.add_patch(Rectangle((x1, milieu - demi), fin - x1, 2 * demi, fc=CLUSTER, ec="none", alpha=0.75, zorder=2))
    if v["clusters"]:
        milieu = sum(v["clusters"][0]) / 2
        textes.append((milieu, f"CLUSTER {milieu:.{dec}f}", CLUSTER))
    if i_l is not None and i_h is not None:
        if i_l >= debut:
            ax.plot([i_l, i_h], [v["l"], v["h"]], color=GRIS, ls=":", lw=1.8, zorder=3)
        for i, p, nom, dessus in ((i_l, v["l"], "L", s == -1), (i_h, v["h"], "H", s == 1)):
            if i >= debut:
                ax.annotate(nom, (i, p), (0, 5 if dessus else -5), textcoords="offset points", ha="center",
                            va="bottom" if dessus else "top", fontsize=14, fontweight="bold", color=TEXTE, zorder=6)

    # Bougies neutres (creuses = montée, pleines = baisse) : le vert et le rouge sont réservés au plan
    ax.add_collection(LineCollection([[(i, l), (i, h)] for i, l, h in zip(x, w["bas"], w["haut"])],
                                     colors=GRIS, linewidths=1.0, zorder=4))
    mini = (haut - bas) * 0.0015
    for monte, c in ((True, FOND), (False, "#4a4a4a")):
        corps = [Rectangle((i - 0.35, min(o, f)), 0.7, max(abs(f - o), mini))
                 for i, o, f in zip(x, w["ouverture"], w["cloture"]) if (f >= o) == monte]
        ax.add_collection(PatchCollection(corps, fc=c, ec="#4a4a4a", lw=0.8, zorder=5))

    for p, nom, c in ((v["entree"], "ENTRÉE", VERT), (v["stop"], "STOP", ROUGE), (v["objectif"], "OBJECTIF", BLEU)):
        ax.plot([x1, fin], [p, p], color=c, lw=2.2, zorder=5.5, solid_capstyle="butt",
                ls=(0, (4, 1.5)) if nom == "STOP" else "-")       # tirets : stop reconnaissable sans la couleur
        textes.append((p, f"{nom} {p:.{dec}f}", c))
    ax.plot([n - 1, fin], [v["prix"]] * 2, color=TEXTE, lw=1.2, ls="--", zorder=5.6)
    textes.append((v["prix"], f"PRIX {v['prix']:.{dec}f}", TEXTE))
    _etiquettes(ax, textes, fin, bas, haut)

    if v.get("t_signal") is not None:
        i = int(b["heure"].searchsorted(v["t_signal"]))
        if debut <= i < n:
            ax.annotate("signal", (i, b[cote].iloc[i]), (0, -34 * s), textcoords="offset points", ha="center",
                        va="top" if s == 1 else "bottom", fontsize=13, fontweight="bold", color=TEXTE,
                        arrowprops=dict(arrowstyle="-|>", color=TEXTE, lw=2), zorder=8)

    # Axe du temps (heure du téléphone) et titre
    graduations = np.linspace(debut + (n - debut) * 0.12, n - 4, 4).astype(int)
    longue = v["unite_affichee"] in ("W1", "D1")
    ax.set_xticks(graduations)
    ax.set_xticklabels([(b["heure"].iloc[i] if longue else b["heure"].iloc[i] + decalage)
                        .strftime("%d/%m/%y" if longue else "%d/%m %Hh") for i in graduations])
    ax.tick_params(axis="x", length=0, labelsize=12, labelcolor=GRIS)
    ax.grid(axis="x", color=GRILLE, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.03, 0.972, v["titre"], fontsize=18, fontweight="bold", color=TEXTE, va="top")
    fig.text(0.03, 0.918, v["sous_titre"], fontsize=13, color=GRIS, va="top")

    sortie = io.BytesIO()
    fig.savefig(sortie, format="png", facecolor=FOND)
    plt.close(fig)
    return sortie.getvalue()
