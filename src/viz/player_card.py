import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from highlight_text import fig_text
from mplsoccer import PyPizza

POIDS_PAR_LIGNE = {
    "Defenseur": {
        "actions_def_90": 0.30,
        "passes_prog_90": 0.25,
        "contre_pressings_90": 0.20,
        "pct_passes": 0.15,
        "conduites_prog_90": 0.10,
        "entrees_surface_90": 0.00,
        "xg_90": 0.00,
        "xa_90": 0.00,
    },
    "Milieu": {
        "passes_prog_90": 0.25,
        "xa_90": 0.20,
        "conduites_prog_90": 0.15,
        "contre_pressings_90": 0.15,
        "pct_passes": 0.15,
        "actions_def_90": 0.10,
        "entrees_surface_90": 0.00,
        "xg_90": 0.00,
    },
    "Attaquant": {
        "xg_90": 0.35,
        "entrees_surface_90": 0.25,
        "xa_90": 0.20,
        "conduites_prog_90": 0.15,
        "contre_pressings_90": 0.05,
        "passes_prog_90": 0.00,
        "pct_passes": 0.00,
        "actions_def_90": 0.00,
    },
}


def _determiner_ligne(poste: str) -> str:
    """Regroupe les 25 postes StatsBomb en 3 grandes familles tactiques."""
    p = str(poste).lower()
    if "back" in p:
        return "Defenseur"
    if "forward" in p or "striker" in p or "wing" in p:
        return "Attaquant"
    return "Milieu"


def _couleur_jauge(score: float) -> str:
    """Retourne une couleur selon le niveau de la jauge (0-100)."""
    if score >= 85:
        return "#00e676"  # Élite (Vert néon)
    if score >= 70:
        return "#29b6f6"  # Très bon (Bleu cyan)
    if score >= 50:
        return "#ffd740"  # Moyen (Jaune/Or)
    return "#ff5252"      # Faible (Rouge)


def afficher_fiche_scouting(
    df_joueurs: pd.DataFrame,
    nom_joueur: str,
    df_bio: pd.DataFrame = None,
):
    """
    Affiche une fiche scouting horizontale complète (identité + bilan saison + 8 jauges percentiles)
    sans nécessiter de photo joueur.
    """
    df = df_joueurs[df_joueurs["poste_principal"] != "Goalkeeper"].copy()

    if df_bio is not None:
        df = df.merge(df_bio, on=["equipe", "joueur"], how="left")

    matchs = df[df["joueur"].str.contains(nom_joueur, case=False, na=False)]
    if matchs.empty:
        print(f"Joueur '{nom_joueur}' introuvable.")
        return

    idx = matchs.index[0]
    j = df.loc[idx]

    criteres = [
        ("Progression par la passe", "passes_prog_90", "/90"),
        ("Conduites progressives", "conduites_prog_90", "/90"),
        ("Entrées dans la surface", "entrees_surface_90", "/90"),
        ("Danger devant le but (xG)", "xg_90", "/90"),
        ("Création d'occasions (xA)", "xa_90", "/90"),
        ("Précision de passe", "pct_passes", "%"),
        ("Activité défensive", "actions_def_90", "/90"),
        ("Intensité contre-pressing", "contre_pressings_90", "/90"),
    ]

    # Calcul des percentiles (0 à 100) et de l'INDEX pondéré par poste
    ligne_joueur = _determiner_ligne(j["poste_principal"])
    grille_poids = POIDS_PAR_LIGNE[ligne_joueur]

    jauges = []
    index_pondere = 0.0

    for label, col, unite in criteres:
        pct_serie = df[col].rank(pct=True) * 100
        score = round(float(pct_serie.loc[idx]), 1)
        val_brute = j[col]
        texte_stat = f"{val_brute:.2f} {unite}" if unite == "/90" else f"{val_brute:.1f}{unite}"
        jauges.append((label, score, texte_stat))
        index_pondere += score * grille_poids.get(col, 0.0)

    note_globale = int(round(index_pondere))

    # --- DESSIN DE LA FICHE (FORMAT 16:9) ---
    fig, ax = plt.subplots(figsize=(13, 7.5))
    fig.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # 1. Cadre principal
    cadre = patches.FancyBboxPatch(
        (1.5, 2), 97, 96,
        boxstyle="round,pad=0.5,rounding_size=2",
        facecolor="#161b22", edgecolor="#30363d", linewidth=2
    )
    ax.add_patch(cadre)

    # 2. Bandeau supérieur (Identité)
    bandeau = patches.FancyBboxPatch(
        (3, 77), 94, 19,
        boxstyle="round,pad=0.3,rounding_size=1.5",
        facecolor="#1f2937", edgecolor="#374151", linewidth=1.2
    )
    ax.add_patch(bandeau)

    # Badge Note Globale à droite du bandeau
    badge = patches.FancyBboxPatch(
        (85, 79.5), 10, 14,
        boxstyle="round,pad=0.2,rounding_size=1.2",
        facecolor="#e32221" if "leverkusen" in j["equipe"].lower() else "#2563eb",
        edgecolor="white", linewidth=1.5
    )
    ax.add_patch(badge)
    ax.text(90, 88.5, str(note_globale), fontsize=24, fontweight="bold", color="white", ha="center", va="center")
    ax.text(90, 82.0, f"INDEX {ligne_joueur[:3].upper()}", fontsize=8.5, fontweight="bold", color="#e5e7eb", ha="center", va="center")

    # Nom, Club, Poste & Bio
    numero_txt = f"#{int(j['numero'])}  " if "numero" in j and pd.notna(j["numero"]) and j["numero"] != "-" else ""
    ax.text(5.5, 90.5, f"{numero_txt}{j['joueur'].upper()}", fontsize=20, fontweight="bold", color="white", va="center")

    nat_txt = j["nationalite"] if "nationalite" in j and pd.notna(j["nationalite"]) else "N/A"
    sous_titre = f"{j['equipe']}   •   {j['poste_principal']}   •   {nat_txt}"
    ax.text(5.5, 82.5, sous_titre, fontsize=11, color="#9ca3af", va="center")

    # 3. Colonne de gauche : Bilan Chiffré Saison (4 cartes KPI)
    ax.text(5.5, 71.5, "BILAN SAISON (2023-2024)", fontsize=11, fontweight="bold", color="#9ca3af")

    kpis = [
        ("TEMPS DE JEU", f"{int(j['minutes_jouees'])} min", f"{int(j['titularisations'])} tit. / {int(j['matchs_joues'])} matchs"),
        ("BUTS / xG", f"{int(j['buts'])} buts", f"{j['xg']:.2f} xG cumulés"),
        ("PASSES D. / xA", f"{int(j['passes_cles'])} clés", f"{j['xa']:.2f} xA cumulés"),
        ("VOLUME PASSES", f"{int(j['passes_reussies'])}", f"{j['pct_passes']:.1f}% de réussite"),
    ]

    for i, (titre_kpi, val_kpi, sub_kpi) in enumerate(kpis):
        y_top = 56 - i * 16.5
        box = patches.FancyBboxPatch(
            (4.5, y_top), 27, 13.5,
            boxstyle="round,pad=0.2,rounding_size=1",
            facecolor="#0d1117", edgecolor="#30363d", linewidth=1
        )
        ax.add_patch(box)
        ax.text(6.2, y_top + 10.2, titre_kpi, fontsize=8.5, fontweight="bold", color="#8b949e")
        ax.text(6.2, y_top + 5.5, val_kpi, fontsize=14, fontweight="bold", color="white")
        ax.text(6.2, y_top + 1.8, sub_kpi, fontsize=9, color="#58a6ff")

    # 4. Colonne de droite : 8 Jauges Percentiles Bundesliga
    ax.text(36, 71.5, "PROFIL STATISTIQUE (PERCENTILES BUNDESLIGA)", fontsize=11, fontweight="bold", color="#9ca3af")

    for i, (label, score, texte_stat) in enumerate(jauges):
        y_bar = 63.5 - i * 8.1

        ax.text(36, y_bar + 2.6, label, fontsize=10.5, fontweight="bold", color="#e6edf3")
        ax.text(95.5, y_bar + 2.6, f"{int(round(score))}/100  ({texte_stat})", fontsize=9.5, color="#8b949e", ha="right")

        fond_jauge = patches.FancyBboxPatch(
            (36, y_bar - 1.2), 59.5, 2.4,
            boxstyle="round,pad=0,rounding_size=0.8",
            facecolor="#21262d", edgecolor="none"
        )
        ax.add_patch(fond_jauge)

        largeur = max(1.5, (score / 100.0) * 59.5)
        barre = patches.FancyBboxPatch(
            (36, y_bar - 1.2), largeur, 2.4,
            boxstyle="round,pad=0,rounding_size=0.8",
            facecolor=_couleur_jauge(score), edgecolor="none"
        )
        ax.add_patch(barre)

    plt.tight_layout()
    plt.show()


def comparer_joueurs_pizza(
    df_joueurs: pd.DataFrame,
    joueur_1: str,
    joueur_2: str,
    couleur_1: str = "#e32221",
    couleur_2: str = "#29b6f6",
):
    """
    Affiche un Pizza Chart comparatif (percentiles 0-100 sur la Bundesliga)
    entre deux joueurs de champ via mplsoccer.PyPizza.
    """
    df = df_joueurs[df_joueurs["poste_principal"] != "Goalkeeper"].copy().reset_index(drop=True)

    m1 = df[df["joueur"].str.contains(joueur_1, case=False, na=False)]
    m2 = df[df["joueur"].str.contains(joueur_2, case=False, na=False)]

    if m1.empty:
        print(f"Joueur '{joueur_1}' introuvable.")
        return
    if m2.empty:
        print(f"Joueur '{joueur_2}' introuvable.")
        return

    idx1, idx2 = m1.index[0], m2.index[0]
    j1, j2 = df.loc[idx1], df.loc[idx2]

    metriques = [
        ("Passes\ntentées", "passes_tentees_90"),
        ("% Passes\nréussies", "pct_passes"),
        ("Passes\nprogressives", "passes_prog_90"),
        ("Conduites\nprogressives", "conduites_prog_90"),
        ("Entrées\nsurface", "entrees_surface_90"),
        ("Tirs\n/90", "tirs_90"),
        ("xG\n/90", "xg_90"),
        ("Passes\nclés", "passes_cles_90"),
        ("xA\n/90", "xa_90"),
        ("Contre-\npressings", "contre_pressings_90"),
        ("Actions\ndéfensives", "actions_def_90"),
    ]

    labels = [m[0] for m in metriques]
    vals_1 = []
    vals_2 = []

    for _, col in metriques:
        pct = df[col].rank(pct=True) * 100
        vals_1.append(int(round(pct.loc[idx1])))
        vals_2.append(int(round(pct.loc[idx2])))

    baker = PyPizza(
        params=labels,
        background_color="#0f1117",
        straight_line_color="#30363d",
        straight_line_lw=1,
        last_circle_color="#8b949e",
        last_circle_lw=1.5,
        other_circle_lw=0.8,
        other_circle_color="#30363d",
        inner_circle_size=18,
    )

    fig, ax = baker.make_pizza(
        vals_1,
        compare_values=vals_2,
        figsize=(9.5, 9.5),
        color_blank_space="same",
        blank_alpha=0.25,
        kwargs_slices=dict(
            facecolor=couleur_1, edgecolor="#0f1117", zorder=2, linewidth=1.5, alpha=0.85
        ),
        kwargs_compare=dict(
            facecolor=couleur_2, edgecolor="#0f1117", zorder=3, linewidth=1.5, alpha=0.65
        ),
        kwargs_params=dict(
            color="#e6edf3", fontsize=10.5, fontweight="bold", va="center"
        ),
        kwargs_values=dict(
            color="white",
            fontsize=9.5,
            fontweight="bold",
            zorder=4,
            bbox=dict(
                edgecolor=couleur_1,
                facecolor="#161b22",
                boxstyle="round,pad=0.2",
                lw=1.2,
            ),
        ),
        kwargs_compare_values=dict(
            color="white",
            fontsize=9.5,
            fontweight="bold",
            zorder=4,
            bbox=dict(
                edgecolor=couleur_2,
                facecolor="#161b22",
                boxstyle="round,pad=0.2",
                lw=1.2,
            ),
        ),
    )

    # Ajustement de la marge supérieure pour aérer le titre et le haut du radar
    fig.subplots_adjust(top=0.82, bottom=0.07)

    # Titre unique bicolore encadré
    fig_text(
        0.5, 0.965,
        f"<{j1['joueur']}>   vs   <{j2['joueur']}>",
        size=18,
        fontweight="bold",
        ha="center",
        color="white",
        highlight_textprops=[
            {"color": couleur_1, "bbox": {"facecolor": "#161b22", "edgecolor": couleur_1, "boxstyle": "round,pad=0.25", "lw": 1.5}},
            {"color": couleur_2, "bbox": {"facecolor": "#161b22", "edgecolor": couleur_2, "boxstyle": "round,pad=0.25", "lw": 1.5}},
        ],
    )
    fig.text(
        0.5, 0.905,
        f"{j1['equipe']} ({j1['poste_principal']})               {j2['equipe']} ({j2['poste_principal']})",
        size=10.5,
        ha="center",
        color="#9ca3af",
    )
    fig.text(
        0.5, 0.02,
        "Percentiles normalisés /90 min • Référentiel : Bundesliga 2023-2024 (Données StatsBomb)",
        size=9, ha="center", color="#8b949e"
    )

    plt.show()