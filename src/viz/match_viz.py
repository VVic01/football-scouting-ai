import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch
import numpy as np

COORDS_POSTES = {
    "Goalkeeper": (6, 40),
    "Right Back": (22, 68),
    "Right Wing Back": (32, 72),
    "Right Center Back": (20, 54),
    "Center Back": (18, 40),
    "Left Center Back": (20, 26),
    "Left Back": (22, 12),
    "Left Wing Back": (32, 8),
    "Right Defensive Midfield": (34, 52),
    "Center Defensive Midfield": (32, 40),
    "Left Defensive Midfield": (34, 28),
    "Right Midfield": (44, 68),
    "Right Center Midfield": (42, 54),
    "Center Midfield": (40, 40),
    "Left Center Midfield": (42, 26),
    "Left Midfield": (44, 12),
    "Right Attacking Midfield": (50, 56),
    "Center Attacking Midfield": (48, 40),
    "Left Attacking Midfield": (50, 24),
    "Right Wing": (52, 68),
    "Left Wing": (52, 12),
    "Right Center Forward": (55, 50),
    "Center Forward": (56, 40),
    "Striker": (56, 40),
    "Left Center Forward": (55, 30),
}


def afficher_lineup(df_events_match: pd.DataFrame, df_tac_match: pd.DataFrame):
    """Dessine le terrain avec le 11 de départ et la formation des deux équipes."""
    infos = df_events_match.iloc[0]
    eq_dom, eq_ext = infos["domicile"], infos["exterieur"]

    starts = df_tac_match[df_tac_match["action"] == "Starting XI"]
    form_dom = int(starts[starts["equipe"] == eq_dom]["formation"].iloc[0])
    form_ext = int(starts[starts["equipe"] == eq_ext]["formation"].iloc[0])

    subs = df_tac_match[df_tac_match["action"] == "Substitution"]
    premier_index_sub = subs["index"].min() if not subs.empty else df_events_match["index"].max()

    avant_subs = df_events_match[
        (df_events_match["index"] < premier_index_sub) & (df_events_match["joueur"].notna())
    ]
    titulaires = avant_subs.groupby(["equipe", "joueur"], as_index=False)["poste"].first()

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#1e4620", line_color="#c7d5cc")
    fig, ax = pitch.draw(figsize=(13, 8))
    fig.set_facecolor("#121212")

    for _, row in titulaires[titulaires["equipe"] == eq_dom].iterrows():
        x, y = COORDS_POSTES.get(row["poste"], (30, 40))
        pitch.scatter(x, y, s=380, color="#e32221", edgecolors="white", linewidth=2, ax=ax, zorder=3)
        ax.text(x, y - 3.8, row["joueur"].split()[-1], color="white", fontsize=10, fontweight="bold", ha="center", zorder=4)

    for _, row in titulaires[titulaires["equipe"] == eq_ext].iterrows():
        xb, yb = COORDS_POSTES.get(row["poste"], (30, 40))
        x, y = 120 - xb, 80 - yb
        pitch.scatter(x, y, s=380, color="#fde100", edgecolors="black", linewidth=2, ax=ax, zorder=3)
        ax.text(x, y - 3.8, row["joueur"].split()[-1], color="white", fontsize=10, fontweight="bold", ha="center", zorder=4)

    ax.set_title(
        f"J{infos['journee']} | {eq_dom} ({form_dom}) vs {eq_ext} ({form_ext}) — {infos['date_match']}",
        color="white", fontsize=14, fontweight="bold", pad=15
    )
    plt.tight_layout()
    plt.show()


def afficher_shot_map(df_events_match: pd.DataFrame):
    """Affiche la carte des tirs du match (taille des points = xG, étoile = but)."""
    infos = df_events_match.iloc[0]
    eq_dom, eq_ext = infos["domicile"], infos["exterieur"]

    tirs = df_events_match[df_events_match["action"] == "Shot"].copy()

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#121212", line_color="#555555")
    fig, ax = pitch.draw(figsize=(13, 8))
    fig.set_facecolor("#121212")

    # Équipe domicile attaque vers la droite (coordonnées natives)
    tirs_dom = tirs[tirs["equipe"] == eq_dom]
    buts_dom = tirs_dom[tirs_dom["resultat_tir"] == "Goal"]
    rates_dom = tirs_dom[tirs_dom["resultat_tir"] != "Goal"]

    pitch.scatter(rates_dom["x"], rates_dom["y"], s=rates_dom["xg"] * 900 + 80,
                  color="#e32221", alpha=0.55, edgecolors="white", ax=ax, label=f"{eq_dom} (tirs)")
    pitch.scatter(buts_dom["x"], buts_dom["y"], s=buts_dom["xg"] * 900 + 180,
                  color="#e32221", marker="*", edgecolors="white", linewidth=1.5, ax=ax, zorder=5, label=f"{eq_dom} (but)")

    # Équipe extérieur attaque vers la gauche (miroir : 120 - x, 80 - y)
    tirs_ext = tirs[tirs["equipe"] == eq_ext]
    buts_ext = tirs_ext[tirs_ext["resultat_tir"] == "Goal"]
    rates_ext = tirs_ext[tirs_ext["resultat_tir"] != "Goal"]

    pitch.scatter(120 - rates_ext["x"], 80 - rates_ext["y"], s=rates_ext["xg"] * 900 + 80,
                  color="#fde100", alpha=0.55, edgecolors="white", ax=ax, label=f"{eq_ext} (tirs)")
    pitch.scatter(120 - buts_ext["x"], 80 - buts_ext["y"], s=buts_ext["xg"] * 900 + 180,
                  color="#fde100", marker="*", edgecolors="black", linewidth=1.5, ax=ax, zorder=5, label=f"{eq_ext} (but)")

    xg_dom, xg_ext = tirs_dom["xg"].sum(), tirs_ext["xg"].sum()
    ax.set_title(
        f"{eq_dom} ({len(buts_dom)} buts | {xg_dom:.2f} xG)  vs  {eq_ext} ({len(buts_ext)} buts | {xg_ext:.2f} xG)",
        color="white", fontsize=14, fontweight="bold", pad=15
    )
    ax.legend(loc="lower center", ncol=4, facecolor="#1e1e1e", edgecolor="none", labelcolor="white")
    plt.tight_layout()
    plt.show()


def afficher_carte_joueur(df_events_match: pd.DataFrame, nom_joueur: str):
    """Affiche la heatmap des ballons touchés et les flèches de passes d'un joueur sur un match."""
    df_j = df_events_match[
        df_events_match["joueur"].str.contains(nom_joueur, case=False, na=False)
    ].copy()

    if df_j.empty:
        print(f"Aucun événement trouvé pour '{nom_joueur}'.")
        return

    nom_complet = df_j["joueur"].iloc[0]
    infos = df_events_match.iloc[0]

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#121212", line_color="#555555")
    fig, ax = pitch.draw(figsize=(13, 8))
    fig.set_facecolor("#121212")

    # 1. Heatmap de toutes ses actions (zones d'influence)
    pitch.kdeplot(
        df_j["x"], df_j["y"], ax=ax,
        fill=True, levels=50, thresh=0.05, cmap="Reds", alpha=0.45, zorder=1
    )

    # 2. Flèches de ses passes (réussies vs ratées)
    passes = df_j[df_j["action"] == "Pass"]
    reussies = passes[passes["resultat_passe"].isna() | (passes["resultat_passe"] == "Complete")]
    ratees = passes[~passes.index.isin(reussies.index)]

    pitch.arrows(
        reussies["x"], reussies["y"], reussies["end_x"], reussies["end_y"],
        width=2, headwidth=5, color="#00e676", alpha=0.8, ax=ax, zorder=3, label=f"Passes réussies ({len(reussies)})"
    )
    pitch.arrows(
        ratees["x"], ratees["y"], ratees["end_x"], ratees["end_y"],
        width=1.5, headwidth=4, color="#ff5252", alpha=0.6, ax=ax, zorder=2, label=f"Passes ratées ({len(ratees)})"
    )

    ax.set_title(
        f"{nom_complet} — Heatmap & Passes | {infos['domicile']} vs {infos['exterieur']} (J{infos['journee']})",
        color="white", fontsize=13, fontweight="bold", pad=15
    )
    ax.legend(loc="lower center", ncol=2, facecolor="#1e1e1e", edgecolor="none", labelcolor="white")
    plt.tight_layout()
    plt.show()


def afficher_pass_network(
    df_events_match: pd.DataFrame,
    df_tac_match: pd.DataFrame,
    equipe: str = "Bayer Leverkusen",
    min_passes: int = 3,
):
    """
    Dessine le réseau de passes (Pass Network) d'une équipe avant son 1er remplacement :
    - Position des cercles = position moyenne (x, y) des passes réussies
    - Taille des cercles = nombre total de passes réussies
    - Épaisseur des lignes = volume d'échanges entre deux joueurs (>= min_passes)
    """
    infos = df_events_match.iloc[0]

    # 1. Trouver l'index du 1er remplacement de l'équipe (ou fin du match s'il n'y en a pas)
    subs_eq = df_tac_match[
        (df_tac_match["equipe"].str.contains(equipe, case=False, na=False))
        & (df_tac_match["action"] == "Substitution")
    ]
    index_coupure = subs_eq["index"].min() if not subs_eq.empty else df_events_match["index"].max()

    # 2. Filtrer les passes réussies de l'équipe sur cette période
    passes = df_events_match[
        (df_events_match["equipe"].str.contains(equipe, case=False, na=False))
        & (df_events_match["index"] < index_coupure)
        & (df_events_match["action"] == "Pass")
        & (df_events_match["resultat_passe"].isna() | (df_events_match["resultat_passe"] == "Complete"))
        & (df_events_match["receveur_passe"].notna())
    ].copy()

    if passes.empty:
        print(f"Aucune passe trouvée pour '{equipe}'.")
        return

    nom_equipe_complet = passes["equipe"].iloc[0]
    couleur = "#e32221" if "leverkusen" in nom_equipe_complet.lower() else "#fde100"

    # 3. Position moyenne et volume de passes par joueur
    positions = (
        passes.groupby("joueur", as_index=False)
        .agg(x_moy=("x", "mean"), y_moy=("y", "mean"), nb_passes=("id", "count"))
    )

    # 4. Compter les paires (passeur <-> receveur) sans distinction de sens pour l'épaisseur du lien
    passes["paire"] = passes.apply(
        lambda r: tuple(sorted([r["joueur"], r["receveur_passe"]])), axis=1
    )
    liens = passes.groupby("paire", as_index=False).agg(nb_echanges=("id", "count"))
    liens = liens[liens["nb_echanges"] >= min_passes]

    # 5. Dessin sur le terrain mplsoccer
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#121212", line_color="#555555")
    fig, ax = pitch.draw(figsize=(13, 8))
    fig.set_facecolor("#121212")

    pos_dict = positions.set_index("joueur")[["x_moy", "y_moy"]].to_dict("index")

    # Tracer les traits entre coéquipiers
    for _, row in liens.iterrows():
        j1, j2 = row["paire"]
        if j1 in pos_dict and j2 in pos_dict:
            x1, y1 = pos_dict[j1]["x_moy"], pos_dict[j1]["y_moy"]
            x2, y2 = pos_dict[j2]["x_moy"], pos_dict[j2]["y_moy"]
            epaisseur = row["nb_echanges"] * 0.45
            pitch.lines(
                x1, y1, x2, y2,
                lw=epaisseur, color="#ffffff", alpha=0.35, zorder=2, ax=ax
            )

    # Tracer les nœuds (joueurs)
    for _, row in positions.iterrows():
        nom_court = row["joueur"].split()[-1]
        taille = row["nb_passes"] * 14 + 120
        pitch.scatter(
            row["x_moy"], row["y_moy"], s=taille,
            color=couleur, edgecolors="white", linewidth=2, zorder=3, ax=ax
        )
        ax.text(
            row["x_moy"], row["y_moy"] - 3.5, nom_court,
            color="white", fontsize=10, fontweight="bold", ha="center", zorder=4
        )

    ax.set_title(
        f"Pass Network — {nom_equipe_complet} (avant 1er changement)\n"
        f"J{infos['journee']} : {infos['domicile']} vs {infos['exterieur']} ({infos['date_match']})",
        color="white", fontsize=13, fontweight="bold", pad=15
    )
    plt.tight_layout()
    plt.show()


def afficher_pressing_map(
    df_events_match: pd.DataFrame,
    equipe: str = "Bayer Leverkusen",
):
    """
    Affiche les actions défensives et le contre-pressing d'une équipe,
    avec la ligne verticale indiquant la hauteur moyenne du bloc.
    """
    infos = df_events_match.iloc[0]
    df_eq = df_events_match[
        df_events_match["equipe"].str.contains(equipe, case=False, na=False)
    ].copy()

    if df_eq.empty:
        print(f"Aucune donnée trouvée pour '{equipe}'.")
        return

    nom_equipe = df_eq["equipe"].iloc[0]

    # Actions défensives et pressing
    actions_def = ["Pressure", "Ball Recovery", "Interception", "Duel", "Block"]
    df_def = df_eq[
        (df_eq["action"].isin(actions_def)) | (df_eq["contre_pressing"] == True)
    ].copy()

    contre_press = df_def[df_def["contre_pressing"] == True]
    autres_def = df_def[df_def["contre_pressing"] != True]

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#121212", line_color="#555555")
    fig, ax = pitch.draw(figsize=(13, 8))
    fig.set_facecolor("#121212")

    # Heatmap légère des interventions
    pitch.kdeplot(
        df_def["x"], df_def["y"], ax=ax,
        fill=True, levels=40, thresh=0.05, cmap="YlOrRd", alpha=0.35, zorder=1
    )

    # Points d'actions défensives classiques vs Contre-pressing
    pitch.scatter(
        autres_def["x"], autres_def["y"], s=65,
        color="#29b6f6", alpha=0.75, edgecolors="white", linewidth=0.8,
        ax=ax, zorder=2, label=f"Actions défensives ({len(autres_def)})"
    )
    pitch.scatter(
        contre_press["x"], contre_press["y"], s=130, marker="D",
        color="#ff1744", alpha=0.95, edgecolors="white", linewidth=1.2,
        ax=ax, zorder=3, label=f"Contre-pressing ({len(contre_press)})"
    )

    # Ligne de hauteur moyenne du bloc défensif (PPDA / hauteur de récupération)
    x_moy = df_def["x"].mean()
    ax.axvline(x_moy, color="#00e676", linestyle="--", linewidth=2, zorder=4)
    ax.text(
        x_moy + 1.5, 76, f"Hauteur moy. bloc : {x_moy:.1f} m",
        color="#00e676", fontsize=11, fontweight="bold"
    )

    ax.set_title(
        f"Pressing & Récupérations — {nom_equipe}\n"
        f"J{infos['journee']} : {infos['domicile']} vs {infos['exterieur']} ({infos['date_match']})",
        color="white", fontsize=13, fontweight="bold", pad=15
    )
    ax.legend(loc="lower center", ncol=2, facecolor="#1e1e1e", edgecolor="none", labelcolor="white")
    plt.tight_layout()
    plt.show()

def afficher_passes_progressives(
    df_events_match: pd.DataFrame,
    equipe: str = "Bayer Leverkusen",
    joueur: str = None,
):
    """
    Affiche les passes progressives et les entrées dans la surface adverse
    pour une équipe (ou un joueur spécifique) sur un match.
    """
    infos = df_events_match.iloc[0]
    df_filtre = df_events_match[
        df_events_match["equipe"].str.contains(equipe, case=False, na=False)
    ].copy()

    if joueur:
        df_filtre = df_filtre[
            df_filtre["joueur"].str.contains(joueur, case=False, na=False)
        ]

    if df_filtre.empty:
        print(f"Aucune donnée trouvée pour '{equipe}' ({joueur}).")
        return

    cible_titre = df_filtre["joueur"].iloc[0] if joueur else df_filtre["equipe"].iloc[0]

    # 1. Filtrer les passes réussies
    passes = df_filtre[
        (df_filtre["action"] == "Pass")
        & (df_filtre["resultat_passe"].isna() | (df_filtre["resultat_passe"] == "Complete"))
    ].copy()

    # 2. Calcul géométrique de la progression vers le but (120, 40)
    dist_debut = np.sqrt((120.0 - passes["x"]) ** 2 + (40.0 - passes["y"]) ** 2)
    dist_fin = np.sqrt((120.0 - passes["end_x"]) ** 2 + (40.0 - passes["end_y"]) ** 2)
    gain = dist_debut - dist_fin

    rapprochement_25 = gain >= (0.25 * dist_debut)
    seuil_zone = (
        ((passes["x"] < 60) & (passes["end_x"] < 60) & (gain >= 30))
        | ((passes["x"] < 60) & (passes["end_x"] >= 60) & (gain >= 15))
        | ((passes["x"] >= 60) & (passes["end_x"] >= 60) & (gain >= 10))
    )
    passes["est_progressive"] = rapprochement_25 & seuil_zone

    # 3. Entrées dans la surface adverse (hors surface -> dans la surface)
    hors_surface = ~((passes["x"] >= 102) & (passes["y"] >= 18) & (passes["y"] <= 62))
    dans_surface = (passes["end_x"] >= 102) & (passes["end_y"] >= 18) & (passes["end_y"] <= 62)
    passes["est_entree_surface"] = hors_surface & dans_surface

    # Séparation pour le tracé (les entrées surface en doré ressortent par-dessus)
    entrees_surf = passes[passes["est_entree_surface"]]
    prog_uniquement = passes[passes["est_progressive"] & ~passes["est_entree_surface"]]

    # 4. Dessin sur le terrain mplsoccer
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#121212", line_color="#555555")
    fig, ax = pitch.draw(figsize=(13, 8))
    fig.set_facecolor("#121212")

    pitch.arrows(
        prog_uniquement["x"], prog_uniquement["y"],
        prog_uniquement["end_x"], prog_uniquement["end_y"],
        width=2, headwidth=5, color="#00e5ff", alpha=0.75, ax=ax, zorder=2,
        label=f"Passes progressives ({len(prog_uniquement)})"
    )
    pitch.arrows(
        entrees_surf["x"], entrees_surf["y"],
        entrees_surf["end_x"], entrees_surf["end_y"],
        width=2.5, headwidth=6, color="#ffd740", alpha=0.95, ax=ax, zorder=3,
        label=f"Entrées surface ({len(entrees_surf)})"
    )

    ax.set_title(
        f"Progression & Entrées Surface — {cible_titre}\n"
        f"J{infos['journee']} : {infos['domicile']} vs {infos['exterieur']} ({infos['date_match']})",
        color="white", fontsize=13, fontweight="bold", pad=15
    )
    ax.legend(loc="lower center", ncol=2, facecolor="#1e1e1e", edgecolor="none", labelcolor="white")
    plt.tight_layout()
    plt.show()