import numpy as np
import pandas as pd


def _calculer_flags_actions(df_events: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des colonnes booléennes simples sur chaque événement pour faciliter l'agrégation."""
    df = df_events.copy()

    # 1. Passes réussies vs tentées
    df["est_passe"] = df["action"] == "Pass"
    df["est_passe_reussie"] = df["est_passe"] & (
        df["resultat_passe"].isna() | (df["resultat_passe"] == "Complete")
    )

    # 2. Progression (vers le but adverse 120, 40)
    dist_debut = np.sqrt((120.0 - df["x"]) ** 2 + (40.0 - df["y"]) ** 2)
    dist_fin = np.sqrt((120.0 - df["end_x"]) ** 2 + (40.0 - df["end_y"]) ** 2)
    gain = dist_debut - dist_fin

    critere_prog = (gain >= 0.25 * dist_debut) & (
        ((df["x"] < 60) & (df["end_x"] < 60) & (gain >= 30))
        | ((df["x"] < 60) & (df["end_x"] >= 60) & (gain >= 15))
        | ((df["x"] >= 60) & (df["end_x"] >= 60) & (gain >= 10))
    )

    df["passe_prog"] = df["est_passe_reussie"] & critere_prog
    df["conduite_prog"] = (df["action"] == "Carry") & critere_prog

    # 3. Entrées dans la surface adverse
    hors_surf = ~((df["x"] >= 102) & (df["y"] >= 18) & (df["y"] <= 62))
    dans_surf = (df["end_x"] >= 102) & (df["end_y"] >= 18) & (df["end_y"] <= 62)
    df["entree_surface"] = (df["est_passe_reussie"] | (df["action"] == "Carry")) & hors_surf & dans_surf

    # 4. Tirs & Buts
    df["est_tir"] = df["action"] == "Shot"
    df["est_but"] = df["est_tir"] & (df["resultat_tir"] == "Goal")
    df["xg_clean"] = df["xg"].fillna(0.0)

    # 5. Défense & Pressing
    actions_def = ["Ball Recovery", "Interception", "Duel", "Block"]
    df["action_defensive"] = df["action"].isin(actions_def)
    df["est_contre_pressing"] = df["contre_pressing"] == True
    df["est_sous_pression"] = df["sous_pression"] == True

    return df


def generer_table_joueurs_saison(
    df_events: pd.DataFrame,
    df_minutes: pd.DataFrame,
    min_minutes_leverkusen: int = 600,
    min_minutes_adversaires: int = 90,
) -> pd.DataFrame:
    """
    Agrège toutes les métriques par (equipe, joueur) et normalise par 90 minutes.
    Applique un double seuil pour conserver les titulaires de Leverkusen et les adversaires de Bundesliga.
    """
    df = _calculer_flags_actions(df_events)

    # Calcul des xA et passes clés en reliant l'id d'une passe au key_pass_id d'un tir
    tirs_cles = df.dropna(subset=["key_pass_id"])[["key_pass_id", "xg_clean"]].rename(
        columns={"key_pass_id": "id", "xg_clean": "xa"}
    )
    df = df.merge(tirs_cles, on="id", how="left")
    df["xa"] = df["xa"].fillna(0.0)
    df["passe_cle"] = df["xa"] > 0

    # Agrégation des totaux bruts par joueur
    stats_brutes = (
        df.dropna(subset=["equipe", "joueur"])
        .groupby(["equipe", "joueur"], as_index=False)
        .agg(
            passes_tentees=("est_passe", "sum"),
            passes_reussies=("est_passe_reussie", "sum"),
            passes_prog=("passe_prog", "sum"),
            conduites_prog=("conduite_prog", "sum"),
            entrees_surface=("entree_surface", "sum"),
            tirs=("est_tir", "sum"),
            buts=("est_but", "sum"),
            xg=("xg_clean", "sum"),
            passes_cles=("passe_cle", "sum"),
            xa=("xa", "sum"),
            actions_def=("action_defensive", "sum"),
            contre_pressings=("est_contre_pressing", "sum"),
            actions_sous_pression=("est_sous_pression", "sum"),
        )
    )

    # Fusion avec les minutes jouées et le poste principal
    df_joueurs = df_minutes.merge(stats_brutes, on=["equipe", "joueur"], how="inner")

    # Double seuil : 600 min pour Leverkusen, 90 min pour les 17 autres équipes
    est_leverkusen = df_joueurs["equipe"] == "Bayer Leverkusen"
    df_joueurs = df_joueurs[
        (est_leverkusen & (df_joueurs["minutes_jouees"] >= min_minutes_leverkusen))
        | (~est_leverkusen & (df_joueurs["minutes_jouees"] >= min_minutes_adversaires))
    ].copy()

    # % de passes réussies
    df_joueurs["pct_passes"] = np.where(
        df_joueurs["passes_tentees"] > 0,
        (df_joueurs["passes_reussies"] / df_joueurs["passes_tentees"]) * 100,
        0.0,
    ).round(1)

    # Normalisation par 90 minutes
    facteur_90 = df_joueurs["minutes_jouees"] / 90.0
    cols_a_normaliser = [
        "passes_tentees",
        "passes_prog",
        "conduites_prog",
        "entrees_surface",
        "tirs",
        "buts",
        "xg",
        "passes_cles",
        "xa",
        "actions_def",
        "contre_pressings",
        "actions_sous_pression",
    ]

    for col in cols_a_normaliser:
        df_joueurs[f"{col}_90"] = (df_joueurs[col] / facteur_90).round(2)

    return df_joueurs.sort_values("minutes_jouees", ascending=False).reset_index(drop=True)