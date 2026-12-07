import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

FEATURES_SCOUTING = [
    "passes_tentees_90",
    "pct_passes",
    "passes_prog_90",
    "conduites_prog_90",
    "entrees_surface_90",
    "tirs_90",
    "xg_90",
    "passes_cles_90",
    "xa_90",
    "actions_def_90",
    "contre_pressings_90",
    "actions_sous_pression_90",
]


def trouver_joueurs_similaires(
    df_joueurs: pd.DataFrame,
    nom_joueur: str,
    top_n: int = 5,
    exclure_gardiens: bool = True,
    exclure_meme_equipe: bool = True,
    meme_profil_tactique: bool = True,
) -> pd.DataFrame:
    """
    Trouve les top_n joueurs de Bundesliga ayant le profil statistique
    le plus proche du joueur ciblé (Similarité Cosinus), avec filtrage
    optionnel sur le même cluster tactique (K-Means).
    """
    df = df_joueurs.copy()

    if exclure_gardiens:
        df = df[df["poste_principal"] != "Goalkeeper"].reset_index(drop=True)

    matchs_joueur = df[df["joueur"].str.contains(nom_joueur, case=False, na=False)]
    if matchs_joueur.empty:
        print(f"Joueur '{nom_joueur}' introuvable.")
        return pd.DataFrame()

    idx_cible = matchs_joueur.index[0]
    nom_complet = df.loc[idx_cible, "joueur"]
    equipe_cible = df.loc[idx_cible, "equipe"]
    poste_cible = df.loc[idx_cible, "poste_principal"]
    profil_cible = df.loc[idx_cible, "profil_tactique"] if "profil_tactique" in df.columns else None

    # 1. Standardisation sur tout le championnat (référentiel global)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES_SCOUTING].fillna(0))

    # 2. Similarité Cosinus
    scores_sim = cosine_similarity(X_scaled[idx_cible].reshape(1, -1), X_scaled).flatten()
    df["similarite_pct"] = ((scores_sim + 1) / 2 * 100).round(1)

    # 3. Construction du masque de recrutement
    masque = df.index != idx_cible

    if exclure_meme_equipe:
        masque = masque & (df["equipe"] != equipe_cible)

    if meme_profil_tactique and profil_cible is not None:
        masque_cluster = masque & (df["profil_tactique"] == profil_cible)
        # Sécurité : appliquer le filtre cluster s'il reste au moins 1 candidat
        if masque_cluster.sum() > 0:
            masque = masque_cluster
        else:
            print(f"[Info] Aucun autre club dans le cluster '{profil_cible}', recherche élargie.")

    resultats = (
        df[masque]
        .sort_values("similarite_pct", ascending=False)
        .head(top_n)
    )

    cols_affichage = ["joueur", "equipe", "poste_principal", "minutes_jouees", "similarite_pct"]
    if "profil_tactique" in df.columns:
        cols_affichage.insert(3, "profil_tactique")

    tag_profil = f" | Cluster : {profil_cible}" if profil_cible else ""
    print(f"\n=== RECRUTEMENT : {nom_complet} ({equipe_cible} | {poste_cible}{tag_profil}) ===")

    return resultats[cols_affichage]