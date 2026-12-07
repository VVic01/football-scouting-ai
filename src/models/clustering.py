import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FEATURES_CLUSTERING = [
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


def _nommer_clusters_automatiquement(df_centroïdes: pd.DataFrame) -> dict:
    """
    Attribue un label tactique métier à chaque cluster en fonction
    de sa statistique dominante dans l'espace standardisé (Z-score).
    """
    labels_disponibles = {
        "Finisseur / Menace Surface": ["xg_90", "tirs_90", "entrees_surface_90"],
        "Créateur / Meneur Avancé": ["xa_90", "passes_cles_90", "conduites_prog_90"],
        "Régulateur / Relanceur": ["passes_tentees_90", "pct_passes", "passes_prog_90"],
        "Récupérateur / Pressing Haut": ["actions_def_90", "contre_pressings_90", "actions_sous_pression_90"],
        "Joueur Polyvalent / Transition": ["conduites_prog_90", "passes_prog_90", "contre_pressings_90"],
    }

    mapping = {}
    labels_pris = set()

    for cluster_id, row in df_centroïdes.iterrows():
        meilleur_label = None
        meilleur_score = -np.inf

        for label, cols in labels_disponibles.items():
            if label in labels_pris:
                continue
            score = row[cols].mean()
            if score > meilleur_score:
                meilleur_score = score
                meilleur_label = label

        labels_pris.add(meilleur_label)
        mapping[cluster_id] = meilleur_label

    return mapping


def classifier_profils_joueurs(
    df_joueurs: pd.DataFrame,
    n_clusters: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, PCA]:
    """
    Applique StandardScaler + K-Means + PCA (2D) sur les joueurs de champ
    pour identifier les grands archétypes tactiques de Bundesliga.
    """
    df = df_joueurs[df_joueurs["poste_principal"] != "Goalkeeper"].copy().reset_index(drop=True)

    # 1. Standardisation des 12 métriques /90 min
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES_CLUSTERING].fillna(0))

    # 2. Clustering K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    df["cluster_id"] = kmeans.fit_predict(X_scaled)

    # Attribution des noms tactiques via les centroïdes
    df_centroides = pd.DataFrame(kmeans.cluster_centers_, columns=FEATURES_CLUSTERING)
    noms_clusters = _nommer_clusters_automatiquement(df_centroides)
    df["profil_tactique"] = df["cluster_id"].map(noms_clusters)

    # 3. Réduction de dimension PCA en 2 axes pour visualisation
    pca = PCA(n_components=2, random_state=random_state)
    coords_pca = pca.fit_transform(X_scaled)
    df["pca_1"] = coords_pca[:, 0]
    df["pca_2"] = coords_pca[:, 1]

    var_expliquee = pca.explained_variance_ratio_ * 100
    print(f"Variance expliquée par la PCA : PC1 = {var_expliquee[0]:.1f}%, PC2 = {var_expliquee[1]:.1f}% (Total : {var_expliquee.sum():.1f}%)")

    return df, pca


def afficher_carte_clusters_pca(
    df_clusters: pd.DataFrame,
    equipe_focus: str = "Bayer Leverkusen",
):
    """
    Affiche la projection 2D (PCA) des profils tactiques de Bundesliga,
    en mettant en avant les joueurs de l'équipe ciblée.
    """
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.set_facecolor("#0f1117")
    ax.set_facecolor("#161b22")

    palette = ["#00e676", "#29b6f6", "#ffd740", "#ff5252", "#ab47bc", "#ff9100"]
    profils = sorted(df_clusters["profil_tactique"].unique())

    for i, profil in enumerate(profils):
        sous_df = df_clusters[df_clusters["profil_tactique"] == profil]
        couleur = palette[i % len(palette)]

        # Joueurs des autres clubs en arrière-plan
        autres = sous_df[sous_df["equipe"] != equipe_focus]
        ax.scatter(
            autres["pca_1"],
            autres["pca_2"],
            c=couleur,
            alpha=0.35,
            s=55,
            edgecolors="none",
        )

        # Joueurs de Leverkusen mis en valeur (bordure blanche + taille plus grande)
        focus = sous_df[sous_df["equipe"] == equipe_focus]
        ax.scatter(
            focus["pca_1"],
            focus["pca_2"],
            c=couleur,
            alpha=0.95,
            s=140,
            edgecolors="white",
            linewidth=1.5,
            label=profil,
        )

        # Annoter les joueurs de Leverkusen sur le graphique
        for _, row in focus.iterrows():
            nom_court = row["joueur"].split()[-1]
            ax.annotate(
                nom_court,
                (row["pca_1"], row["pca_2"]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
                color="white",
            )

    ax.axhline(0, color="#30363d", linestyle="--", linewidth=1)
    ax.axvline(0, color="#30363d", linestyle="--", linewidth=1)
    ax.set_title(
        f"Cartographie des Profils Tactiques — Bundesliga 2023-2024 (Focus : {equipe_focus})",
        fontsize=14,
        fontweight="bold",
        color="white",
        pad=15,
    )
    ax.set_xlabel("Axe 1 (Volume / Construction vs Finition / Surface)", fontsize=11, color="#9ca3af")
    ax.set_ylabel("Axe 2 (Intensité Défensive / Pressing vs Création Pure)", fontsize=11, color="#9ca3af")
    ax.tick_params(colors="#9ca3af")

    leg = ax.legend(
        title="Archétypes IA (K-Means)",
        facecolor="#0d1117",
        edgecolor="#30363d",
        labelcolor="white",
        fontsize=9.5,
        loc="best",
    )
    leg.get_title().set_color("#9ca3af")

    plt.tight_layout()
    plt.show()