import os
import re
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.agent.scout_agent import ScoutAgent
from src.models.clustering import afficher_carte_clusters_pca
from src.models.similarity import trouver_joueurs_similaires
from src.viz.player_card import afficher_fiche_scouting, comparer_joueurs_pizza

st.set_page_config(
    page_title="Bayer Leverkusen 23/24 — AI Scouting Platform",
    page_icon="⚽",
    layout="wide",
)

DATA_PATH = Path("data/processed/joueurs_clusters.csv")
CHARTS_DIR = Path("temp_charts")
CHARTS_DIR.mkdir(exist_ok=True)


@st.cache_data
def charger_donnees() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def initialiser_agent() -> ScoutAgent:
    return ScoutAgent(data_path=DATA_PATH, charts_dir=CHARTS_DIR)


def capturer_figure(fonction_viz, *args, **kwargs):
    """Exécute une fonction matplotlib (qu'elle retourne fig ou utilise plt.gca()) et récupère la figure."""
    plt.close("all")
    res = fonction_viz(*args, **kwargs)
    if isinstance(res, plt.Figure):
        return res
    if isinstance(res, tuple) and len(res) > 0 and isinstance(res[0], plt.Figure):
        return res[0]
    return plt.gcf()


df_joueurs = charger_donnees()
df_champ = df_joueurs[df_joueurs["poste_principal"] != "Goalkeeper"].copy()

st.title("⚽ Bundesliga 2023-2024 — Plateforme de Scouting IA")
st.caption("Analyse avancée StatsBomb, Clustering Tactique & Agent Scout propulsé par Gemini")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Explorateur & Clusters PCA",
        "🪪 Fiche Scouting & Similaires",
        "🍕 Comparateur Pizza Chart",
        "🤖 Agent Scout IA",
    ]
)

# ==============================================================================
# ONGLET 1 : EXPLORATEUR & CLUSTERS PCA
# ==============================================================================
with tab1:
    col_filtres, col_pca = st.columns([1, 1.3])

    with col_filtres:
        st.subheader("Filtres de recherche")
        equipes = ["Toutes"] + sorted(df_champ["equipe"].dropna().unique().tolist())
        equipe_sel = st.selectbox("Équipe", equipes, index=0)

        postes = ["Tous"] + sorted(df_champ["poste_principal"].dropna().unique().tolist())
        poste_sel = st.selectbox("Poste principal", postes, index=0)

        profils = ["Tous"] + sorted(df_champ["profil_tactique"].dropna().unique().tolist())
        profil_sel = st.selectbox("Profil tactique (Cluster)", profils, index=0)

        min_min = st.slider(
            "Minutes jouées minimum",
            min_value=0,
            max_value=int(df_champ["minutes_jouees"].max()),
            value=450,
            step=90,
        )

        df_filtre = df_champ[df_champ["minutes_jouees"] >= min_min].copy()
        if equipe_sel != "Toutes":
            df_filtre = df_filtre[df_filtre["equipe"] == equipe_sel]
        if poste_sel != "Tous":
            df_filtre = df_filtre[df_filtre["poste_principal"] == poste_sel]
        if profil_sel != "Tous":
            df_filtre = df_filtre[df_filtre["profil_tactique"] == profil_sel]

        st.metric("Joueurs correspondants", len(df_filtre))

    with col_pca:
        st.subheader("Carte des Profils Tactiques (PCA)")
        equipe_focus = equipe_sel if equipe_sel != "Toutes" else "Bayer Leverkusen"
        fig_pca = capturer_figure(afficher_carte_clusters_pca, df_champ, equipe_focus=equipe_focus)
        st.pyplot(fig_pca, use_container_width=True)

    st.subheader("Base de données des joueurs filtrés")
    cols_affichage = [
        "joueur",
        "equipe",
        "poste_principal",
        "profil_tactique",
        "minutes_jouees",
        "buts_90",
        "xg_90",
        "xa_90",
        "passes_cles_90",
        "passes_prog_90",
        "conduites_prog_90",
        "actions_def_90",
    ]
    cols_dispo = [c for c in cols_affichage if c in df_filtre.columns]
    st.dataframe(
        df_filtre[cols_dispo].sort_values("minutes_jouees", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

# ==============================================================================
# ONGLET 2 : FICHE SCOUTING INDIVIDUELLE & REMPLAÇANTS
# ==============================================================================
with tab2:
    joueurs_liste = sorted(df_champ["joueur"].unique().tolist())
    default_idx = joueurs_liste.index("Florian Wirtz") if "Florian Wirtz" in joueurs_liste else 0

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        joueur_sel = st.selectbox("Sélectionner un joueur", joueurs_liste, index=default_idx)
    with c2:
        exclure_equipe = st.checkbox("Exclure même équipe", value=True)
    with c3:
        meme_profil = st.checkbox("Même profil tactique", value=True)

    col_fiche, col_sim = st.columns([1.2, 1])

    with col_fiche:
        st.subheader(f"Fiche Scouting : {joueur_sel}")
        fig_fiche = capturer_figure(afficher_fiche_scouting, df_champ, joueur_sel)
        st.pyplot(fig_fiche, use_container_width=True)

    with col_sim:
        st.subheader("Profils similaires (Cosine Similarity)")
        df_sim = trouver_joueurs_similaires(
            df_champ,
            nom_joueur=joueur_sel,
            top_n=8,
            exclure_gardiens=True,
            exclure_meme_equipe=exclure_equipe,
            meme_profil_tactique=meme_profil,
        )
        st.dataframe(df_sim, use_container_width=True, hide_index=True)

# ==============================================================================
# ONGLET 3 : COMPARATEUR PIZZA CHART
# ==============================================================================
with tab3:
    st.subheader("Comparaison face-à-face (Percentiles Bundesliga)")
    col_j1, col_j2 = st.columns(2)

    idx_j1 = joueurs_liste.index("Florian Wirtz") if "Florian Wirtz" in joueurs_liste else 0
    idx_j2 = joueurs_liste.index("Leroy Sané") if "Leroy Sané" in joueurs_liste else 1

    with col_j1:
        joueur_1 = st.selectbox("Joueur 1 (Rouge)", joueurs_liste, index=idx_j1)
    with col_j2:
        joueur_2 = st.selectbox("Joueur 2 (Bleu)", joueurs_liste, index=idx_j2)

    if joueur_1 == joueur_2:
        st.warning("Sélectionne deux joueurs différents pour afficher le comparatif.")
    else:
        _, col_center, _ = st.columns([0.5, 2, 0.5])
        with col_center:
            fig_comp = capturer_figure(comparer_joueurs_pizza, df_champ, joueur_1, joueur_2)
            st.pyplot(fig_comp, use_container_width=True)

# ==============================================================================
# ONGLET 4 : AGENT SCOUT IA (GEMINI TOOL CALLING)
# ==============================================================================
with tab4:
    col_head, col_reset = st.columns([4, 1])
    with col_head:
        st.subheader("Assistant Directeur Sportif — Agent Gemini")
        st.caption(
            "Exemples : « Trouve un remplaçant à Granit Xhaka », "
            "« Compare Alejandro Grimaldo et Alphonso Davies », "
            "« Génère la fiche de Victor Boniface »"
        )
    with col_reset:
        if st.button("🗑️ Nouvelle discussion", use_container_width=True):
            st.session_state.messages = []
            initialiser_agent().reinitialiser_conversation()
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for img_path in msg.get("images", []):
                if os.path.exists(img_path):
                    st.image(img_path, use_container_width=True)

    if prompt := st.chat_input("Pose ta question de scouting à l'Agent IA..."):
        st.session_state.messages.append({"role": "user", "content": prompt, "images": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyse des données StatsBomb et exécution des outils..."):
                agent = initialiser_agent()
                fichiers_avant = set(CHARTS_DIR.glob("*.png"))
                mtimes_avant = {f: f.stat().st_mtime for f in fichiers_avant}

                reponse = agent.poser_question(prompt)

                # Détecte les graphiques créés ou mis à jour pendant la réponse
                fichiers_apres = set(CHARTS_DIR.glob("*.png"))
                nouvelles_images = [
                    str(f)
                    for f in sorted(fichiers_apres)
                    if f not in mtimes_avant or f.stat().st_mtime > mtimes_avant[f]
                ]
                # Vérifie aussi si un chemin PNG est mentionné dans la réponse texte
                for match in re.findall(r"temp_charts[/\\][^\s\)\]\*\"']+\.png", reponse):
                    p = str(Path(match))
                    if os.path.exists(p) and p not in nouvelles_images:
                        nouvelles_images.append(p)

                st.markdown(reponse)
                for img_path in nouvelles_images:
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)

                st.session_state.messages.append(
                    {"role": "assistant", "content": reponse, "images": nouvelles_images}
                )