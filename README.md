# ⚽ Football Scouting AI — Bundesliga 2023-2024 (Focus Bayer Leverkusen)

<img width="1775" height="677" alt="Capture d'écran 2026-12-07 133650" src="https://github.com/user-attachments/assets/f2b0690f-0d28-4038-9d33-210e7754d209" />

Plateforme complète d'analyse tactique, de recrutement et d'aide à la décision sportive construite sur les données événementielles **StatsBomb Open Data** de la saison 2023-2024 de Bundesliga. Le projet combine **Machine Learning non supervisé**, **visualisation sportive avancée (`mplsoccer`)**, **Agent IA autonome (Gemini Tool Calling)** et une **application web interactive Streamlit**.

---

## 🎯 Fonctionnalités principales

1. **Explorateur & Clustering Tactique (K-Means + PCA)**
   * Normalisation des statistiques par 90 minutes (`passes_prog_90`, `conduites_prog_90`, `xg_90`, `xa_90`, `passes_cles_90`, `actions_def_90`, etc.).
   * Identification automatique des archétypes de joueurs via clustering et projection interactive en 2D (PCA).
   * Filtrage dynamique par équipe, poste, profil tactique et temps de jeu.

2. **Moteur de Similarité & Remplacement de Joueurs (Cosine Similarity)**
   * Recherche de profils similaires sur des métriques normalisées pour identifier des cibles de recrutement ou des doublures tactiques (ex. : trouver un remplaçant à Granit Xhaka ou Florian Wirtz).

3. **Fiches Scouting & Comparateurs Pizza Charts (`mplsoccer`)**
   * Génération automatique de radars de percentiles Bundesliga par poste.
   * Comparaison face-à-face entre deux joueurs avec mise en évidence des écarts statistiques clés.

4. **Agent Scout IA (Google Gemini SDK + Tool Calling)**
   * Assistant conversationnel capable d'interroger la base de données, de calculer des similarités et de générer des graphiques à la volée en appelant ses propres outils Python (`rechercher_joueurs`, `trouver_remplacants`, `generer_fiche_joueur`, `comparer_joueurs`).

---

## 🏗️ Architecture du projet

```text
football-scouting-ai/
├── app.py                      # Application web Streamlit (4 onglets)
├── requirements.txt            # Dépendances Python
├── .env.example                # Modèle de configuration des variables d'environnement
├── data/
│   ├── raw/                    # Données brutes StatsBomb (ignorées par Git)
│   └── processed/              # Datasets nettoyés et clusters (joueurs_clusters.csv)
├── notebooks/
│   └── 01_data_exploration.ipynb
└── src/
    ├── agent/
    │   └── scout_agent.py      # Agent IA Gemini avec Tool Calling & fallback de modèles
    ├── data/
    │   ├── download.py         # Téléchargement automatisé des matchs et lineups
    │   ├── loader.py           # Chargement et requêtage des matchs
    │   └── cleaner.py          # Nettoyage des événements StatsBomb
    ├── features/
    │   ├── minutes.py          # Calcul exact du temps de jeu et des postes principaux
    │   └── player_stats.py     # Agrégation des métriques avancées par 90 minutes
    ├── models/
    │   ├── clustering.py       # K-Means, nommage automatique des profils & PCA
    │   └── similarity.py       # Calcul de similarité cosinus entre joueurs
    └── viz/
        ├── match_viz.py        # Pass networks, shot maps, pressing maps
        └── player_card.py      # Fiches individuelles et pizza charts comparatifs
```

<img width="1812" height="760" alt="image" src="https://github.com/user-attachments/assets/483d3a10-1a29-454e-92d6-e12f58ee5ae7" />

---

## 🛠️ Stack Technique

* **Data & Machine Learning :** `Python 3.11+`, `pandas`, `numpy`, `scikit-learn` (StandardScaler, KMeans, PCA, Cosine Similarity)
* **Visualisation Sportive :** `matplotlib`, `mplsoccer`
* **IA Générative & Agents :** `google-genai` (Gemini Tool Calling / Function Calling), `python-dotenv`
* **Application Web :** `streamlit`

---

## 🚀 Installation & Lancement en local

1. **Cloner le dépôt**
   ```bash
   git clone [https://github.com/VVic01/football-scouting-ai.git](https://github.com/VVic01/football-scouting-ai.git)
   cd football-scouting-ai
   ```

2. **Créer et activer un environnement virtuel**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Installer les dépendances**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurer la clé API Gemini**
   ```bash
   cp .env.example .env
   ```
   Ouvrir `.env` et renseigner votre clé Google AI Studio :
   ```env
   GEMINI_API_KEY=votre_cle_api_ici
   ```

5. **Lancer l'application Streamlit**
   ```bash
   streamlit run app.py
   ```

---

## 💬 Exemples de requêtes pour l'Agent Scout IA

* *"Trouve-moi les 5 joueurs les plus similaires à Granit Xhaka en dehors du Bayer Leverkusen."*
* *"Compare Florian Wirtz et Leroy Sané et génère leur pizza chart."*
* *"Quels sont les milieux de terrain avec le plus de passes progressives par 90 minutes ?"*
* *"Génère la fiche scouting complète de Alejandro Grimaldo."*

---

## 📊 Source des données

Données événementielles fournies par **StatsBomb Open Data** (Saison 2023-2024 de Bundesliga — parcours invaincu du Bayer Leverkusen).
