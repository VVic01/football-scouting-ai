import difflib
import os
import re
import sys
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.similarity import trouver_joueurs_similaires
from src.viz.player_card import afficher_fiche_scouting, comparer_joueurs_pizza

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "joueurs_clusters.csv"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "temp_charts"

METRIQUES_90 = [
    "passes_tentees_90",
    "passes_prog_90",
    "conduites_prog_90",
    "entrees_surface_90",
    "tirs_90",
    "buts_90",
    "xg_90",
    "passes_cles_90",
    "xa_90",
    "actions_def_90",
    "contre_pressings_90",
    "actions_sous_pression_90",
]

COLONNES_TRI_VALIDES = METRIQUES_90 + [
    "pct_passes",
    "minutes_jouees",
    "matchs_joues",
    "titularisations",
    "buts",
    "xg",
    "xa",
    "passes_cles",
    "passes_tentees",
    "passes_reussies",
    "passes_prog",
    "conduites_prog",
    "entrees_surface",
    "tirs",
    "actions_def",
    "contre_pressings",
    "actions_sous_pression",
]

METRIQUES_PIZZA = [
    ("Passes tentées /90", "passes_tentees_90"),
    ("% Passes réussies", "pct_passes"),
    ("Passes progressives /90", "passes_prog_90"),
    ("Conduites progressives /90", "conduites_prog_90"),
    ("Entrées surface /90", "entrees_surface_90"),
    ("Tirs /90", "tirs_90"),
    ("xG /90", "xg_90"),
    ("Passes clés /90", "passes_cles_90"),
    ("xA /90", "xa_90"),
    ("Contre-pressings /90", "contre_pressings_90"),
    ("Actions défensives /90", "actions_def_90"),
]

ALIAS_POSTES_FR = {
    "attaquant": ["Forward", "Wing"],
    "buteur": ["Forward"],
    "avant-centre": ["Center Forward"],
    "avant centre": ["Center Forward"],
    "ailier": ["Wing"],
    "milieu": ["Midfield"],
    "milieu offensif": ["Attacking Midfield"],
    "meneur": ["Attacking Midfield"],
    "milieu defensif": ["Defensive Midfield"],
    "sentinelle": ["Defensive Midfield"],
    "milieu central": ["Center Midfield", "Defensive Midfield", "Attacking Midfield"],
    "defenseur": ["Back"],
    "defenseur central": ["Center Back"],
    "lateral": ["Left Back", "Right Back", "Wing Back"],
    "arriere lateral": ["Left Back", "Right Back", "Wing Back"],
    "piston": ["Wing Back"],
}


def _normaliser_texte(texte: str) -> str:
    """Supprime les accents et passe en minuscules pour une recherche tolérante."""
    decomposed = unicodedata.normalize("NFKD", str(texte))
    sans_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return sans_accents.lower().strip()


def _slugifier(texte: str) -> str:
    """Transforme un nom de joueur en identifiant sûr pour un nom de fichier PNG."""
    norm = _normaliser_texte(texte)
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    return slug or "graphique"


@contextmanager
def _capture_matplotlib_no_show():
    """Intercepte plt.show() pour éviter l'ouverture de fenêtre GUI et capturer la figure."""
    plt.close("all")
    original_show = plt.show
    plt.show = lambda *_, **__: None
    try:
        yield
    finally:
        plt.show = original_show


class ScoutAgent:
    """
    Agent conversationnel de scouting Bundesliga (2023-2024) basé sur Gemini 2.5 Flash
    et le Tool Calling branché sur les modules d'analyse et de visualisation du projet.
    """

    def __init__(
        self,
        data_path: str | Path = DEFAULT_DATA_PATH,
        charts_dir: str | Path = DEFAULT_CHARTS_DIR,
        model_name: str = "gemini-2.5-flash",
        fallback_models: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-3.5-flash"),
        api_key: Optional[str] = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        load_dotenv()

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY introuvable. Vérifiez votre fichier .env à la racine du projet."
            )

        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Fichier de données introuvable : {self.data_path}")

        self.charts_dir = Path(charts_dir)
        self.charts_dir.mkdir(parents=True, exist_ok=True)

        self.df_joueurs = pd.read_csv(self.data_path, encoding="utf-8")
        self.model_name = model_name
        self.fallback_models = fallback_models
        self.client = genai.Client(api_key=resolved_key)
        self.last_generated_charts: list[str] = []

        system_instruction = self._construire_prompt_systeme()
        self.config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[
                self.rechercher_joueurs,
                self.trouver_remplacants,
                self.generer_fiche_joueur,
                self.comparer_joueurs,
            ],
            temperature=0.2,
        )
        self.chat = self.client.chats.create(model=self.model_name, config=self.config)

    def _construire_prompt_systeme(self) -> str:
        profils = sorted(self.df_joueurs["profil_tactique"].dropna().unique().tolist())
        return (
            "Tu es un expert en recrutement et scouting football (Bundesliga 2023-2024, "
            "données événementielles StatsBomb, focus Bayer Leverkusen).\n"
            "Tu dois IMPÉRATIVEMENT utiliser les outils mis à disposition pour répondre aux demandes "
            "statistiques, recherches de joueurs, identifications de remplaçants, fiches joueurs "
            "ou comparaisons visuelles. N'invente jamais de statistiques ni de chemins de fichiers.\n\n"
            f"Profils tactiques (clusters K-Means) disponibles : {', '.join(profils)}.\n"
            f"Métriques normalisées /90 min disponibles pour le tri : {', '.join(METRIQUES_90)}, "
            "ainsi que pct_passes, minutes_jouees, buts, xg, xa.\n\n"
            "Règles de réponse :\n"
            "- Réponds en français clair, structuré et orienté analyse tactique.\n"
            "- Cite les chiffres précis retournés par les outils (/90 min, minutes jouées, club, profil).\n"
            "- Lorsqu'un graphique PNG est généré (fiche scouting ou pizza chart), mentionne "
            "explicitement le chemin du fichier retourné par l'outil."
        )

    def _resoudre_nom_joueur(self, nom_recherche: str) -> tuple[Optional[str], list[str]]:
        """
        Résout un nom de joueur de manière souple (insensible à la casse, aux accents
        et avec tolérance aux fautes de frappe via difflib).
        """
        if not nom_recherche or not nom_recherche.strip():
            return None, []

        df = self.df_joueurs[self.df_joueurs["poste_principal"] != "Goalkeeper"].copy()
        cible_norm = _normaliser_texte(nom_recherche)
        noms = df["joueur"].tolist()
        norms = [_normaliser_texte(n) for n in noms]

        # 1. Correspondance exacte normalisée
        for nom, norm in zip(noms, norms):
            if norm == cible_norm:
                return nom, []

        # 2. Sous-chaîne normalisée (priorité au joueur le plus utilisé en cas d'homonymes)
        candidats = [
            (nom, float(minutes))
            for nom, norm, minutes in zip(noms, norms, df["minutes_jouees"])
            if cible_norm in norm
        ]
        if candidats:
            candidats.sort(key=lambda x: x[1], reverse=True)
            return candidats[0][0], [c[0] for c in candidats[:5]]

        # 3. Correspondance approchée sur le nom complet ou sur chaque mot du nom
        close_full = difflib.get_close_matches(cible_norm, norms, n=3, cutoff=0.6)
        if close_full:
            idx = norms.index(close_full[0])
            suggestions = [noms[norms.index(m)] for m in close_full]
            return noms[idx], suggestions

        meilleur_nom = None
        meilleur_ratio = 0.0
        for nom, norm in zip(noms, norms):
            for token in norm.split():
                ratio = difflib.SequenceMatcher(None, cible_norm, token).ratio()
                if ratio > meilleur_ratio:
                    meilleur_ratio = ratio
                    meilleur_nom = nom

        if meilleur_nom and meilleur_ratio >= 0.72:
            return meilleur_nom, [meilleur_nom]

        suggestions_proches = [
            noms[norms.index(m)]
            for m in difflib.get_close_matches(cible_norm, norms, n=5, cutoff=0.45)
        ]
        return None, suggestions_proches

    def _formater_chemin_relatif(self, chemin: Path) -> str:
        """Retourne le chemin relatif au projet avec des slashs portables."""
        try:
            return chemin.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return chemin.as_posix()

    def rechercher_joueurs(
        self,
        equipe: Optional[str] = None,
        poste: Optional[str] = None,
        profil_tactique: Optional[str] = None,
        tri_par: Optional[str] = None,
        ordre_decroissant: bool = True,
        min_minutes: int = 0,
        top_n: int = 10,
    ) -> dict[str, Any]:
        """
        Filtre les joueurs de Bundesliga (joueurs_clusters.csv) par équipe, poste,
        profil tactique ou temps de jeu minimal, et trie éventuellement selon une métrique /90.

        Args:
            equipe: Nom ou partie du nom du club (ex: "Leverkusen", "Bayern", "Stuttgart").
            poste: Poste recherché en français ou anglais StatsBomb (ex: "attaquant",
                "milieu defensif", "Center Back", "Wing Back", "Attacking Midfield").
            profil_tactique: Nom ou mot-clé du cluster K-Means (ex: "Créateur",
                "Finisseur", "Régulateur", "Récupérateur", "Polyvalent").
            tri_par: Colonne numérique pour trier les résultats (ex: "xg_90", "xa_90",
                "passes_prog_90", "conduites_prog_90", "actions_def_90",
                "contre_pressings_90", "tirs_90", "buts_90", "passes_cles_90", "pct_passes").
            ordre_decroissant: True pour trier du plus grand au plus petit (défaut).
            min_minutes: Seuil minimum de minutes jouées sur la saison.
            top_n: Nombre maximum de joueurs à retourner (entre 1 et 25).
        """
        df = self.df_joueurs.copy()

        if min_minutes and min_minutes > 0:
            df = df[df["minutes_jouees"] >= int(min_minutes)]

        if equipe:
            eq_norm = _normaliser_texte(equipe)
            masque_eq = df["equipe"].apply(lambda v: eq_norm in _normaliser_texte(v))
            df = df[masque_eq]

        if poste:
            poste_norm = _normaliser_texte(poste)
            if poste_norm in ALIAS_POSTES_FR:
                mots_cles = [_normaliser_texte(m) for m in ALIAS_POSTES_FR[poste_norm]]
                masque_poste = df["poste_principal"].apply(
                    lambda v: any(mc in _normaliser_texte(v) for mc in mots_cles)
                )
            else:
                masque_poste = df["poste_principal"].apply(
                    lambda v: poste_norm in _normaliser_texte(v)
                )
            df = df[masque_poste]

        if profil_tactique:
            prof_norm = _normaliser_texte(profil_tactique)
            masque_prof = df["profil_tactique"].apply(
                lambda v: prof_norm in _normaliser_texte(v)
            )
            df = df[masque_prof]

        if tri_par:
            if tri_par not in COLONNES_TRI_VALIDES:
                return {
                    "erreur": f"Colonne de tri '{tri_par}' inconnue.",
                    "colonnes_valides": COLONNES_TRI_VALIDES,
                }
            df = df.sort_values(tri_par, ascending=not ordre_decroissant)
        else:
            df = df.sort_values("minutes_jouees", ascending=False)

        limite = max(1, min(int(top_n or 10), 25))
        total = int(len(df))

        colonnes_base = [
            "joueur",
            "equipe",
            "poste_principal",
            "profil_tactique",
            "minutes_jouees",
            "buts",
            "xg",
            "xa",
            "pct_passes",
            "passes_prog_90",
            "conduites_prog_90",
            "xg_90",
            "xa_90",
            "actions_def_90",
            "contre_pressings_90",
        ]
        if tri_par and tri_par not in colonnes_base:
            colonnes_base.append(tri_par)

        sous_df = df[colonnes_base].head(limite)
        joueurs = sous_df.round(2).to_dict(orient="records")

        return {
            "total_correspondances": total,
            "nombre_retournes": len(joueurs),
            "filtres": {
                "equipe": equipe,
                "poste": poste,
                "profil_tactique": profil_tactique,
                "tri_par": tri_par,
                "min_minutes": min_minutes,
            },
            "joueurs": joueurs,
        }

    def trouver_remplacants(
        self,
        nom_joueur: str,
        top_n: int = 5,
        exclure_meme_equipe: bool = True,
        meme_profil_tactique: bool = True,
    ) -> dict[str, Any]:
        """
        Trouve les meilleurs remplaçants ou profils similaires en Bundesliga pour un joueur donné
        via similarité cosinus sur les 12 métriques /90 min (fonction trouver_joueurs_similaires).

        Args:
            nom_joueur: Nom complet ou partiel du joueur ciblé (recherche souple).
            top_n: Nombre de remplaçants similaires à retourner (défaut 5).
            exclure_meme_equipe: Exclure les coéquipiers du même club (défaut True).
            meme_profil_tactique: Limiter la recherche au même cluster K-Means si possible (défaut True).
        """
        nom_resolu, suggestions = self._resoudre_nom_joueur(nom_joueur)
        if not nom_resolu:
            return {
                "erreur": f"Joueur '{nom_joueur}' introuvable dans le dataset.",
                "suggestions": suggestions,
            }

        limite = max(1, min(int(top_n or 5), 15))
        df_sim = trouver_joueurs_similaires(
            self.df_joueurs,
            nom_resolu,
            top_n=limite,
            exclure_gardiens=True,
            exclure_meme_equipe=exclure_meme_equipe,
            meme_profil_tactique=meme_profil_tactique,
        )

        if df_sim.empty:
            return {
                "erreur": f"Aucun remplaçant trouvé pour '{nom_resolu}' avec les filtres actuels.",
                "joueur_cible": nom_resolu,
            }

        ligne_cible = self.df_joueurs[self.df_joueurs["joueur"] == nom_resolu].iloc[0]

        # Enrichir les candidats retournés avec leurs métriques /90 clés
        df_enrichi = df_sim.merge(
            self.df_joueurs[
                [
                    "joueur",
                    "equipe",
                    "xg_90",
                    "xa_90",
                    "passes_prog_90",
                    "conduites_prog_90",
                    "actions_def_90",
                    "contre_pressings_90",
                    "pct_passes",
                ]
            ],
            on=["joueur", "equipe"],
            how="left",
        )

        return {
            "joueur_cible": {
                "joueur": ligne_cible["joueur"],
                "equipe": ligne_cible["equipe"],
                "poste_principal": ligne_cible["poste_principal"],
                "profil_tactique": ligne_cible["profil_tactique"],
                "minutes_jouees": int(ligne_cible["minutes_jouees"]),
            },
            "remplacants": df_enrichi.round(2).to_dict(orient="records"),
        }

    def generer_fiche_joueur(self, nom_joueur: str) -> dict[str, Any]:
        """
        Génère la fiche scouting complète (percentiles Bundesliga + bilan saison) d'un joueur
        via afficher_fiche_scouting(), la sauvegarde en PNG dans temp_charts/ et retourne son chemin.

        Args:
            nom_joueur: Nom complet ou partiel du joueur (recherche souple).
        """
        nom_resolu, suggestions = self._resoudre_nom_joueur(nom_joueur)
        if not nom_resolu:
            return {
                "erreur": f"Joueur '{nom_joueur}' introuvable dans le dataset.",
                "suggestions": suggestions,
            }

        self.charts_dir.mkdir(parents=True, exist_ok=True)
        fichier_png = self.charts_dir / f"fiche_{_slugifier(nom_resolu)}.png"

        with _capture_matplotlib_no_show():
            afficher_fiche_scouting(self.df_joueurs, nom_resolu)
            fig = plt.gcf()
            fig.savefig(
                fichier_png,
                dpi=150,
                bbox_inches="tight",
                facecolor=fig.get_facecolor(),
            )
            plt.close(fig)

        chemin_rel = self._formater_chemin_relatif(fichier_png)
        self.last_generated_charts.append(chemin_rel)

        j = self.df_joueurs[self.df_joueurs["joueur"] == nom_resolu].iloc[0]
        return {
            "statut": "succes",
            "joueur": nom_resolu,
            "equipe": j["equipe"],
            "poste_principal": j["poste_principal"],
            "profil_tactique": j["profil_tactique"],
            "chemin_fichier": chemin_rel,
            "bilan_saison": {
                "minutes_jouees": int(j["minutes_jouees"]),
                "matchs_joues": int(j["matchs_joues"]),
                "buts": int(j["buts"]),
                "xg": round(float(j["xg"]), 2),
                "passes_cles": int(j["passes_cles"]),
                "xa": round(float(j["xa"]), 2),
                "pct_passes": round(float(j["pct_passes"]), 1),
            },
        }

    def comparer_joueurs(self, joueur_1: str, joueur_2: str) -> dict[str, Any]:
        """
        Compare deux joueurs via un Pizza Chart comparatif (comparer_joueurs_pizza()),
        sauvegarde le graphique PNG dans temp_charts/ et retourne le chemin + un résumé statistique.

        Args:
            joueur_1: Nom complet ou partiel du premier joueur.
            joueur_2: Nom complet ou partiel du second joueur.
        """
        nom_1, sugg_1 = self._resoudre_nom_joueur(joueur_1)
        if not nom_1:
            return {
                "erreur": f"Premier joueur '{joueur_1}' introuvable dans le dataset.",
                "suggestions": sugg_1,
            }

        nom_2, sugg_2 = self._resoudre_nom_joueur(joueur_2)
        if not nom_2:
            return {
                "erreur": f"Second joueur '{joueur_2}' introuvable dans le dataset.",
                "suggestions": sugg_2,
            }

        self.charts_dir.mkdir(parents=True, exist_ok=True)
        fichier_png = self.charts_dir / f"pizza_{_slugifier(nom_1)}_vs_{_slugifier(nom_2)}.png"

        with _capture_matplotlib_no_show():
            comparer_joueurs_pizza(self.df_joueurs, nom_1, nom_2)
            fig = plt.gcf()
            fig.savefig(
                fichier_png,
                dpi=150,
                bbox_inches="tight",
                facecolor=fig.get_facecolor(),
            )
            plt.close(fig)

        chemin_rel = self._formater_chemin_relatif(fichier_png)
        self.last_generated_charts.append(chemin_rel)

        df_champ = self.df_joueurs[self.df_joueurs["poste_principal"] != "Goalkeeper"].copy()
        j1 = df_champ[df_champ["joueur"] == nom_1].iloc[0]
        j2 = df_champ[df_champ["joueur"] == nom_2].iloc[0]

        comparatif_metriques = []
        avantages_j1 = []
        avantages_j2 = []

        for label, col in METRIQUES_PIZZA:
            pct_series = df_champ[col].rank(pct=True) * 100
            v1 = round(float(j1[col]), 2)
            v2 = round(float(j2[col]), 2)
            p1 = int(round(float(pct_series.loc[j1.name])))
            p2 = int(round(float(pct_series.loc[j2.name])))

            if v1 > v2:
                leader = nom_1
                avantages_j1.append(label)
            elif v2 > v1:
                leader = nom_2
                avantages_j2.append(label)
            else:
                leader = "Égalité"

            comparatif_metriques.append(
                {
                    "metrique": label,
                    "colonne": col,
                    nom_1: {"valeur": v1, "percentile_bundesliga": p1},
                    nom_2: {"valeur": v2, "percentile_bundesliga": p2},
                    "leader": leader,
                }
            )

        resume_statistique = {
            "profils": {
                nom_1: {
                    "equipe": j1["equipe"],
                    "poste_principal": j1["poste_principal"],
                    "profil_tactique": j1["profil_tactique"],
                    "minutes_jouees": int(j1["minutes_jouees"]),
                    "buts": int(j1["buts"]),
                    "xg": round(float(j1["xg"]), 2),
                    "xa": round(float(j1["xa"]), 2),
                },
                nom_2: {
                    "equipe": j2["equipe"],
                    "poste_principal": j2["poste_principal"],
                    "profil_tactique": j2["profil_tactique"],
                    "minutes_jouees": int(j2["minutes_jouees"]),
                    "buts": int(j2["buts"]),
                    "xg": round(float(j2["xg"]), 2),
                    "xa": round(float(j2["xa"]), 2),
                },
            },
            "points_forts_relatifs": {
                nom_1: avantages_j1,
                nom_2: avantages_j2,
            },
            "details_metriques": comparatif_metriques,
        }

        return {
            "statut": "succes",
            "joueur_1": nom_1,
            "joueur_2": nom_2,
            "chemin_fichier": chemin_rel,
            "resume_statistique": resume_statistique,
        }

    def poser_question(self, question: str) -> str:
        """Envoie une question à l'agent Gemini (avec appel automatique des outils) et retourne sa réponse."""
        self.last_generated_charts = []
        historique_avant = list(self.chat.get_history())
        candidats = [self.model_name] + [
            m for m in self.fallback_models if m != self.model_name
        ]

        for idx, modele in enumerate(candidats):
            if idx > 0:
                print(
                    f"[Info] Modèle '{self.model_name}' indisponible. "
                    f"Bascule automatique vers '{modele}'."
                )
                self.model_name = modele
                self.chat = self.client.chats.create(
                    model=self.model_name,
                    config=self.config,
                    history=historique_avant,
                )
            try:
                reponse = self.chat.send_message(question)
                return reponse.text or ""
            except (genai_errors.ClientError, genai_errors.ServerError) as err:
                code = getattr(err, "code", None)
                if code in (404, 503) and idx < len(candidats) - 1:
                    continue
                raise

        return ""

    def reinitialiser_conversation(self) -> None:
        """Réinitialise l'historique de conversation tout en conservant les outils et la configuration."""
        self.last_generated_charts = []
        self.chat = self.client.chats.create(model=self.model_name, config=self.config)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    agent = ScoutAgent()
    questions_test = [
        "Quels sont les 3 meilleurs joueurs de Bundesliga en xA/90 avec au moins 900 minutes jouées ? Génère ensuite la fiche scouting du numéro 1.",
        "Trouve les 3 meilleurs remplaçants potentiels pour Florian Wirtz hors Bayer Leverkusen, puis compare Wirtz avec la piste numéro 1 sur un Pizza Chart.",
    ]

    for idx, question in enumerate(questions_test, start=1):
        print("=" * 80)
        print(f"QUESTION {idx} : {question}")
        print("=" * 80)
        reponse = agent.poser_question(question)
        print(reponse)
        if agent.last_generated_charts:
            print(f"\n[Graphiques générés] : {', '.join(agent.last_generated_charts)}")
        print()
