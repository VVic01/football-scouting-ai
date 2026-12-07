from pathlib import Path
import pandas as pd
from src.data.loader import liste_matchs, ouvrir_matchs

def nettoyer_events(df_events: pd.DataFrame) -> pd.DataFrame:
    """Nettoie et aplatit le DataFrame brut des événements d'un match en série spatio-temporelle."""
    df = df_events.copy()

    # 1. Aplatir les dictionnaires principaux (.str.get)
    df["equipe"] = df["team"].str.get("name")
    df["equipe_possession"] = df["possession_team"].str.get("name")
    df["phase_jeu"] = df["play_pattern"].str.get("name")
    df["joueur"] = df["player"].str.get("name")
    df["poste"] = df["position"].str.get("name")
    df["action"] = df["type"].str.get("name")

    # 2. Extraire les coordonnées spatiales de départ [x, y]
    df["x"] = df["location"].str[0]
    df["y"] = df["location"].str[1]

    # 3. Extraire les coordonnées d'arrivée selon le type d'action (Passe, Conduite ou Tir)
    pass_end = df["pass"].str.get("end_location")
    carry_end = df["carry"].str.get("end_location")
    shot_end = df["shot"].str.get("end_location")

    df["end_x"] = pass_end.str[0].fillna(carry_end.str[0]).fillna(shot_end.str[0])
    df["end_y"] = pass_end.str[1].fillna(carry_end.str[1]).fillna(shot_end.str[1])

    # 4. Extraire les détails des passes et des tirs
    df["receveur_passe"] = df["pass"].str.get("recipient").str.get("name")
    df["longueur_passe"] = df["pass"].str.get("length")
    df["resultat_passe"] = df["pass"].str.get("outcome").str.get("name")

    df["xg"] = df["shot"].str.get("statsbomb_xg").fillna(0.0)
    df["resultat_tir"] = df["shot"].str.get("outcome").str.get("name")
    df["key_pass_id"] = df["shot"].str.get("key_pass_id")

    # 5. Appliquer les règles métier StatsBomb
    # Une passe sans 'outcome' est une passe réussie ("Complete")
    df.loc[df["action"] == "Pass", "resultat_passe"] = df.loc[
        df["action"] == "Pass", "resultat_passe"
    ].fillna("Complete")

    # Indicateurs booléens propres
    df["sous_pression"] = df["under_pressure"].fillna(False).astype(bool)
    df["contre_pressing"] = df["counterpress"].fillna(False).astype(bool)

    # 6. Filtrer uniquement les vraies actions associées à un joueur
    df = df[df["joueur"].notna()].copy()

    colonnes_finales = [
        "id", "index", "period", "minute", "second", "duration",
        "possession", "equipe_possession", "phase_jeu",
        "equipe", "joueur", "poste", "action",
        "sous_pression", "contre_pressing",
        "x", "y", "end_x", "end_y",
        "receveur_passe", "longueur_passe", "resultat_passe",
        "xg", "resultat_tir", "key_pass_id",
    ]

    return df[colonnes_finales].reset_index(drop=True)


def extraire_changements(df_events: pd.DataFrame) -> pd.DataFrame:
    """Extrait la chronologie tactique du match (Starting XI, remplacements, changements de système)."""
    df = df_events.copy()
    df["action"] = df["type"].str.get("name")
    df["equipe"] = df["team"].str.get("name")

    evenements_tactiques = ["Starting XI", "Substitution", "Tactical Shift"]
    df = df[df["action"].isin(evenements_tactiques)].copy()

    df["formation"] = df["tactics"].str.get("formation")
    df["joueur_sortant"] = df["player"].str.get("name")
    df["joueur_entrant"] = df["substitution"].str.get("replacement").str.get("name")

    colonnes = [
        "index", "period", "minute", "second",
        "equipe", "action", "formation", "joueur_sortant", "joueur_entrant",
    ]
    return df[colonnes].reset_index(drop=True)



def generer_dataset_saison(dossier_sortie: str = "data/processed") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nettoie les 34 matchs de la saison et sauvegarde les tables propres en CSV."""
    Path(dossier_sortie).mkdir(parents=True, exist_ok=True)
    matchs = liste_matchs()

    liste_events = []
    liste_tactique = []

    for _, match in matchs.iterrows():
        id_match = match["match_id"]
        events_bruts, _ = ouvrir_matchs(id_match)

        df_ev = nettoyer_events(events_bruts)
        df_ev["match_id"] = id_match
        df_ev["journee"] = match["match_week"]
        df_ev["date_match"] = match["match_date"]
        df_ev["domicile"] = match["domicile"]
        df_ev["exterieur"] = match["exterieur"]

        df_tac = extraire_changements(events_bruts)
        df_tac["match_id"] = id_match
        df_tac["journee"] = match["match_week"]

        liste_events.append(df_ev)
        liste_tactique.append(df_tac)

    events_saison = pd.concat(liste_events, ignore_index=True)
    tactique_saison = pd.concat(liste_tactique, ignore_index=True)

    events_saison.to_csv(f"{dossier_sortie}/events_saison.csv", index=False)
    tactique_saison.to_csv(f"{dossier_sortie}/tactique_saison.csv", index=False)

    print(f"Sauvegarde terminée : {len(events_saison)} actions sur {len(matchs)} matchs.")
    return events_saison, tactique_saison