import pandas as pd
import glob
import json
from datetime import datetime


def calculer_minutes_et_postes(
    df_events: pd.DataFrame, df_tactique: pd.DataFrame
) -> pd.DataFrame:
    """
    Calcule les minutes jouées, le nombre de matchs, les titularisations
    et le poste principal de chaque joueur sur l'ensemble de la saison.
    """
    # 1. Durée réelle de chaque match (en incluant le temps additionnel)
    fin_matchs = (
        df_events.groupby("match_id")["minute"]
        .max()
        .clip(lower=90)
        .to_dict()
    )

    subs = df_tactique[df_tactique["action"] == "Substitution"].copy()
    records = []

    # 2. Calcul match par match
    for match_id, df_m in df_events.groupby("match_id"):
        fin_m = fin_matchs[match_id]
        subs_m = subs[subs["match_id"] == match_id]

        # Premier remplacement du match (pour isoler les 22 titulaires)
        premier_idx_sub = subs_m["index"].min() if not subs_m.empty else df_m["index"].max() + 1

        titulaires_df = (
            df_m[(df_m["index"] < premier_idx_sub) & (df_m["joueur"].notna())]
            [["equipe", "joueur"]]
            .drop_duplicates()
        )

        # Dictionnaire des minutes de sortie et d'entrée sur ce match
        sorties = subs_m.set_index("joueur_sortant")["minute"].to_dict()
        entrees = subs_m.set_index("joueur_entrant")["minute"].to_dict()

        # Cas A : Les titulaires (début à 0)
        for _, row in titulaires_df.iterrows():
            joueur = row["joueur"]
            equipe = row["equipe"]
            min_fin = sorties.get(joueur, fin_m)
            records.append({
                "equipe": equipe,
                "joueur": joueur,
                "match_id": match_id,
                "titulaire": 1,
                "minutes": max(1, min_fin),
            })

        # Cas B : Les remplaçants entrés en jeu
        for _, row in subs_m.iterrows():
            joueur = row["joueur_entrant"]
            equipe = row["equipe"]
            if pd.isna(joueur):
                continue
            min_debut = row["minute"]
            min_fin = sorties.get(joueur, fin_m)
            records.append({
                "equipe": equipe,
                "joueur": joueur,
                "match_id": match_id,
                "titulaire": 0,
                "minutes": max(1, min_fin - min_debut),
            })

    df_temps = pd.DataFrame(records)

    # 3. Agrégation sur la saison par (equipe, joueur)
    bilan_temps = (
        df_temps.groupby(["equipe", "joueur"], as_index=False)
        .agg(
            matchs_joues=("match_id", "nunique"),
            titularisations=("titulaire", "sum"),
            minutes_jouees=("minutes", "sum"),
        )
    )

    # 4. Récupérer le poste principal (le plus fréquent dans events_saison)
    postes_principaux = (
        df_events.dropna(subset=["equipe", "joueur", "poste"])
        .groupby(["equipe", "joueur"])["poste"]
        .agg(lambda s: s.mode().iloc[0])
        .reset_index()
        .rename(columns={"poste": "poste_principal"})
    )

    resultat = bilan_temps.merge(postes_principaux, on=["equipe", "joueur"], how="left")
    return resultat.sort_values("minutes_jouees", ascending=False).reset_index(drop=True)




def extraire_infos_bio_lineups(dossier_lineups: str = "data/raw/lineups/*.json") -> pd.DataFrame:
    """
    Parcourt les JSON lineups de StatsBomb pour récupérer la nationalité,
    le numéro de maillot et l'âge (au 01/05/2024, fin de saison) de chaque joueur.
    """
    infos_joueurs = {}
    date_ref_saison = datetime(2024, 5, 1)

    for chemin in glob.glob(dossier_lineups):
        with open(chemin, "r", encoding="utf-8") as f:
            data = json.load(f)

        for equipe_bloc in data:
            equipe = equipe_bloc.get("team_name")
            for p in equipe_bloc.get("lineup", []):
                nom = p.get("player_name")
                cle = (equipe, nom)
                if cle in infos_joueurs:
                    continue

                pays = (p.get("country") or {}).get("name", "N/A")
                numero = p.get("jersey_number", "-")
                dob_str = p.get("birth_date")

                age = "N/A"
                if dob_str:
                    dob = datetime.strptime(dob_str, "%Y-%m-%d")
                    age = (
                        date_ref_saison.year
                        - dob.year
                        - ((date_ref_saison.month, date_ref_saison.day) < (dob.month, dob.day))
                    )

                infos_joueurs[cle] = {
                    "equipe": equipe,
                    "joueur": nom,
                    "nationalite": pays,
                    "numero": numero,
                    "age_saison": age,
                }

    return pd.DataFrame(list(infos_joueurs.values()))