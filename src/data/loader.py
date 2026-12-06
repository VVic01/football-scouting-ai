import pandas as pd
import pathlib as Path


f = "data/raw/bundesliga_2023_2024_matches.json"

def liste_matchs():
    df = pd.read_json(f)
    
    # On sort directement les noms des équipes avec Pandas (.str.get)
    df["domicile"] = df["home_team"].str.get("home_team_name")
    df["exterieur"] = df["away_team"].str.get("away_team_name")
    
    colonnes = ["match_week", "match_id", "match_date", "domicile", "exterieur", "home_score", "away_score"]
    return df[colonnes].sort_values("match_week")

def journees_club(nom_club):
    df = chercher_club(nom_club)
    return df["match_week"].tolist()

def chercher_journee(journee):
    df = liste_matchs()
    return df[df["match_week"] == journee]

def chercher_club(nom_club):
    df = liste_matchs()
    # On cherche le nom dans la colonne domicile OU dans la colonne extérieur
    filtre = df["domicile"].str.contains(nom_club, case=False) | df["exterieur"].str.contains(nom_club, case=False)
    return df[filtre]

def ouvrir_matchs(id):
    df_event = pd.read_json(f"data/raw/events/{id}.json")
    df_linesup = pd.read_json(f"data/raw/lineups/{id}.json")

    return df_event, df_linesup

def equipe_match(id):
    df_lineups = ouvrir_matchs(id)[1]

    # On récupère le nom de chaque équipe (pour les en-têtes de colonnes)
    nom_dom = df_lineups["team_name"].iloc[0]
    nom_ext = df_lineups["team_name"].iloc[1]

    # On récupère la liste des joueurs de chaque équipe
    joueurs_dom = pd.DataFrame(df_lineups["lineup"].iloc[0])["player_name"]
    joueurs_ext = pd.DataFrame(df_lineups["lineup"].iloc[1])["player_name"]

    # On rassemble les deux dans un seul tableau propre
    return pd.DataFrame({
        f"{nom_dom} (Domicile)": joueurs_dom,
        f"{nom_ext} (Extérieur)": joueurs_ext
    })  

#print(equipe_match(3895052))

def compo_match(id):
    df_event = ouvrir_matchs(id)[0]
    
    # Les 2 premières lignes de df_event sont toujours les compositions de départ ("Starting XI")
    compos = df_event.iloc[0:2]
    
    # --- Équipe 0 (Domicile) ---
    nom_dom = compos["team"].iloc[0]["name"]
    tactique_dom = compos["tactics"].iloc[0]["formation"]
    titulaires_dom = pd.json_normalize(compos["tactics"].iloc[0]["lineup"])
    titulaires_dom = titulaires_dom[["jersey_number", "player.name", "position.name"]]
    
    # --- Équipe 1 (Extérieur) ---
    nom_ext = compos["team"].iloc[1]["name"]
    tactique_ext = compos["tactics"].iloc[1]["formation"]
    titulaires_ext = pd.json_normalize(compos["tactics"].iloc[1]["lineup"])
    titulaires_ext = titulaires_ext[["jersey_number", "player.name", "position.name"]]
    
    print(f"{nom_dom} : système {tactique_dom}")
    print(titulaires_dom)
    print("-" * 40)
    print(f"{nom_ext} : système {tactique_ext}")
    print(titulaires_ext)


# 1. Récupérer les journées contre Dortmund
semaines_dortmund = journees_club("Dortmund")
print("Journées contre Dortmund :", semaines_dortmund)
# Résultat : [13, 30]

# 2. Prendre la première journée (ex: 13) et ouvrir le match
premiere_journee = semaines_dortmund[0]
id_match = chercher_journee(premiere_journee)["match_id"].iloc[0]

events, lineups = ouvrir_matchs(id_match)
print(f"Match de la journée {premiere_journee} ouvert (ID : {id_match})")

print(compo_match(id_match))