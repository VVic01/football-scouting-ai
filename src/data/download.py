import requests
import json
from pathlib import Path


# URL des données StatsBomb
BASE_URL = "https://raw.githubusercontent.com/hudl/open-data/master/data"

# Chemin vers le dossier des données brutes
DATA_DIR = Path("data/raw")


def download_json(url, output_path):
    """
    Télécharge un fichier JSON et le sauvegarde localement.
    """

    response = requests.get(url, timeout=30)

    # Vérifier que la requête HTTP a réussi
    response.raise_for_status()

    # Récupérer les données JSON
    data = response.json()

    # Créer le dossier si nécessaire
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sauvegarder le JSON
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    print(f"Téléchargement réussi : {output_path}")

    return data


if __name__ == "__main__":

    url = f"{BASE_URL}/competitions.json"

    competitions = download_json(
        url,
        DATA_DIR / "competitions.json"
    )

    print(f"Nombre de compétitions/saisons : {len(competitions)}")
    print("Premier élément :")
    print(competitions[0])

competition_id = 9
season_id = 281
match_id = 3895292

url = f"{BASE_URL}/matches/{competition_id}/{season_id}.json"

matches = download_json(
    url,
    DATA_DIR / "bundesliga_2023_2024_matches.json"
)

for match in matches:

    match_id = match["match_id"]

    # Télécharger les événements
    events_url = f"{BASE_URL}/events/{match_id}.json"
    download_json(
        events_url,
        DATA_DIR / "events" / f"{match_id}.json"
    )

    # Télécharger les compositions
    lineups_url = f"{BASE_URL}/lineups/{match_id}.json"
    download_json(
        lineups_url,
        DATA_DIR / "lineups" / f"{match_id}.json"
    )

print("Téléchargement terminé !")