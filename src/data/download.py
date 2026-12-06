import json
from pathlib import Path
import requests

BASE_URL = "https://raw.githubusercontent.com/hudl/open-data/master/data"
DATA_DIR = Path("data/raw")

COMPETITION_ID = 9   # Bundesliga
SEASON_ID = 281      # 2023/2024


def download_json(url: str, output_path: Path):
    """Télécharge un fichier JSON et le sauvegarde localement."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    print(f"Téléchargement réussi : {output_path}")
    return data


def download_season():
    """Télécharge tous les matchs, événements et compositions de la saison."""
    matches_url = f"{BASE_URL}/matches/{COMPETITION_ID}/{SEASON_ID}.json"
    matches = download_json(matches_url, DATA_DIR / "bundesliga_2023_2024_matches.json")

    for match in matches:
        match_id = match["match_id"]
        download_json(f"{BASE_URL}/events/{match_id}.json", DATA_DIR / "events" / f"{match_id}.json")
        download_json(f"{BASE_URL}/lineups/{match_id}.json", DATA_DIR / "lineups" / f"{match_id}.json")

    print(f"\nTéléchargement terminé ({len(matches)} matchs).")


if __name__ == "__main__":
    download_season()