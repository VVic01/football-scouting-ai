import pandas as pd
from src.models.similarity import trouver_joueurs_similaires
from src.viz.player_card import comparer_joueurs_pizza

df_clusters = pd.read_csv("data/processed/joueurs_clusters.csv")

# 1. Trouver le meilleur remplaçant pour Florian Wirtz dans le même cluster
recrues_wirtz = trouver_joueurs_similaires(df_clusters, "Wirtz", top_n=5, meme_profil_tactique=True)
print(recrues_wirtz.to_string(index=False))

# 2. Comparer Wirtz et la cible #1 sur le Pizza Chart
cible_1 = recrues_wirtz.iloc[0]["joueur"]
comparer_joueurs_pizza(df_clusters, "Wirtz", cible_1)