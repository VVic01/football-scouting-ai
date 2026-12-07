from src.data.cleaner import generer_dataset_saison

events_saison, tactique_saison = generer_dataset_saison()

print("Dimensions events_saison :", events_saison.shape)
print("Dimensions tactique_saison :", tactique_saison.shape)
print("\nAperçu des 5 premières lignes :")
print(events_saison[["journee", "date_match", "joueur", "action", "x", "y"]].head())