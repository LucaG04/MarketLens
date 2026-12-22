from data_cleaning import check_data_quality, check_price_variations, check_missing_dates, clean_market_data, prepare_sql_data #on importe les fonctions de contrôle et de nettoyage des données
from database import get_engine, test_connection, insert_market_data #on importe les fonctions de connexion et d'insertion dans PostgreSQL

#Fonction permettant de télécharger, contrôler et enregistrer les cotations
def main():

    #on charge yfinance uniquement lorsqu'on lance la collecte
    from data_collection import download_all_data

    market_data = download_all_data() #on récupère les données historiques des 8 banques et du benchmark

    #print(market_data.head()) #par défaut = 5

    #print(market_data.tail()) #par défaut = 5

    #print(market_data.shape)

    #print(market_data["Ticker"].unique()) #on affiche les différents tickers présents pour vérifier que tous les actifs ont été récupérés

    #print(market_data["Ticker"].value_counts()) #affiche le nombre d'observations pour chaque ticker

    #market_data.info() #on vérifie le type des données et la présence éventuelle de valeurs manquantes

    print(market_data.shape) #on affiche les dimensions du DataFrame

    print(market_data["Ticker"].value_counts()) #on vérifie le nombre d'observations par ticker


    #Contrôle qualité des données

    check_data_quality(market_data) #on effectue les différents contrôles qualité sur les données récupérées

    #extreme_variations = check_price_variations(market_data) #on détecte les variations exceptionnelles des prix

    #missing_dates = check_missing_dates(market_data) #on compare les dates disponibles pour chaque actif


    #Nettoyage des données

    clean_data = clean_market_data(market_data) #on nettoie les données et on vérifie les erreurs critiques avant de poursuivre les calculs

    extreme_variations = check_price_variations(clean_data) #on détecte les variations exceptionnelles sur les données nettoyées

    missing_dates = check_missing_dates(clean_data) #on compare les dates disponibles pour chaque actif après nettoyage


    #Préparation des données pour PostgreSQL

    sql_data = prepare_sql_data(clean_data) #on adapte les noms des colonnes et le format des dates pour l'insertion dans PostgreSQL

    print("\nData ready for SQL")

    print(sql_data.head()) #on vérifie les premières lignes après modification des colonnes

    print(sql_data.shape) #on vérifie le nombre d'observations après nettoyage

    sql_data.info() #on vérifie les types des données avant leur insertion dans la base de données

    #Connexion à PostgreSQL
    engine = get_engine() #on crée le moteur de connexion à notre base de données

    try:
        test_connection(engine) #on vérifie la base et la liste des actifs
        insert_market_data(engine, sql_data) #on enregistre les cotations nettoyées
    finally:
        engine.dispose() #on libère les connexions même en cas d'erreur


#on évite de lancer le téléchargement lors de l'import du fichier
if __name__ == "__main__":
    main()
