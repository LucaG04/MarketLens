import numpy as np
import pandas as pd
from config import VARIATION_THRESHOLD #on importe le seuil de variation des prix

#Fonction permettant de vérifier la qualité des données de marché
def check_data_quality(data):

    missing_values = data.isna().sum() #on compte le nombre de valeurs manquantes pour chaque colonne
    print("\nMissing values")
    print(missing_values)

    duplicates = data.duplicated(subset=["Date", "Ticker"]).sum() #on compte les doublons en fonction de la date et du ticker
    print("\nDuplicates")
    print(duplicates)

    price_columns = ["Open", "High", "Low", "Close", "Adj Close"] #on regroupe les colonnes contenant les prix
    invalid_prices = ((data[price_columns] <= 0) | ~np.isfinite(data[price_columns])).sum() #on compte les prix négatifs ou nuls pour chaque colonne
    print("\nInvalid prices")
    print(invalid_prices)

    #on vérifie la cohérence entre les prix d'ouverture, de clôture, le prix minimum et le prix maximum
    invalid_ohlc = (
        (data["High"] < data["Low"]) |
        (data["Open"] > data["High"]) |
        (data["Open"] < data["Low"]) |
        (data["Close"] > data["High"]) |
        (data["Close"] < data["Low"])
    )
    print("\nInvalid OHLC")
    print(invalid_ohlc.sum()) #on compte le nombre de lignes présentant une incohérence de prix

    #on repère les volumes non finis ou non entiers avant le nettoyage
    volume = data["Volume"]
    print("\nNon-finite or fractional volumes")
    print((~np.isfinite(volume) | (volume != np.floor(volume))).sum())

    negative_volumes = (data["Volume"] < 0).sum() #on compte les volumes négatifs
    zero_volumes = (data["Volume"] == 0).sum() #on compte les volumes nuls pour pouvoir les vérifier
    print("\nNegative volumes")
    print(negative_volumes)
    print("\nZero volumes")
    print(zero_volumes)

#Fonction permettant de détecter les variations exceptionnelles des prix
def check_price_variations(data):

    data = data.sort_values(by=["Ticker", "Date"]).copy() #on trie les données par ticker puis par ordre chronologique
    data["Return"] = data.groupby("Ticker")["Adj Close"].pct_change(fill_method=None) #on calcule les rendements à partir des prix ajustés de chaque actif
    
    extreme_variations = data[data["Return"].abs() >= VARIATION_THRESHOLD] #on récupère les lignes dont la variation est supérieure ou égale à 10% en valeur absolue
    print("\nExtreme price variations")
    print(len(extreme_variations)) #on affiche le nombre de variations exceptionnelles
    print(extreme_variations[["Date", "Ticker", "Adj Close", "Return"]]) #on affiche les informations des observations concernées

    return extreme_variations


#Fonction permettant de comparer les dates disponibles pour chaque actif
def check_missing_dates(data):

    prices = data.pivot(index="Date", columns="Ticker", values="Adj Close") #on regroupe les prix ajustés de chaque actif dans un tableau commun

    missing_dates = prices.isna().sum() #on compte les dates absentes pour chaque actif par rapport à l'ensemble des dates observées

    print("\nMissing dates by ticker")
    print(missing_dates)

    return missing_dates

#Fonction permettant de nettoyer et de préparer les données avant leur insertion dans la base de données
def clean_market_data(data):

    data = data.copy() #on travaille sur une copie pour conserver les données d'origine

    data = data.drop_duplicates() #on supprime les lignes parfaitement identiques

    if data.duplicated(subset=["Date", "Ticker"]).any():
        raise ValueError("Conflicting data for the same date and ticker")

    if data.isna().any().any():
        raise ValueError("Missing values detected")

    price_columns = ["Open", "High", "Low", "Close", "Adj Close"]

    #on refuse les valeurs infinies avant les calculs et l'insertion SQL
    if not np.isfinite(data[price_columns + ["Volume"]]).all().all():
        raise ValueError("Non-finite prices or volumes detected")

    if (data[price_columns] <= 0).any().any():
        raise ValueError("Invalid prices detected")

    if (data["Volume"] < 0).any():
        raise ValueError("Negative volumes detected")

    #on vérifie que le volume est un entier compatible avec le type BIGINT de PostgreSQL
    volume = data["Volume"]
    if (volume >= 2**63).any() or (volume % 1 != 0).any():
        raise ValueError("Invalid volume for PostgreSQL BIGINT")

    data["Volume"] = volume.astype("int64")

    #on vérifie la cohérence des prix avant de poursuivre le traitement
    invalid_ohlc = (
        (data["High"] < data["Low"]) |
        (data["Open"] > data["High"]) |
        (data["Open"] < data["Low"]) |
        (data["Close"] > data["High"]) |
        (data["Close"] < data["Low"])
    )

    if invalid_ohlc.any():
        raise ValueError("Invalid OHLC detected")

    data = data.sort_values(by=["Ticker", "Date"]) #on trie les données par actif et par date

    data = data.reset_index(drop=True) #on réinitialise l'index après le tri

    return data

#Fonction permettant de préparer les données pour leur insertion dans PostgreSQL
def prepare_sql_data(data):

    data = data.copy() #on conserve les noms des colonnes d'origine dans le DataFrame initial

    #on renomme les colonnes pour faciliter les futures requêtes SQL
    data = data.rename(columns={
        "Date": "trade_date",
        "Ticker": "ticker",
        "Open": "open_price",
        "High": "high_price",
        "Low": "low_price",
        "Close": "close_price",
        "Adj Close": "adjusted_close",
        "Volume": "volume"
    })

    data["trade_date"] = pd.to_datetime(data["trade_date"]).dt.date #on conserve uniquement la date sans les heures

    return data
