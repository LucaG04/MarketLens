import pandas as pd
import yfinance as yf

from config import PERIOD, INTERVAL, BANKS, BENCHMARK #on importe les paramètres de période, d'intervalle, nos tickers et le benchmark depuis le fichier config.py

#fonction permettant de récupérer les données historiques d'un actif
def download_data(ticker):

    data = yf.download(
        ticker,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=False, #conserve séparément Close et Adj Close 
        #(Close est le prix de clôture réel, tandis qu'Adj Close est ajusté pour les dividendes et les fractionnements d'actions)
        multi_level_index=False, #permet de ne pas créer un index multi-niveaux pour les colonnes du DataFrame
        progress=False #enlève la barre de progression lors du téléchargement des données
    )

    data["Ticker"] = ticker #permet d'ajouter une colonne "Ticker" au DataFrame pour identifier l'action ou l'indice correspondant aux données

    data = data.reset_index() #permet de réinitialiser l'index du DataFrame pour que la colonne "Date" devienne une colonne normale plutôt qu'un index

    return data

#fonction permettant d'automatiser la récupération et le regroupement des données des 8 banques et du benchmark
def download_all_data():

    tickers = list(BANKS.keys()) + [BENCHMARK] #on récupère les clés du dictionnaire BANKS sous forme de liste et on ajoute notre indice de référence

    all_data = [] #on initialise une liste vide pour stocker les DataFrames de chaque ticker

    for ticker in tickers: #on parcourt les tickers un à un

        print(f"Downloading {ticker}...") 

        data = download_data(ticker) #on appelle notre fonction pour récupérer les données historiques du ticker

        if data.empty:
            raise ValueError(f"No data available for {ticker}")

        all_data.append(data) #on ajoute le DataFrame obtenu à notre liste

    market_data = pd.concat(all_data, ignore_index=True) #on regroupe les DataFrames en un seul (on réinitialise l'index)
 
    return market_data

