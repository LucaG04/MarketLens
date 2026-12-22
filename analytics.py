import pandas as pd
import numpy as np
from database import get_engine, load_market_data #on importe les fonctions de connexion et de récupération des données
from config import TRADING_DAYS, SHORT_WINDOW, LONG_WINDOW, BENCHMARK #on importe les paramètres de calcul de la volatilité et le benchmark
from itertools import combinations #on importe la fonction permettant de générer les différentes paires d'actifs

#Fonction permettant de calculer les rendements simples et logarithmiques de chaque actif
def calculate_returns(data):

    data = data.copy() #on travaille sur une copie des données

    data = data.sort_values(by=["ticker", "trade_date"]).reset_index(drop=True) #on trie les données par actif et par date puis on réinitialise l'index

    data["daily_return"] = data.groupby("ticker")["adjusted_close"].pct_change(fill_method=None) #on calcule les rendements simples à partir des prix ajustés

    data["log_return"] = np.log1p(data["daily_return"]) #on calcule les rendements logarithmiques

    return data

#Fonction permettant de calculer la performance cumulée de chaque actif
def calculate_cumulative_returns(data):

    data = data.copy() #on travaille sur une copie des données

    initial_prices = data.groupby("ticker")["adjusted_close"].transform("first") #on récupère le premier prix ajusté de chaque actif

    data["cumulative_return"] = (data["adjusted_close"] / initial_prices) - 1 #on calcule la performance depuis le début de l'historique

    return data

#Fonction permettant de comparer les performances des actifs en base 100
def calculate_base_100(data):

    data = data.copy()

    data["base_100"] = (1 + data["cumulative_return"]) * 100 #on ramène chaque actif à une valeur initiale de 100

    return data

#Fonction permettant de calculer les performances historiques et annualisées de chaque actif
def calculate_performance_summary(data):

    #on regroupe les informations principales de chaque actif
    summary = data.groupby("ticker").agg(
        asset_name=("asset_name", "first"),
        asset_type=("asset_type", "first"),
        first_date=("trade_date", "min"),
        last_date=("trade_date", "max"),
        initial_price=("adjusted_close", "first"),
        final_price=("adjusted_close", "last"),
        cumulative_return=("cumulative_return", "last"),
        base_100=("base_100", "last")
    )

    #on calcule la durée de l'historique en années
    summary["years"] = (summary["last_date"] - summary["first_date"]).dt.days / 365.25

    if (summary["years"] <= 0).any():
        raise ValueError("Insufficient historical data")

    #on calcule le taux de croissance annuel composé
    summary["cagr"] = (summary["final_price"] / summary["initial_price"]) ** (1 / summary["years"]) - 1

    summary = summary.reset_index() #on transforme le ticker en colonne

    return summary

#Fonction permettant de calculer la volatilité journalière et annualisée de chaque actif
def calculate_volatility(data):

    #on calcule l'écart-type des rendements journaliers de chaque actif
    volatility = data.groupby("ticker")["daily_return"].std(ddof=1)

    volatility = volatility.reset_index(name="daily_volatility") #on transforme le résultat en DataFrame

    #on annualise la volatilité journalière
    volatility["annualized_volatility"] = volatility["daily_volatility"] * np.sqrt(TRADING_DAYS)

    return volatility

#Fonction permettant de calculer les volatilités glissantes de chaque actif
def calculate_rolling_volatility(data):

    data = data.copy() #on travaille sur une copie des données

    data = data.sort_values(by=["ticker", "trade_date"]).reset_index(drop=True) #on trie les données par actif et par date

    #on regroupe les rendements journaliers par actif
    returns = data.groupby("ticker")["daily_return"]

    #on calcule la volatilité annualisée sur les 20 derniers rendements
    data["volatility_short"] = returns.transform(
        lambda x: x.rolling(window=SHORT_WINDOW).std(ddof=1) * np.sqrt(TRADING_DAYS)
    )

    #on calcule la volatilité annualisée sur les 60 derniers rendements
    data["volatility_long"] = returns.transform(
        lambda x: x.rolling(window=LONG_WINDOW).std(ddof=1) * np.sqrt(TRADING_DAYS)
    )

    return data

#Fonction permettant d'aligner les rendements des différents actifs
def prepare_aligned_returns(data):

    #on regroupe les prix ajustés de chaque actif dans un tableau commun
    prices = data.pivot(index="trade_date", columns="ticker", values="adjusted_close")

    prices = prices.sort_index() #on trie les dates par ordre chronologique

    #on calcule les rendements sans remplacer les prix manquants
    returns = prices.pct_change(fill_method=None)

    #on conserve uniquement les dates pour lesquelles tous les rendements sont disponibles
    aligned_returns = returns.dropna()

    return aligned_returns

#Fonction permettant de calculer la matrice de covariance des rendements
def calculate_covariance_matrix(returns):

    covariance_matrix = returns.cov(ddof=1) #on calcule la covariance journalière entre les différents actifs

    return covariance_matrix

#Fonction permettant de calculer la matrice de corrélation des rendements
def calculate_correlation_matrix(returns):

    correlation_matrix = returns.corr(method="pearson") #on calcule les coefficients de corrélation de Pearson entre les actifs

    return correlation_matrix

#Fonction permettant de classer les banques selon leur corrélation avec le benchmark
def calculate_benchmark_correlations(correlation_matrix):

    #on récupère les corrélations de chaque actif avec le benchmark
    correlations = correlation_matrix[BENCHMARK]

    correlations = correlations.drop(BENCHMARK) #on retire la corrélation du benchmark avec lui-même

    correlations = correlations.reset_index(name="benchmark_correlation") #on transforme le résultat en DataFrame

    #on classe les banques de la plus corrélée à la moins corrélée au benchmark
    correlations = correlations.sort_values(by="benchmark_correlation", ascending=False)

    return correlations

#Fonction permettant de classer les paires de banques selon leur corrélation
def calculate_bank_correlations(correlation_matrix):

    #on récupère les tickers des banques en excluant le benchmark
    tickers = correlation_matrix.columns.drop(BENCHMARK)

    pairs = [] #on crée une liste pour stocker les différentes paires de banques

    #on parcourt toutes les combinaisons possibles de deux banques
    for ticker_1, ticker_2 in combinations(tickers, 2):

        #on récupère la corrélation entre les deux banques
        correlation = correlation_matrix.loc[ticker_1, ticker_2]

        #on ajoute les informations de chaque paire dans notre liste
        pairs.append({
            "ticker_1": ticker_1,
            "ticker_2": ticker_2,
            "correlation": correlation
        })

    correlations = pd.DataFrame(pairs) #on transforme notre liste de dictionnaires en DataFrame

    #on classe les paires de banques par ordre décroissant de corrélation
    correlations = correlations.sort_values(by="correlation", ascending=False)

    return correlations

#on teste les fonctions d'analyse financière
if __name__ == "__main__":

    #1 récupération des données et calculs financiers

    #Connexion à PostgreSQL
    engine = get_engine() #on crée le moteur de connexion à PostgreSQL

    data = load_market_data(engine) #on récupère les données historiques depuis notre base de données

    #Calcul des rendements
    data = calculate_returns(data) #on calcule les rendements simples et logarithmiques de chaque actif

    #Calcul des performances cumulées et de la base 100
    data = calculate_cumulative_returns(data) #on calcule la performance cumulée de chaque actif
    data = calculate_base_100(data) #on ramène chaque actif à une base 100

    #Calcul des performances historiques et annualisées
    summary = calculate_performance_summary(data) #on regroupe les indicateurs de performance pour chaque actif

    #Classement des banques selon leur performance annualisée
    banks_summary = summary[summary["asset_type"] == "Stock"] #on conserve uniquement les 8 banques en excluant le benchmark
    ranking = banks_summary.sort_values(by="cagr", ascending=False) #on classe les banques par ordre décroissant de performance annualisée

    #Calcul de la volatilité historique
    volatility = calculate_volatility(data) #on calcule la volatilité journalière et annualisée de chaque actif

    #Calcul des volatilités glissantes
    data = calculate_rolling_volatility(data) #on calcule les volatilités glissantes à court et moyen terme

    #Classement des actifs selon leur volatilité annualisée
    volatility_ranking = volatility.sort_values(by="annualized_volatility", ascending=False) #on classe les actifs du plus volatil au moins volatil

    #Dernières volatilités disponibles pour chaque actif
    latest_volatility = data.groupby("ticker").tail(1) #on récupère la dernière observation de chaque actif

    #Alignement des rendements
    aligned_returns = prepare_aligned_returns(data) #on récupère les rendements disponibles sur les mêmes périodes

    #Calcul des matrices de covariance et de corrélation
    covariance_matrix = calculate_covariance_matrix(aligned_returns)
    correlation_matrix = calculate_correlation_matrix(aligned_returns)

    #Classement des banques selon leur corrélation avec le benchmark
    benchmark_correlations = calculate_benchmark_correlations(correlation_matrix)

    #Classement des paires de banques selon leur corrélation
    bank_correlations = calculate_bank_correlations(correlation_matrix)

    #2 anciens affichages utilisés pour vérifier les différents calculs

    #Vérification des données récupérées depuis PostgreSQL
    #print("\nMarket data")
    #print(data.head())
    #print(data.shape)

    #Vérification des rendements simples et logarithmiques
    #print("\nFinancial returns")
    #print(data[["trade_date", "ticker", "adjusted_close", "daily_return", "log_return"]].head(10))

    #Vérification du nombre de rendements manquants
    #print("\nMissing returns")
    #print(data[["daily_return", "log_return"]].isna().sum())

    #Vérification du nombre de rendements disponibles pour chaque actif
    #print("\nNumber of returns by ticker")
    #print(data.groupby("ticker")["daily_return"].count())

    #Vérification des performances cumulées et de la base 100
    #print("\nCumulative returns and base 100")
    #print(data[["trade_date", "ticker", "adjusted_close", "cumulative_return", "base_100"]].head(10))

    #Vérification des performances historiques et annualisées
    #print("\nPerformance summary")
    #print(summary.to_string(index=False))

    #Vérification du classement des banques selon leur performance annualisée
    #print("\nBank performance ranking")
    #print(ranking[["asset_name", "cumulative_return", "cagr", "base_100"]].round(4).to_string(index=False))

    #Vérification des volatilités journalières et annualisées
    #print("\nHistorical volatility")
    #print(volatility.to_string(index=False))

    #Vérification du calcul des volatilités glissantes
    #print("\nRolling volatility")
    #print(data[["trade_date", "ticker", "daily_return", "volatility_short", "volatility_long"]].tail(10))

    #Vérification du nombre de volatilités manquantes
    #print("\nMissing volatility values")
    #print(data[["volatility_short", "volatility_long"]].isna().sum())

    #Vérification du classement des actifs selon leur volatilité
    #print("\nVolatility ranking")
    #print(volatility_ranking.to_string(index=False))

    #Vérification des dernières volatilités disponibles pour chaque actif
    #print("\nLatest rolling volatility")
    #print(latest_volatility[["trade_date", "ticker", "volatility_short", "volatility_long"]].to_string(index=False))

    #Vérification de l'alignement des rendements
    #print("\nAligned returns")
    #print(aligned_returns.head())
    #print(aligned_returns.shape) #on vérifie le nombre de dates communes et d'actifs

    #Vérification des valeurs manquantes après alignement
    #print("\nMissing aligned returns")
    #print(aligned_returns.isna().sum())

    #Vérification de la matrice de covariance
    #print("\nCovariance matrix")
    #print(covariance_matrix.round(6).to_string())

    #Vérification de la matrice de corrélation
    #print("\nCorrelation matrix")
    #print(correlation_matrix.round(4).to_string())

    #Vérification des propriétés de la matrice de corrélation
    #print("\nCorrelation matrix checks")
    #print("Symmetric matrix :", np.allclose(correlation_matrix, correlation_matrix.T)) #on vérifie que la matrice est symétrique
    #print("Diagonal equal to 1 :", np.allclose(np.diag(correlation_matrix), 1)) #on vérifie que chaque actif est parfaitement corrélé avec lui-même

    #3 affichage des résultats

    #Corrélation des banques avec l'EURO STOXX 50
    print("\nBenchmark correlations")
    print(benchmark_correlations.round(4).to_string(index=False))

    #Vérification du nombre de paires de banques
    print("\nNumber of bank pairs")
    print(len(bank_correlations)) #on doit obtenir 28 paires pour 8 banques

    #Les 5 paires de banques les plus corrélées
    print("\nHighest bank correlations")
    print(bank_correlations.head(5).round(4).to_string(index=False))

    #Les 5 paires de banques les moins corrélées
    print("\nLowest bank correlations")
    print(bank_correlations.tail(5).round(4).to_string(index=False))