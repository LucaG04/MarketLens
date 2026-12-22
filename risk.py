import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import binom, chi2, chi2_contingency, jarque_bera #on importe les outils nécessaires aux tests statistiques
from config import SIGNIFICANCE_LEVEL #on importe le seuil de significativité
from database import get_engine, load_market_data #on importe les fonctions de connexion et de récupération des données
from analytics import calculate_returns #on importe la fonction de calcul des rendements
from config import TRADING_DAYS, BENCHMARK, BANKS, CONFIDENCE_LEVELS, BACKTEST_WINDOW, RISK_FREE_RATE, TARGET_RETURN #on importe les paramètres de calcul des risques

#calcul du drawdown et du maximum drawdown

def calculate_drawdown(data):

    data = data.sort_values(["ticker", "trade_date"]).reset_index(drop=True).copy()

    #on récupère le prix ajusté maximum atteint par chaque actif à chaque date
    data["running_max"] = data.groupby("ticker")["adjusted_close"].cummax()

    data["drawdown"] = data["adjusted_close"] / data["running_max"] - 1

    if not data["drawdown"].between(-1, 0).all():
        raise ValueError("Invalid drawdown values")

    return data


def calculate_max_drawdown(data):

    results = []

    for ticker, group in data.groupby("ticker"):

        group = group.sort_values("trade_date").reset_index(drop=True)

        #on récupère la première date à laquelle la perte maximale a été atteinte
        trough = group["drawdown"].idxmin()
        trough_date = group.loc[trough, "trade_date"]
        max_drawdown = group.loc[trough, "drawdown"]

        #on recherche le dernier sommet avant cette baisse
        peak_price = group.loc[trough, "running_max"]
        previous_prices = group.loc[:trough, "adjusted_close"]
        peak = previous_prices[previous_prices == peak_price].index[-1]
        peak_date = group.loc[peak, "trade_date"]

        #on recherche la première date de retour au sommet à partir du point bas
        recovery = group.loc[trough:]
        recovery = recovery[recovery["adjusted_close"] >= peak_price]

        recovery_date = pd.NaT
        recovery_duration = np.nan

        #on laisse la durée manquante si l'actif n'a pas encore retrouvé son sommet
        if not recovery.empty:
            recovery_date = recovery.iloc[0]["trade_date"]
            recovery_duration = (recovery_date - trough_date).days

        results.append({
            "ticker": ticker,
            "asset_name": group["asset_name"].iloc[0],
            "max_drawdown": max_drawdown,
            "peak_date": peak_date,
            "trough_date": trough_date,
            "drawdown_duration": (trough_date - peak_date).days,
            "recovery_date": recovery_date,
            "recovery_duration": recovery_duration,
            "current_drawdown": group["drawdown"].iloc[-1]
        })

    return pd.DataFrame(results).sort_values("max_drawdown").reset_index(drop=True)


#calcul de la Value at Risk historique sur une séance

def calculate_historical_var(returns, level):

    losses = -returns #on exprime les pertes avec un signe positif

    #on récupère le quantile empirique des pertes
    return np.quantile(losses, level / 100, method="inverted_cdf")


#calcul de la Value at Risk paramétrique sous l'hypothèse de normalité

def calculate_parametric_var(returns, level):

    mean_return = returns.mean()
    volatility = returns.std(ddof=1)

    return norm.ppf(level / 100) * volatility - mean_return


#calcul de l'Expected Shortfall historique

def calculate_expected_shortfall(returns, level):

    losses = np.sort(-np.asarray(returns))[::-1] #on classe les pertes de la plus forte à la plus faible

    #on conserve exactement les 5% ou 1% de pertes les plus élevées
    tail_size = len(losses) * (100 - level) / 100
    count = int(tail_size)
    fraction = tail_size - count

    total_loss = losses[:count].sum()

    #on pondère la dernière observation si le nombre de pertes n'est pas entier
    if fraction > 0:
        total_loss += fraction * losses[count]

    return total_loss / tail_size


#calcul du ratio de Sharpe annualisé

def calculate_sharpe_ratio(returns, annual_rate=RISK_FREE_RATE):

    daily_rate = (1 + annual_rate) ** (1 / TRADING_DAYS) - 1
    excess_returns = returns - daily_rate #on retire le taux sans risque journalier
    volatility = excess_returns.std(ddof=1)

    if volatility == 0:
        return np.nan

    return excess_returns.mean() / volatility * np.sqrt(TRADING_DAYS)


#calcul du ratio de Sortino annualisé

def calculate_sortino_ratio(returns, annual_target=TARGET_RETURN):

    daily_target = (1 + annual_target) ** (1 / TRADING_DAYS) - 1
    excess_returns = returns - daily_target

    #on ramène à zéro les écarts positifs et on garde toutes les séances dans la moyenne
    downside = np.minimum(excess_returns, 0)
    downside_deviation = np.sqrt((downside ** 2).mean())

    if downside_deviation == 0:
        return np.nan

    return excess_returns.mean() / downside_deviation * np.sqrt(TRADING_DAYS)


#backtesting des deux méthodes de calcul de la VaR

def backtest_var(data, window=BACKTEST_WINDOW):

    if window < 2:
        raise ValueError("Invalid backtest window")

    details = []
    results = []

    for ticker, group in data.groupby("ticker"):

        returns = group.sort_values("trade_date").set_index("trade_date")["daily_return"].dropna()

        if len(returns) <= window:
            raise ValueError(f"Insufficient returns for {ticker}")

        #on décale les rendements pour exclure la séance que l'on cherche à tester
        history = returns.shift(1).rolling(window=window, min_periods=window)
        mean_return = history.mean()
        volatility = history.std(ddof=1)

        for level in CONFIDENCE_LEVELS:

            #on estime les deux VaR avec les mêmes observations passées
            historical = history.apply(calculate_historical_var, args=(level,), raw=True)
            parametric = norm.ppf(level / 100) * volatility - mean_return

            for method, forecast in [("historical", historical), ("parametric", parametric)]:

                #on commence le test après la première fenêtre complète
                test = pd.DataFrame({
                    "loss": -returns,
                    "var": forecast
                }).iloc[window:].copy()

                if not np.isfinite(test.to_numpy()).all():
                    raise ValueError(f"Invalid VaR forecast for {ticker}")

                #on compte les séances où la perte dépasse strictement la VaR prévue
                test["exception"] = test["loss"] > test["var"]
                test["ticker"] = ticker
                test["method"] = method
                test["level"] = level
                details.append(test.reset_index())

                expected_rate = (100 - level) / 100
                results.append({
                    "ticker": ticker,
                    "method": method,
                    "level": level,
                    "observations": len(test),
                    "exceptions": int(test["exception"].sum()),
                    "expected_exceptions": len(test) * expected_rate,
                    "exception_rate": test["exception"].mean(),
                    "expected_rate": expected_rate
                })

    return pd.DataFrame(results), pd.concat(details, ignore_index=True)


#tableau récapitulatif des risques de chaque actif

def calculate_risk_summary(data, drawdown_summary):

    results = []

    for ticker, group in data.groupby("ticker"):

        returns = group["daily_return"].dropna() #on retire le premier rendement manquant de chaque actif

        if len(returns) < 2 or not np.isfinite(returns).all():
            raise ValueError(f"Invalid returns for {ticker}")

        row = {
            "ticker": ticker,
            "observations": len(returns),
            "annualized_volatility": returns.std(ddof=1) * np.sqrt(TRADING_DAYS),
            "sharpe_ratio": calculate_sharpe_ratio(returns),
            "sortino_ratio": calculate_sortino_ratio(returns)
        }

        for level in CONFIDENCE_LEVELS:

            row[f"historical_var_{level}"] = calculate_historical_var(returns, level)
            row[f"parametric_var_{level}"] = calculate_parametric_var(returns, level)
            row[f"expected_shortfall_{level}"] = calculate_expected_shortfall(returns, level)

            #on vérifie que la perte moyenne en queue de distribution atteint au moins la VaR
            if row[f"expected_shortfall_{level}"] + 1e-12 < row[f"historical_var_{level}"]:
                raise ValueError(f"Inconsistent Expected Shortfall for {ticker}")

        results.append(row)

    summary = drawdown_summary.merge(pd.DataFrame(results), on="ticker", validate="one_to_one")

    if set(summary["ticker"]) != set(data["ticker"]):
        raise ValueError("Missing assets in risk summary")

    #on classe les actifs selon la VaR historique au niveau de confiance le plus élevé
    highest_level = max(CONFIDENCE_LEVELS)
    return summary.sort_values(f"historical_var_{highest_level}", ascending=False).reset_index(drop=True)


#fonction permettant de réutiliser les résultats pour le dashboard et le reporting
def run_risk_analysis(market_data, window=BACKTEST_WINDOW):

    data = market_data.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"])

    #on vérifie les données nécessaires aux calculs
    if data.empty or data[["ticker", "trade_date", "adjusted_close"]].isna().any().any():
        raise ValueError("Missing market data")

    if data.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("Duplicate prices")

    if not np.isfinite(data["adjusted_close"]).all() or (data["adjusted_close"] <= 0).any():
        raise ValueError("Invalid adjusted prices")

    data = calculate_returns(data)
    data = calculate_drawdown(data)
    drawdown_summary = calculate_max_drawdown(data)
    risk_summary = calculate_risk_summary(data, drawdown_summary)
    backtest_summary, backtest_details = backtest_var(data, window)

    return data, risk_summary, backtest_summary, backtest_details


#Fonction permettant de vérifier la validité statistique des modèles de VaR
def calculate_var_tests(details):

    results = [] #on crée une liste pour stocker les résultats

    #on regroupe les résultats du backtesting par actif, méthode et niveau de confiance
    keys = ["ticker", "method", "level"]

    for (ticker, method, level), group in details.groupby(keys):

        #on trie les dépassements par ordre chronologique
        hits = group.sort_values("trade_date")["exception"].to_numpy(dtype=int)

        n = len(hits) #on récupère le nombre total d'observations

        k = int(hits.sum()) #on compte le nombre de dépassements

        p = (100 - level) / 100 #on calcule la probabilité théorique de dépassement

        if n < 2:
            raise ValueError("Insufficient backtest data")


        #Test de Kupiec

        #on calcule la statistique du rapport de vraisemblance
        lr = 2 * (
            binom.logpmf(k, n, k / n)
            - binom.logpmf(k, n, p)
        )

        #on calcule la p-value à partir de la loi du chi-deux
        kupiec_p = chi2.sf(max(0, lr), df=1)


        #Test d'indépendance de Christoffersen

        #on identifie les transitions entre deux observations successives
        transitions = 2 * hits[:-1] + hits[1:]

        #on construit la matrice des transitions
        table = np.bincount(transitions, minlength=4).reshape(2, 2)

        independence_p = np.nan

        #on vérifie que les transitions permettent de réaliser le test
        if table.sum(axis=0).all() and table.sum(axis=1).all():

            #on calcule la p-value du test du rapport de vraisemblance
            independence_p = chi2_contingency(
                table,
                correction=False,
                lambda_="log-likelihood"
            ).pvalue

        #on conserve les résultats des deux tests
        results.append({
            "ticker": ticker,
            "method": method,
            "level": level,
            "kupiec_p": kupiec_p,
            "independence_p": independence_p
        })

    tests = pd.DataFrame(results) #on transforme les résultats en DataFrame

    #on vérifie si la fréquence théorique des dépassements est rejetée
    tests["coverage_rejected"] = tests["kupiec_p"] < SIGNIFICANCE_LEVEL

    #on vérifie si l'indépendance des dépassements est rejetée
    tests["independence_rejected"] = (
        tests["independence_p"].astype("Float64") < SIGNIFICANCE_LEVEL
    )

    return tests

#Fonction permettant de tester la normalité des rendements journaliers
def calculate_return_normality(data):

    results = [] #on crée une liste pour stocker les résultats

    #on réalise le test de Jarque-Bera pour chaque actif
    for ticker, group in data.groupby("ticker"):

        returns = group["daily_return"].dropna() #on récupère les rendements disponibles

        #on calcule la statistique de Jarque-Bera et sa p-value
        stat, p_value = jarque_bera(returns)

        #on conserve les résultats du test
        results.append({
            "ticker": ticker,
            "jb_stat": stat,
            "jb_p_value": p_value,
            "normality_rejected": p_value < SIGNIFICANCE_LEVEL
        })

    normality = pd.DataFrame(results) #on transforme les résultats en DataFrame

    return normality

#on teste les fonctions d'analyse des risques financiers
if __name__ == "__main__":

    #1. Récupération des données et calcul des risques

    #Connexion à PostgreSQL
    engine = get_engine() #on crée le moteur de connexion à PostgreSQL

    market_data = load_market_data(engine) #on récupère les données historiques

    #on vérifie la présence des 8 banques et du benchmark
    if set(market_data["ticker"]) != set(BANKS) | {BENCHMARK}:
        raise ValueError("Unexpected assets")

    #Calcul des indicateurs de risque et du backtesting
    data, risk_summary, backtest_summary, backtest_details = run_risk_analysis(market_data)

    #on récupère les informations relatives aux drawdowns
    drawdown_summary = risk_summary[[
        "ticker", "asset_name", "max_drawdown", "peak_date", "trough_date",
        "drawdown_duration", "recovery_date", "recovery_duration", "current_drawdown"
    ]].sort_values("max_drawdown")

    #Calcul des tests de Kupiec et de Christoffersen
    tests = calculate_var_tests(backtest_details)

    #on regroupe les résultats du backtesting et des tests statistiques
    var_tests = backtest_summary.merge(
        tests,
        on=["ticker", "method", "level"],
        validate="one_to_one"
    )

    #on vérifie que tous les résultats ont été conservés
    if len(var_tests) != len(backtest_summary):
        raise ValueError("Missing VaR test results")

    #Test de normalité des rendements
    normality = calculate_return_normality(data)

    #on regroupe les résultats des tests par méthode et niveau de confiance
    test_summary = var_tests.groupby(["method", "level"]).agg(
        total_assets=("ticker", "count"),
        coverage_rejected=("coverage_rejected", "sum"),
        independence_rejected=("independence_rejected", "sum"),
        independence_tested=("independence_rejected", "count")
    ).reset_index()

    #on prépare le format d'affichage des pourcentages
    percent = "{:.2%}".format


    #2. Anciens affichages utilisés pour vérifier les différents calculs

    #Vérification des drawdowns
    #print("\nDrawdown calculation")
    #print(data[["trade_date", "ticker", "adjusted_close", "running_max", "drawdown"]].head(15))

    #Classement des actifs selon leur maximum drawdown
    #print("\nMaximum drawdown ranking")
    #print(drawdown_summary[["asset_name", "max_drawdown", "current_drawdown", "peak_date", "trough_date"]].round(6).to_string(index=False))

    #Vérification des durées de baisse et de récupération
    #print("\nDrawdown and recovery duration")
    #print(drawdown_summary[["ticker", "drawdown_duration", "recovery_date", "recovery_duration"]].to_string(index=False))

    #Vérification des dimensions
    #print("\nDrawdown summary dimensions")
    #print(drawdown_summary.shape)

    #Vérification des valeurs manquantes
    #print("\nMissing drawdown values")
    #print(data["drawdown"].isna().sum())

    #Vérification des drawdowns positifs
    #print("\nPositive drawdowns")
    #print((data["drawdown"] > 0).sum())

    #Vérification des ratios de Sharpe et de Sortino
    #print("\nDrawdowns and annualized ratios")
    #print(risk_summary[[
    #    "asset_name", "max_drawdown", "current_drawdown", "annualized_volatility",
    #    "sharpe_ratio", "sortino_ratio"
    #]].to_string(index=False, formatters={
    #    "max_drawdown": percent,
    #    "current_drawdown": percent,
    #    "annualized_volatility": percent,
    #    "sharpe_ratio": "{:.3f}".format,
    #    "sortino_ratio": "{:.3f}".format
    #}))

    #Vérification des dates de récupération
    #print("\nDrawdown and recovery dates")
    #print(drawdown_summary.drop(columns=["asset_name", "max_drawdown", "current_drawdown"]).to_string(index=False))

    #Vérification des VaR et des Expected Shortfall
    #print("\nDaily VaR and Expected Shortfall")
    #risk_columns = [c for c in risk_summary if c.endswith(tuple(f"_{level}" for level in CONFIDENCE_LEVELS))]
    #print(risk_summary[["ticker"] + risk_columns].to_string(
    #    index=False, formatters={c: percent for c in risk_columns}
    #))

    #Vérification du backtesting
    #print("\nVaR backtesting")
    #print(backtest_summary.to_string(index=False, formatters={
    #    "expected_exceptions": "{:.2f}".format,
    #    "exception_rate": percent,
    #    "expected_rate": percent
    #}))

    #Vérification des dimensions et des paramètres
    #print("\nRisk summary dimensions :", risk_summary.shape)
    #print("Backtest summary dimensions :", backtest_summary.shape)
    #print("Backtest window :", BACKTEST_WINDOW)
    #print("Annual risk-free rate :", percent(RISK_FREE_RATE))
    #print("Annual target return :", percent(TARGET_RETURN))


    #3. Affichage des résultats

    #Résultats du test de Kupiec
    print("\nKupiec test")

    print(var_tests[[
        "ticker", "method", "level", "exceptions",
        "exception_rate", "expected_rate",
        "kupiec_p", "coverage_rejected"
    ]].to_string(index=False, formatters={
        "exception_rate": percent,
        "expected_rate": percent,
        "kupiec_p": "{:.8f}".format
    }))

    #Résultats du test d'indépendance de Christoffersen
    print("\nChristoffersen independence test")

    print(var_tests[[
        "ticker", "method", "level",
        "independence_p", "independence_rejected"
    ]].to_string(index=False))

    #Résultats du test de normalité de Jarque-Bera
    print("\nJarque-Bera test")

    print(normality.to_string(index=False))

    #Tableau récapitulatif des tests statistiques
    print("\nVaR validation summary")

    print(test_summary.to_string(index=False))

    #Nombre d'actifs pour lesquels la normalité est rejetée
    print("\nNormality rejected :", normality["normality_rejected"].sum())

    #Vérification des dimensions
    print("\nVaR tests dimensions :", var_tests.shape)
    print("Normality tests dimensions :", normality.shape)

    #Vérification des paramètres statistiques
    print("Significance level :", percent(SIGNIFICANCE_LEVEL))

    #Vérification des tests d'indépendance non calculables
    print("Unavailable independence tests :", var_tests["independence_p"].isna().sum())
