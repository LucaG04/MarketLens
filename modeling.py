import pandas as pd
import numpy as np
import statsmodels.api as sm

from statsmodels.stats.stattools import jarque_bera, durbin_watson #on importe les tests de normalité et d'autocorrélation
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_breusch_godfrey #on importe les tests d'hétéroscédasticité et d'autocorrélation

from database import get_engine, load_market_data #on importe les fonctions de connexion et de récupération des données
from analytics import prepare_aligned_returns #on importe la fonction d'alignement des rendements
from config import BENCHMARK, BANKS, SIGNIFICANCE_LEVEL, AUTOCORRELATION_LAGS, LONG_WINDOW #on importe les paramètres du modèle

#Fonction permettant de préparer les variables du modèle de marché
def prepare_model_data(returns):

    #on vérifie que le benchmark est présent dans nos données
    if BENCHMARK not in returns.columns:
        raise ValueError("Benchmark not found")

    #on vérifie que toutes les banques sont présentes
    missing_banks = set(BANKS.keys()) - set(returns.columns)

    if missing_banks:
        raise ValueError(f"Missing banks : {missing_banks}")

    #on récupère les rendements du marché comme variable explicative
    X = returns[BENCHMARK].copy()

    #on récupère les rendements des banques comme variables à expliquer
    Y = returns[list(BANKS.keys())].copy()

    #on vérifie l'absence de valeurs manquantes
    if X.isna().any() or Y.isna().any().any():
        raise ValueError("Missing returns detected")

    #on vérifie que les rendements sont exploitables
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Invalid returns detected")

    if len(returns) < 3 or X.var() == 0:
        raise ValueError("Insufficient market data")

    return X, Y

#Fonction permettant d'estimer les coefficients alpha et bêta par les moindres carrés ordinaires
def calculate_ols_coefficients(X, Y):

    results = [] #on crée une liste pour stocker les résultats de chaque banque

    mean_market = X.mean() #on calcule la moyenne des rendements du marché

    #on calcule la somme des carrés des écarts à la moyenne du marché
    denominator = ((X - mean_market) ** 2).sum()

    if denominator == 0:
        raise ValueError("Zero market variance")

    #on estime les coefficients pour chaque banque
    for ticker in Y.columns:

        bank_returns = Y[ticker] #on récupère les rendements de la banque

        mean_bank = bank_returns.mean() #on calcule la moyenne des rendements de la banque

        #on calcule la somme des produits des écarts à la moyenne
        numerator = ((X - mean_market) * (bank_returns - mean_bank)).sum()

        beta = numerator / denominator #on estime la sensibilité de la banque aux variations du marché

        alpha = mean_bank - beta * mean_market #on estime la constante du modèle

        #on conserve les résultats de chaque banque
        results.append({
            "ticker": ticker,
            "asset_name": BANKS[ticker],
            "alpha": alpha,
            "beta": beta
        })

    coefficients = pd.DataFrame(results) #on transforme la liste de dictionnaires en DataFrame

    return coefficients

#Fonction permettant de vérifier les bêtas à partir de la covariance et de la variance
def calculate_covariance_beta(X, Y):

    results = [] #on crée une liste pour stocker les résultats

    market_variance = X.var(ddof=1) #on calcule la variance des rendements du marché

    if market_variance == 0:
        raise ValueError("Zero market variance")

    #on calcule le bêta de chaque banque
    for ticker in Y.columns:

        covariance = Y[ticker].cov(X) #on calcule la covariance entre les rendements de la banque et du marché

        beta = covariance / market_variance #on divise la covariance par la variance du marché

        #on conserve les résultats de chaque banque
        results.append({
            "ticker": ticker,
            "covariance": covariance,
            "market_variance": market_variance,
            "beta_covariance": beta
        })

    covariance_beta = pd.DataFrame(results) #on transforme la liste de dictionnaires en DataFrame

    return covariance_beta

#Fonction permettant d'estimer les modèles de régression linéaire avec Statsmodels
def calculate_market_models(X, Y):

    models = {} #on crée un dictionnaire pour conserver les modèles de chaque banque

    results = [] #on crée une liste pour stocker les coefficients estimés

    X_constant = sm.add_constant(X) #on ajoute une constante pour estimer l'alpha du modèle

    #on estime une régression linéaire pour chaque banque
    for ticker in Y.columns:

        model = sm.OLS(Y[ticker], X_constant).fit() #on estime les coefficients par les moindres carrés ordinaires

        models[ticker] = model #on conserve le modèle pour les prochaines analyses statistiques

        #on récupère les coefficients estimés par Statsmodels
        results.append({
            "ticker": ticker,
            "asset_name": BANKS[ticker],
            "alpha_statsmodels": model.params["const"],
            "beta_statsmodels": model.params[BENCHMARK],
            "observations": int(model.nobs)
        })

    model_results = pd.DataFrame(results) #on transforme les résultats en DataFrame

    return models, model_results

#Fonction permettant de calculer les coefficients de détermination de chaque modèle
def calculate_r_squared(models, X, Y):

    results = [] #on crée une liste pour stocker les résultats

    #on récupère les indicateurs de chaque modèle de régression
    for ticker, model in models.items():

        r_squared = model.rsquared #on récupère le coefficient de détermination

        adjusted_r_squared = model.rsquared_adj #on récupère le coefficient de détermination ajusté

        #on vérifie le R² à partir du carré de la corrélation avec le marché
        correlation_squared = Y[ticker].corr(X) ** 2

        #on calcule la proportion de variance non expliquée par le modèle
        unexplained_variance = 1 - r_squared

        results.append({
            "ticker": ticker,
            "asset_name": BANKS[ticker],
            "r_squared": r_squared,
            "adjusted_r_squared": adjusted_r_squared,
            "correlation_squared": correlation_squared,
            "unexplained_variance": unexplained_variance
        })

    r_squared_results = pd.DataFrame(results) #on transforme les résultats en DataFrame

    #on vérifie que les R² sont compris entre 0 et 1
    if not r_squared_results["r_squared"].between(0, 1).all():
        raise ValueError("Invalid R-squared values")

    #on vérifie que le R² correspond au carré de la corrélation
    if not np.allclose(r_squared_results["r_squared"], r_squared_results["correlation_squared"], rtol=0, atol=1e-10):
        raise ValueError("Inconsistent R-squared values")

    return r_squared_results

#Fonction permettant de vérifier la significativité statistique des coefficients de régression
def calculate_statistical_tests(models):

    results = [] #on crée une liste pour stocker les résultats des tests statistiques

    #on récupère les résultats statistiques de chaque modèle
    for ticker, model in models.items():

        #on récupère les erreurs standards des coefficients
        alpha_std_error = model.bse["const"]
        beta_std_error = model.bse[BENCHMARK]

        #on récupère les statistiques de Student
        alpha_t_stat = model.tvalues["const"]
        beta_t_stat = model.tvalues[BENCHMARK]

        #on récupère les p-values associées aux coefficients
        alpha_p_value = model.pvalues["const"]
        beta_p_value = model.pvalues[BENCHMARK]

        #on calcule les intervalles de confiance à 95%
        confidence_intervals = model.conf_int(alpha=SIGNIFICANCE_LEVEL)

        #on récupère les bornes inférieures et supérieures des intervalles
        alpha_lower = confidence_intervals.loc["const", 0]
        alpha_upper = confidence_intervals.loc["const", 1]

        beta_lower = confidence_intervals.loc[BENCHMARK, 0]
        beta_upper = confidence_intervals.loc[BENCHMARK, 1]

        #on vérifie si les coefficients sont significativement différents de zéro
        alpha_significant = alpha_p_value < SIGNIFICANCE_LEVEL
        beta_significant = beta_p_value < SIGNIFICANCE_LEVEL

        #on conserve les résultats des tests statistiques
        results.append({
            "ticker": ticker,
            "asset_name": BANKS[ticker],
            "alpha_std_error": alpha_std_error,
            "beta_std_error": beta_std_error,
            "alpha_t_stat": alpha_t_stat,
            "beta_t_stat": beta_t_stat,
            "alpha_p_value": alpha_p_value,
            "beta_p_value": beta_p_value,
            "alpha_lower": alpha_lower,
            "alpha_upper": alpha_upper,
            "beta_lower": beta_lower,
            "beta_upper": beta_upper,
            "alpha_significant": alpha_significant,
            "beta_significant": beta_significant
        })

    statistical_tests = pd.DataFrame(results) #on transforme les résultats en DataFrame

    #on vérifie l'absence de valeurs manquantes
    if statistical_tests.isna().any().any():
        raise ValueError("Missing statistical results")

    #on vérifie que les p-values sont comprises entre 0 et 1
    if not statistical_tests["alpha_p_value"].between(0, 1).all():
        raise ValueError("Invalid alpha p-values")

    if not statistical_tests["beta_p_value"].between(0, 1).all():
        raise ValueError("Invalid beta p-values")

    return statistical_tests

#Fonction permettant d'analyser les résidus des modèles de régression
def analyze_residuals(models):

    results = [] #on crée une liste pour stocker les résultats des tests

    residuals = pd.DataFrame() #on crée un DataFrame pour conserver les résidus de chaque banque

    for ticker, model in models.items():

        errors = model.resid #on récupère les résidus du modèle

        residuals[ticker] = errors #on ajoute les résidus de la banque dans notre DataFrame

        #on calcule la moyenne et l'écart-type des résidus
        residual_mean = errors.mean()
        residual_std = errors.std(ddof=1)

        #on effectue le test de Jarque-Bera pour vérifier la normalité des résidus
        jb_stat, jb_p_value, skewness, kurtosis = jarque_bera(errors)

        #on effectue le test de Breusch-Pagan pour détecter une éventuelle hétéroscédasticité
        bp_stat, bp_p_value, _, _ = het_breuschpagan(errors, model.model.exog, robust=True)

        #on calcule la statistique de Durbin-Watson
        dw_stat = durbin_watson(errors)

        #on effectue le test de Breusch-Godfrey pour détecter une éventuelle autocorrélation des résidus
        bg_stat, bg_p_value, _, _ = acorr_breusch_godfrey(model, nlags=AUTOCORRELATION_LAGS, result_object=False)

        #on compare les p-values au seuil de significativité
        normality_rejected = jb_p_value < SIGNIFICANCE_LEVEL
        heteroscedasticity = bp_p_value < SIGNIFICANCE_LEVEL
        autocorrelation = bg_p_value < SIGNIFICANCE_LEVEL

        #on conserve les résultats des différents tests
        results.append({
            "ticker": ticker,
            "asset_name": BANKS[ticker],
            "residual_mean": residual_mean,
            "residual_std": residual_std,
            "skewness": skewness,
            "kurtosis": kurtosis,
            "jb_stat": jb_stat,
            "jb_p_value": jb_p_value,
            "normality_rejected": normality_rejected,
            "bp_stat": bp_stat,
            "bp_p_value": bp_p_value,
            "heteroscedasticity": heteroscedasticity,
            "dw_stat": dw_stat,
            "bg_stat": bg_stat,
            "bg_p_value": bg_p_value,
            "autocorrelation": autocorrelation
        })

    residual_tests = pd.DataFrame(results) #on transforme les résultats en DataFrame

    #on vérifie l'absence de valeurs manquantes
    if residual_tests.isna().any().any():
        raise ValueError("Missing residual test results")

    #on vérifie que la moyenne des résidus est proche de zéro
    if not np.allclose(residual_tests["residual_mean"], 0, atol=1e-10):
        raise ValueError("Non-zero residual mean")

    #on vérifie que les p-values sont comprises entre 0 et 1
    p_value_columns = ["jb_p_value", "bp_p_value", "bg_p_value"]

    for column in p_value_columns:

        if not residual_tests[column].between(0, 1).all():
            raise ValueError(f"Invalid p-values for {column}")

    return residuals, residual_tests

#Fonction permettant de calculer les erreurs standards robustes de Newey-West
def calculate_hac_models(models):

    hac_models = {}

    for ticker, model in models.items():

        #on reprend les mêmes données et on utilise 5 retards pour la correction HAC
        hac_model = model.model.fit(
            cov_type="HAC",
            cov_kwds={"maxlags": AUTOCORRELATION_LAGS, "kernel": "bartlett", "use_correction": True},
            use_t=True
        )

        #on vérifie que les coefficients alpha et bêta restent identiques
        if not np.allclose(model.params, hac_model.params, rtol=0, atol=1e-10):
            raise ValueError(f"Different coefficients for {ticker}")

        hac_models[ticker] = hac_model

    return hac_models

#Fonction permettant de calculer le bêta glissant de chaque banque
def calculate_rolling_beta(X, Y, window=LONG_WINDOW):

    #on vérifie que le nombre d'observations est suffisant
    if window < 2 or len(X) < window:
        raise ValueError("Insufficient data or invalid window")

    #on vérifie que les dates sont identiques et triées par ordre chronologique
    if not X.index.equals(Y.index) or not X.index.is_monotonic_increasing or not X.index.is_unique:
        raise ValueError("Invalid dates for rolling beta")

    #on calcule la variance glissante des rendements du marché
    market_variance = X.rolling(window).var(ddof=1)

    #on vérifie que la variance du marché est strictement positive
    if (market_variance.iloc[window - 1:] <= 0).any():
        raise ValueError("Zero market variance in a rolling window")

    rolling_beta = pd.DataFrame(index=X.index) #on crée un DataFrame en conservant les dates

    #on calcule le bêta glissant de chaque banque
    for ticker in Y.columns:

        #on calcule la covariance glissante entre les rendements de la banque et du marché
        covariance = Y[ticker].rolling(window).cov(X, ddof=1)

        rolling_beta[ticker] = covariance / market_variance #on calcule le bêta sur chaque fenêtre de 60 observations

    #on vérifie que les bêtas sont disponibles dès la première fenêtre complète
    if not np.isfinite(rolling_beta.iloc[window - 1:].to_numpy()).all():
        raise ValueError("Invalid rolling beta")

    return rolling_beta

#Fonction permettant de regrouper les principaux résultats des modèles de régression
def calculate_model_summary(coefficients, r_squared_results, hac_tests, residual_tests, rolling_beta):

    summary = coefficients.copy() #on récupère les coefficients alpha et bêta de chaque banque

    #on ajoute les coefficients de détermination
    summary = summary.merge(
        r_squared_results[["ticker", "r_squared", "adjusted_r_squared", "unexplained_variance"]],
        on="ticker",
        validate="one_to_one"
    )

    #on ajoute les résultats des tests statistiques corrigés par Newey-West
    summary = summary.merge(
        hac_tests[[
            "ticker",
            "alpha_p_value",
            "beta_p_value",
            "alpha_significant",
            "beta_significant",
            "alpha_lower",
            "alpha_upper",
            "beta_lower",
            "beta_upper"
        ]],
        on="ticker",
        validate="one_to_one"
    )

    #on ajoute les résultats des tests sur les résidus
    summary = summary.merge(
        residual_tests[[
            "ticker",
            "residual_std",
            "normality_rejected",
            "heteroscedasticity",
            "autocorrelation"
        ]],
        on="ticker",
        validate="one_to_one"
    )

    #on récupère le dernier bêta glissant de chaque banque
    latest_beta = rolling_beta.iloc[-1].rename("rolling_beta").rename_axis("ticker").reset_index()

    summary = summary.merge(latest_beta, on="ticker", validate="one_to_one")

    #on calcule l'écart entre le bêta récent et le bêta historique
    summary["beta_difference"] = summary["rolling_beta"] - summary["beta"]

    #on ajoute la date de la dernière observation commune
    summary["last_date"] = rolling_beta.index[-1]

    #on vérifie que toutes les banques sont présentes
    if set(summary["ticker"]) != set(BANKS):
        raise ValueError("Missing banks in model summary")

    #on vérifie l'absence de valeurs manquantes
    if summary.isna().any().any():
        raise ValueError("Missing values in model summary")

    #on classe les banques selon leur bêta historique
    summary = summary.sort_values(by="beta", ascending=False).reset_index(drop=True)

    return summary

#on teste les fonctions de modélisation statistique
if __name__ == "__main__":

    #1. Récupération des données et calculs statistiques

    #Connexion à PostgreSQL
    engine = get_engine() #on crée le moteur de connexion à PostgreSQL

    data = load_market_data(engine) #on récupère les données historiques depuis notre base de données

    #Alignement des rendements
    aligned_returns = prepare_aligned_returns(data) #on conserve les rendements disponibles sur les mêmes périodes

    #Préparation des variables du modèle de marché
    X, Y = prepare_model_data(aligned_returns) #on sépare les rendements du marché de ceux des banques

    #Estimation des coefficients par les moindres carrés ordinaires
    coefficients = calculate_ols_coefficients(X, Y) #on estime les coefficients alpha et bêta de chaque banque

    #Classement des banques selon leur bêta
    beta_ranking = coefficients.sort_values(by="beta", ascending=False) #on classe les banques selon leur sensibilité au marché

    #Calcul du bêta à partir de la covariance et de la variance
    covariance_beta = calculate_covariance_beta(X, Y)

    #Comparaison des deux méthodes de calcul du bêta
    beta_comparison = coefficients.merge(covariance_beta, on="ticker", validate="one_to_one")

    beta_comparison["difference"] = (beta_comparison["beta"] - beta_comparison["beta_covariance"]).abs() #on calcule l'écart absolu entre les deux bêtas

    identical_beta = np.allclose(beta_comparison["beta"], beta_comparison["beta_covariance"], rtol=0, atol=1e-10)

    if not identical_beta:
        raise ValueError("Inconsistent beta coefficients")

    #Estimation des modèles de régression linéaire avec Statsmodels
    models, model_results = calculate_market_models(X, Y)

    #Comparaison des coefficients calculés manuellement avec ceux de Statsmodels
    model_comparison = coefficients.merge(model_results, on=["ticker", "asset_name"], validate="one_to_one")

    #on calcule les écarts absolus entre les coefficients obtenus
    model_comparison["alpha_difference"] = (model_comparison["alpha"] - model_comparison["alpha_statsmodels"]).abs()

    model_comparison["beta_difference"] = (model_comparison["beta"] - model_comparison["beta_statsmodels"]).abs()

    #on vérifie que les coefficients estimés sont identiques à une tolérance numérique près
    identical_alpha = np.allclose(model_comparison["alpha"], model_comparison["alpha_statsmodels"], rtol=0, atol=1e-10)

    identical_ols_beta = np.allclose(model_comparison["beta"], model_comparison["beta_statsmodels"], rtol=0, atol=1e-10)

    if len(model_comparison) != len(BANKS):
        raise ValueError("Missing regression results")

    if not identical_alpha or not identical_ols_beta:
        raise ValueError("Inconsistent regression coefficients")

    #Calcul des coefficients de détermination
    r_squared_results = calculate_r_squared(models, X, Y) #on récupère les R² et les R² ajustés de chaque modèle

    #Classement des banques selon la part de variance expliquée par le marché
    r_squared_ranking = r_squared_results.sort_values(by="r_squared", ascending=False)

    #Calcul des tests statistiques et des intervalles de confiance
    statistical_tests = calculate_statistical_tests(models)

    #on compte le nombre de coefficients statistiquement significatifs
    significant_alpha = statistical_tests["alpha_significant"].sum()

    significant_beta = statistical_tests["beta_significant"].sum()

    #Analyse des résidus des modèles de régression
    residuals, residual_tests = analyze_residuals(models)

    #on compte le nombre de modèles pour lesquels les hypothèses sont rejetées
    normality_rejected_count = residual_tests["normality_rejected"].sum()

    heteroscedasticity_count = residual_tests["heteroscedasticity"].sum()

    autocorrelation_count = residual_tests["autocorrelation"].sum()

    #Correction des erreurs standards avec la méthode de Newey-West
    hac_models = calculate_hac_models(models)

    hac_tests = calculate_statistical_tests(hac_models) #on recalcule les tests et les intervalles de confiance

    #on compare les résultats classiques et les résultats robustes pour chaque banque
    hac_comparison = statistical_tests.merge(
        hac_tests, on=["ticker", "asset_name"], suffixes=("_ols", "_hac"), validate="one_to_one"
    )

    if set(hac_comparison["ticker"]) != set(BANKS):
        raise ValueError("Missing HAC results")

    #Calcul des bêtas glissants
    rolling_beta = calculate_rolling_beta(X, Y)

    #on compare le dernier bêta glissant au bêta calculé sur l'ensemble de l'historique
    beta_summary = coefficients.set_index("ticker")[["asset_name", "beta"]].copy()

    beta_summary["rolling_beta"] = rolling_beta.iloc[-1] #on récupère le dernier bêta glissant de chaque banque

    #on vérifie le dernier bêta avec une régression sur les 60 dernières observations
    last_X = sm.add_constant(X.tail(LONG_WINDOW))

    last_betas = [] #on crée une liste pour conserver les bêtas estimés par Statsmodels

    for ticker in Y.columns:

        last_model = sm.OLS(Y[ticker].tail(LONG_WINDOW), last_X).fit()

        last_betas.append(last_model.params[BENCHMARK])

    #on vérifie que les deux méthodes donnent les mêmes résultats
    matching_betas = np.allclose(rolling_beta.iloc[-1], last_betas, rtol=0, atol=1e-10)

    if not matching_betas:
        raise ValueError("Inconsistent rolling beta")

    #on classe les banques selon leur dernier bêta glissant
    beta_summary = beta_summary.sort_values(by="rolling_beta", ascending=False)

    #Création du tableau récapitulatif des modèles de régression
    model_summary = calculate_model_summary(
        coefficients,
        r_squared_results,
        hac_tests,
        residual_tests,
        rolling_beta
    )


    #2. Anciens affichages utilisés pour vérifier les différents calculs

    #Vérification des rendements du marché
    #print("\nMarket returns")
    #print(X.head())

    #Vérification des rendements des banques
    #print("\nBank returns")
    #print(Y.head())

    #Vérification des dimensions des variables
    #print("\nMarket returns dimensions")
    #print(X.shape)

    #print("\nBank returns dimensions")
    #print(Y.shape)

    #Vérification des valeurs manquantes
    #print("\nMissing market returns")
    #print(X.isna().sum())

    #print("\nMissing bank returns")
    #print(Y.isna().sum())

    #Vérification de la correspondance des dates
    #print("\nIdentical dates")
    #print(X.index.equals(Y.index))

    #Vérification des coefficients alpha et bêta
    #print("\nOLS coefficients")
    #print(coefficients.round(6).to_string(index=False))

    #Vérification du classement des banques selon leur sensibilité au marché
    #print("\nBeta ranking")
    #print(beta_ranking[["asset_name", "beta"]].round(4).to_string(index=False))

    #Vérification des coefficients manquants
    #print("\nMissing coefficients")
    #print(coefficients[["alpha", "beta"]].isna().sum())

    #Vérification des bêtas calculés par la covariance et la variance
    #print("\nCovariance beta")
    #print(covariance_beta.round(8).to_string(index=False))

    #Comparaison des deux méthodes de calcul du bêta
    #print("\nBeta comparison")
    #print(beta_comparison[["ticker", "beta", "beta_covariance", "difference"]].round(10).to_string(index=False))

    #Vérification de l'écart maximal entre les deux méthodes
    #print("\nMaximum difference")
    #print(beta_comparison["difference"].max())

    #Vérification de l'égalité des coefficients
    #print("\nIdentical beta coefficients")
    #print(identical_beta)

    #Vérification des résultats des régressions linéaires
    #print("\nStatsmodels regression results")
    #print(model_results.round(6).to_string(index=False))

    #Comparaison des estimations manuelles et de Statsmodels
    #print("\nRegression coefficients comparison")
    #print(model_comparison[["ticker", "alpha", "alpha_statsmodels", "beta", "beta_statsmodels"]].round(6).to_string(index=False))

    #Vérification des écarts entre les coefficients
    #print("\nMaximum alpha difference")
    #print(model_comparison["alpha_difference"].max())

    #print("\nMaximum beta difference")
    #print(model_comparison["beta_difference"].max())

    #print("\nIdentical alpha coefficients")
    #print(identical_alpha)

    #print("\nIdentical beta coefficients")
    #print(identical_ols_beta)

    #Affichage du résumé statistique de la régression de Société Générale
    #print("\nSociete Generale regression summary")
    #print(models["GLE.PA"].summary())

    #Vérification des coefficients de détermination
    #print("\nR-squared results")
    #print(r_squared_results.round(6).to_string(index=False))

    #Classement des banques selon leur R²
    #print("\nR-squared ranking")
    #print(r_squared_ranking[["asset_name", "r_squared", "adjusted_r_squared", "unexplained_variance"]].round(4).to_string(index=False))

    #Vérification de la correspondance entre le R² et le carré de la corrélation
    #print("\nR-squared verification")
    #print(np.allclose(r_squared_results["r_squared"], r_squared_results["correlation_squared"], rtol=0, atol=1e-10))

    #Vérification des valeurs manquantes
    #print("\nMissing R-squared values")
    #print(r_squared_results.isna().sum())

    #Tests de Student sur les coefficients alpha
    #print("\nAlpha statistical tests")
    #print(statistical_tests[["ticker", "alpha_std_error", "alpha_t_stat", "alpha_p_value", "alpha_significant"]].to_string(index=False))

    #Tests de Student sur les coefficients bêta
    #print("\nBeta statistical tests")
    #print(statistical_tests[["ticker", "beta_std_error", "beta_t_stat", "beta_p_value", "beta_significant"]].to_string(index=False))

    #Intervalles de confiance à 95%
    #print("\nConfidence intervals")
    #print(statistical_tests[["ticker", "alpha_lower", "alpha_upper", "beta_lower", "beta_upper"]].round(6).to_string(index=False))

    #Nombre de coefficients significatifs au seuil de 5%
    #print("\nSignificant alpha coefficients")
    #print(significant_alpha)

    #print("\nSignificant beta coefficients")
    #print(significant_beta)

    #Vérification des valeurs manquantes
    #print("\nMissing statistical values")
    #print(statistical_tests.isna().sum())

    #Vérification des dimensions du tableau des résidus
    #print("\nResiduals dimensions")
    #print(residuals.shape)

    #Statistiques descriptives des résidus
    #print("\nResidual statistics")
    #print(residual_tests[["ticker", "residual_mean", "residual_std", "skewness", "kurtosis"]].round(6).to_string(index=False))

    #Test de normalité des résidus
    #print("\nJarque-Bera test")
    #print(residual_tests[["ticker", "jb_stat", "jb_p_value", "normality_rejected"]].to_string(index=False))

    #Test d'hétéroscédasticité
    #print("\nBreusch-Pagan test")
    #print(residual_tests[["ticker", "bp_stat", "bp_p_value", "heteroscedasticity"]].to_string(index=False))

    #Tests d'autocorrélation des résidus
    #print("\nAutocorrelation tests")
    #print(residual_tests[["ticker", "dw_stat", "bg_stat", "bg_p_value", "autocorrelation"]].to_string(index=False))

    #Bilan des tests statistiques
    #print("\nResidual diagnostics summary")
    #print("Normality rejected :", normality_rejected_count)
    #print("Heteroscedasticity detected :", heteroscedasticity_count)
    #print("Autocorrelation detected :", autocorrelation_count)

    #Vérification des valeurs manquantes
    #print("\nMissing residuals")
    #print(residuals.isna().sum())

    #Comparaison des erreurs standards et des p-values
    #for coefficient in ["alpha", "beta"]:

        #columns = [
            #"ticker",
            #f"{coefficient}_std_error_ols", f"{coefficient}_std_error_hac",
            #f"{coefficient}_p_value_ols", f"{coefficient}_p_value_hac",
            #f"{coefficient}_significant_ols", f"{coefficient}_significant_hac"
        #]

        #print(f"\n{coefficient.capitalize()} - OLS / HAC")
        #print(hac_comparison[columns].to_string(index=False))
        #print("Significant coefficients (HAC) :", hac_tests[f"{coefficient}_significant"].sum())

    #Intervalles de confiance après correction
    #print("\nHAC confidence intervals")
    #print(hac_tests[["ticker", "alpha_lower", "alpha_upper", "beta_lower", "beta_upper"]].round(6).to_string(index=False))

    #print("\nModels checked :", len(hac_models))
    #print("Newey-West lags :", AUTOCORRELATION_LAGS)

    #Vérification des dimensions du tableau des bêtas glissants
    #print("\nRolling beta window :", LONG_WINDOW)
    #print("Rolling beta dimensions :", rolling_beta.shape)

    #Vérification du nombre de bêtas manquants
    #print("\nMissing rolling betas")
    #print(rolling_beta.isna().sum())

    #Comparaison des bêtas historiques et des derniers bêtas glissants
    #print("\nLatest rolling beta :", rolling_beta.index[-1])
    #print(beta_summary.round(6).to_string())

    #Vérification des résultats avec Statsmodels
    #print("\nRolling beta matches OLS :", matching_betas)


    #3. Affichage des résultats

    #Tableau récapitulatif des modèles de régression
    print("\nMarket model summary")
    print(model_summary[[
        "asset_name",
        "alpha",
        "beta",
        "rolling_beta",
        "beta_difference",
        "r_squared",
        "adjusted_r_squared"
    ]].round(6).to_string(index=False))

    #Résultats des tests statistiques après correction de Newey-West
    print("\nStatistical significance")
    print(model_summary[[
        "ticker",
        "alpha_p_value",
        "beta_p_value",
        "alpha_significant",
        "beta_significant"
    ]].to_string(index=False))

    #Bilan des tests sur les résidus
    print("\nResidual diagnostics")
    print(model_summary[[
        "ticker",
        "normality_rejected",
        "heteroscedasticity",
        "autocorrelation"
    ]].to_string(index=False))

    #Vérification des dimensions du tableau final
    print("\nModel summary dimensions")
    print(model_summary.shape)

    #Vérification du nombre total de valeurs manquantes
    print("\nMissing values")
    print(model_summary.isna().sum().sum())