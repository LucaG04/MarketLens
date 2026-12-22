#on lance le dashboard avec python3 launch.py ou py launch.py
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from launch import read_source
from config import (BANKS, BENCHMARK, SHORT_WINDOW, LONG_WINDOW, TRADING_DAYS,
                    BACKTEST_WINDOW, CONFIDENCE_LEVELS, SIGNIFICANCE_LEVEL,
                    RISK_FREE_RATE, TARGET_RETURN)
import analytics as an
import modeling as model
import risk

#Configuration du dashboard

PAGES = ["Vue d’ensemble", "Performance", "Volatilité", "Corrélations",
         "Modèle de marché", "Risques", "Backtesting"]
NAMES = {**BANKS, BENCHMARK: "EURO STOXX 50"}
COLORS = dict(zip(BANKS, ["#2563EB", "#008578", "#C64F36", "#805AD5",
                           "#B57900", "#0284AD", "#BE427F", "#62952E"]))
COLORS[BENCHMARK] = "#8795AC"


#on recharge les cotations toutes les 15 minutes ou à la demande
@st.cache_data(ttl=900, show_spinner="Lecture des cotations…")
def load_prices(mode):
    return read_source(mode)


#Filtres et affichage des résultats

def filters(prices, source, warning):
    with st.sidebar:
        st.title("MarketLens", anchor=False)
        st.caption("BANQUES EUROPÉENNES  /  EUR")
        page = st.radio("Analyse", PAGES)
        st.divider()
        start = prices["trade_date"].min().date()
        end = prices["trade_date"].max().date()
        dates = st.date_input("Période", (start, end), min_value=start,
                              max_value=end, format="DD/MM/YYYY")
        banks = st.multiselect("Banques", list(BANKS), default=list(BANKS),
                               format_func=NAMES.get)
        st.caption("Indice de référence · EURO STOXX 50")
        st.caption(f"{source} · Dernière cotation le {end:%d/%m/%Y}")
        if warning:
            st.warning(warning)
        if st.button("Relire les données locales", width="stretch"):
            load_prices.clear()
            st.rerun()

    if len(dates) != 2 or not banks:
        st.info("Sélectionne les deux dates et au moins une banque.")
        st.stop()

    #on conserve le benchmark et on recalcule les indicateurs sur la période choisie
    period = prices[prices["trade_date"].between(*pd.to_datetime(list(dates)))]
    tickers = banks + [BENCHMARK]
    data = period[period["ticker"].isin(tickers)].copy()
    counts = data.groupby("ticker").size().reindex(tickers, fill_value=0)
    if counts.min() < 3:
        st.info("Élargis la période pour obtenir au moins trois cotations par actif.")
        st.stop()
    return page, period, an.calculate_returns(data), tickers


#on présente les très petites p-values sous forme de seuil
def format_p_value(value):
    if pd.isna(value):
        return "—"
    if value < 0.0001:
        return "< 0,0001"
    return f"{value:.4f}".replace(".", ",")


#on adapte l'affichage sur une copie et on conserve les données brutes pour les exports
def table(frame, name, percentages=()):
    #on identifie les fichiers téléchargés à partir de la démonstration
    if os.getenv("MARKETLENS_SOURCE") == "demo":
        name = "simulation_" + name
    view = frame.copy()
    for col in percentages:
        view[col] = view[col] * 100
    #on traduit les titres à l'écran et on conserve les noms des colonnes dans le CSV
    labels = {
        "ticker": "Symbole", "asset_name": "Actif", "country": "Pays", "trade_date": "Date",
        "close_price": "Clôture", "daily_return": "Variation", "volume": "Volume",
        "cumulative_return": "Performance", "base_100": "Base 100", "cagr": "CAGR",
        "daily_volatility": "Vol. journalière", "annualized_volatility": "Vol. annualisée",
        "volatility_short": f"Vol. {SHORT_WINDOW} j", "volatility_long": f"Vol. {LONG_WINDOW} j",
        "alpha": "Alpha", "beta": "Bêta", "rolling_beta": "Bêta glissant",
        "beta_difference": "Écart de bêta", "r_squared": "R²", "adjusted_r_squared": "R² ajusté",
        "max_drawdown": "Baisse maximale", "current_drawdown": "Baisse actuelle",
        "sharpe_ratio": "Sharpe", "sortino_ratio": "Sortino", "peak_date": "Sommet",
        "trough_date": "Creux", "recovery_date": "Récupération", "drawdown_duration": "Baisse (jours)",
        "recovery_duration": "Reprise (jours)", "observations": "Observations", "exceptions": "Dépassements",
        "exception_rate": "Taux observé", "expected_rate": "Taux attendu", "method": "Méthode",
        "level": "Confiance (%)", "loss": "Perte", "var": "VaR", "exception": "Dépassement",
        "kupiec_p": "p · Kupiec", "independence_p": "p · Christoffersen",
        "coverage_rejected": "Couverture rejetée", "independence_rejected": "Indépendance rejetée",
        "normality_rejected": "Normalité rejetée", "jb_p_value": "p · Jarque-Bera",
        "jb_stat": "Statistique JB", "correlation": "Corrélation", "last_date": "Dernière date",
        "heteroscedasticity": "Hétéroscédasticité", "autocorrelation": "Autocorrélation",
        "residual_std": "Écart-type des résidus", "unexplained_variance": "Part non expliquée",
        "expected_exceptions": "Dépassements attendus"
    }
    for level in CONFIDENCE_LEVELS:
        labels[f"historical_var_{level}"] = f"VaR historique {level} %"
        labels[f"parametric_var_{level}"] = f"VaR paramétrique {level} %"
        labels[f"expected_shortfall_{level}"] = f"ES historique {level} %"
    formats = {col: labels.get(col, col.replace("_", " ")) for col in view}
    for col in percentages:
        formats[col] = st.column_config.NumberColumn(formats[col], format="%.2f %%")

    #on évite les longues séries de zéros pour les p-values très faibles
    p_values = {
        "alpha_p_value": "P-value de l’alpha",
        "beta_p_value": "P-value du bêta",
        "jb_p_value": "P-value de Jarque-Bera"
    }
    for col, label in p_values.items():
        if col in view:
            view[col] = view[col].map(format_p_value)
            formats[col] = st.column_config.TextColumn(label)

    #on affiche les dates sans l'heure
    for col in ("trade_date", "first_date", "last_date", "peak_date", "trough_date", "recovery_date"):
        if col in view:
            view[col] = pd.to_datetime(view[col])
            formats[col] = st.column_config.DatetimeColumn(
                labels.get(col, col), format="DD/MM/YYYY"
            )

    st.dataframe(view, hide_index=True, width="stretch", column_config=formats)
    st.download_button("Exporter en CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"marketlens_{name}.csv", mime="text/csv", key=name)


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value, border=True)


def chart(fig, title, percent=False, height=410):
    st.subheader(title, anchor=False)
    fig.update_layout(height=height, margin=dict(l=12, r=16, t=18, b=10),
                      legend=dict(orientation="h", y=-0.16, x=0),
                      hovermode="x unified", separators=", ")
    if percent:
        fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": False})


#on distingue le benchmark des banques avec une ligne en pointillés
def series_chart(data, column, title, percent=True):
    fig = go.Figure()
    for ticker, group in data.groupby("ticker"):
        fig.add_scatter(x=group["trade_date"], y=group[column], name=NAMES[ticker],
                        mode="lines", line=dict(color=COLORS[ticker], width=2,
                        dash="dash" if ticker == BENCHMARK else "solid"))
    chart(fig, title, percent)


#Vue d'ensemble du marché

def overview(data, tickers):
    last = data.groupby("ticker").tail(1).set_index("ticker").loc[tickers].reset_index()
    index = last[last["ticker"] == BENCHMARK].iloc[0]
    metrics([("Banques", len(tickers) - 1), ("Cotations", f"{len(data):,}".replace(",", " ")),
             ("EURO STOXX 50 · points", f"{index.close_price:,.2f}"),
             ("Indice · dernière séance", f"{index.daily_return:+.2%}")])

    #on conserve le sélecteur sans afficher son libellé
    chosen = st.selectbox("Actif", tickers, format_func=NAMES.get, label_visibility="collapsed")
    stock = data[data["ticker"] == chosen]
    fig = go.Figure(go.Scatter(x=stock["trade_date"], y=stock["close_price"],
                    mode="lines", line=dict(color=COLORS[chosen], width=2), name=NAMES[chosen]))
    fig.update_yaxes(rangemode="normal")
    unit = "points" if chosen == BENCHMARK else "EUR"
    chart(fig, f"{NAMES[chosen]} · clôture en {unit}")
    st.subheader("Dernière cotation disponible par actif", anchor=False)
    st.caption("La variation est calculée sur les clôtures ajustées. Les dates peuvent différer.")
    table(last[["asset_name", "ticker", "country", "trade_date", "close_price",
                "daily_return", "volume"]], "cotations", ["daily_return"])


#Performances historiques

def performance(data, tickers):
    #on utilise les mêmes dates de départ et de fin pour comparer les performances
    common = data.groupby("trade_date")["ticker"].nunique()
    dates = common[common == len(tickers)].index
    if len(dates) < 2:
        st.info("Sélectionne une période comportant deux dates de cotation communes.")
        return
    selected = data[data["trade_date"].between(dates.min(), dates.max())]
    prices = an.calculate_base_100(an.calculate_cumulative_returns(selected))
    summary = an.calculate_performance_summary(prices).sort_values("cumulative_return", ascending=False)
    series_chart(prices, "base_100", "Performance comparée en base 100", False)
    st.subheader("Classement sur la période", anchor=False)
    cols = ["asset_name", "cumulative_return", "base_100"]
    pct = ["cumulative_return"]
    if summary["years"].min() >= 1:
        cols.append("cagr")
        pct.append("cagr")
    else:
        st.caption("Le CAGR est masqué pour les périodes inférieures à un an.")
    table(summary[cols], "performances", pct)


#Volatilité historique et glissante

def volatility(data):
    summary = an.calculate_volatility(data).sort_values("annualized_volatility", ascending=False)
    rolling = an.calculate_rolling_volatility(data)
    window = st.radio("Fenêtre en séances", [SHORT_WINDOW, LONG_WINDOW], horizontal=True)
    col = "volatility_short" if window == SHORT_WINDOW else "volatility_long"
    if rolling[col].isna().all():
        st.info(f"Il faut {window + 1} cotations pour calculer la première volatilité glissante.")
    else:
        series_chart(rolling, col, f"Volatilité annualisée sur {window} rendements")
    latest = rolling.groupby("ticker").tail(1)
    summary = summary.merge(latest[["ticker", "trade_date", "volatility_short", "volatility_long"]], on="ticker")
    st.caption(f"Annualisation sur {TRADING_DAYS} séances · fenêtres de {SHORT_WINDOW} et {LONG_WINDOW} rendements.")
    table(summary, "volatilite", ["daily_volatility", "annualized_volatility", "volatility_short", "volatility_long"])


#Matrice de corrélation des rendements

#on aligne les neuf actifs avant de filtrer les banques affichées
def common_returns(period):
    returns = an.prepare_aligned_returns(period)
    if not set(NAMES).issubset(returns.columns):
        return returns.iloc[:0]
    return returns


def correlations(period, tickers):
    #on utilise les mêmes dates que pour les régressions et le reporting
    aligned = common_returns(period)
    if not aligned.empty:
        aligned = aligned[tickers]
    if len(aligned) < 3 or (aligned.std() == 0).any():
        st.info("Les rendements communs sont insuffisants ou constants. Élargis la période.")
        return
    corr = an.calculate_correlation_matrix(aligned)
    st.subheader("Matrice des coefficients de Pearson", anchor=False)
    fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=tickers, y=tickers,
                    zmin=-1, zmax=1, colorscale=["#D55E46", "#F5F7FB", "#13766E"],
                    texttemplate="%{z:.2f}", hovertemplate="%{x} × %{y} · %{z:.4f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest", height=510, margin=dict(t=10, b=10, l=0, r=0))
    st.plotly_chart(fig, width="stretch")
    benchmark = corr[BENCHMARK].drop(BENCHMARK).sort_values(ascending=False)
    st.subheader("Corrélation avec l’EURO STOXX 50", anchor=False)
    table(benchmark.rename("correlation").reset_index(), "correlations")
    with st.expander("Matrice de covariance journalière"):
        table(an.calculate_covariance_matrix(aligned).reset_index(), "covariance")


#Modélisation économétrique

@st.cache_data(max_entries=8, show_spinner="Estimation des modèles de marché…")
def fit_models(aligned):
    X, Y = model.prepare_model_data(aligned)
    coefficients = model.calculate_ols_coefficients(X, Y)
    models, _ = model.calculate_market_models(X, Y)
    r_squared = model.calculate_r_squared(models, X, Y)
    _, residuals = model.analyze_residuals(models)
    tests = model.calculate_statistical_tests(model.calculate_hac_models(models))
    rolling = model.calculate_rolling_beta(X, Y)
    summary = model.calculate_model_summary(coefficients, r_squared, tests, residuals, rolling)
    return summary, rolling


def modeling(period, tickers):
    #on conserve le même échantillon que dans modeling.py pour les huit régressions
    aligned = common_returns(period)
    if len(aligned) < LONG_WINDOW or not set(NAMES).issubset(aligned.columns):
        st.info(f"Élargis la période pour obtenir {LONG_WINDOW} rendements communs aux neuf actifs.")
        return
    summary, rolling = fit_models(aligned)
    summary = summary[summary["ticker"].isin(tickers)]
    st.caption("Régression linéaire par les moindres carrés ordinaires (OLS) · Erreurs standards HAC de Newey-West")
    ticker = st.selectbox("Banque", tickers[:-1], format_func=NAMES.get)
    row = summary.set_index("ticker").loc[ticker]
    metrics([("Alpha journalier", f"{row.alpha:+.3%}"), ("Bêta historique", f"{row.beta:.3f}"),
             ("Bêta glissant", f"{row.rolling_beta:.3f}"), ("R²", f"{row.r_squared:.1%}")])
    fig = go.Figure(go.Scatter(x=rolling.index, y=rolling[ticker], mode="lines",
                    name=NAMES[ticker], line_color=COLORS[ticker]))
    fig.add_hline(y=row.beta, line_dash="dot", line_color="#8994AA", annotation_text="Bêta historique")
    chart(fig, f"Sensibilité au marché · {LONG_WINDOW} rendements")
    st.subheader("Comparaison des banques", anchor=False)
    table(summary[["asset_name", "alpha", "beta", "rolling_beta", "beta_difference",
                   "r_squared", "adjusted_r_squared"]], "modeles", ["alpha", "r_squared", "adjusted_r_squared"])
    with st.expander("Tests HAC, intervalles de confiance et diagnostics des résidus"):
        table(summary, "diagnostics")


#Indicateurs de risque et validation des modèles de VaR

def risk_view(data):
    prices = risk.calculate_drawdown(data)
    drawdowns = risk.calculate_max_drawdown(prices)
    summary = risk.calculate_risk_summary(prices, drawdowns)
    level = st.radio("Niveau de confiance", CONFIDENCE_LEVELS, format_func=lambda x: f"{x} %", horizontal=True)
    cols = [f"historical_var_{level}", f"parametric_var_{level}", f"expected_shortfall_{level}"]
    st.subheader("Pertes journalières estimées", anchor=False)
    table(summary[["asset_name"] + cols].sort_values(cols[0], ascending=False), "risque", cols)

    #on compare une banque à l'indice sans modifier les tableaux des autres actifs
    banks = [ticker for ticker in BANKS if ticker in prices["ticker"].values]
    chosen = st.selectbox("Banque à comparer", banks, format_func=NAMES.get, key="drawdown_bank")
    comparison = prices[prices["ticker"].isin([chosen, BENCHMARK])]
    series_chart(comparison, "drawdown", "Drawdown · Écart au plus haut atteint depuis le début de la période")
    st.caption("À −20 %, le cours ajusté se situe 20 % sous son plus haut atteint jusque-là. "
               "À 0 %, il a retrouvé ou dépassé ce niveau.")

    st.subheader("Risque et rendement ajusté du risque", anchor=False)
    #on rappelle les hypothèses définies dans config.py pour les deux ratios
    risk_free = f"{RISK_FREE_RATE:.2%}".replace(".", ",")
    target = f"{TARGET_RETURN:.2%}".replace(".", ",")
    st.caption(f"Hypothèses annuelles · Sharpe : taux sans risque de {risk_free} · Sortino : rendement cible de {target}")
    ratios = ["max_drawdown", "current_drawdown", "annualized_volatility"]
    table(summary[["asset_name"] + ratios + ["sharpe_ratio", "sortino_ratio"]], "ratios", ratios)
    with st.expander("Dates des baisses et récupérations"):
        table(drawdowns, "drawdowns", ["max_drawdown", "current_drawdown"])
    with st.expander("Normalité des rendements · Jarque-Bera"):
        table(risk.calculate_return_normality(data), "normalite")


@st.cache_data(max_entries=6, show_spinner="Calcul des prévisions et des dépassements…")
def backtest(data):
    summary, details = risk.backtest_var(data)
    tests = risk.calculate_var_tests(details)
    results = summary.merge(tests, on=["ticker", "method", "level"], validate="one_to_one")
    return results, details


def validation(data, tickers):
    #on réserve les premières observations à l'estimation des VaR
    counts = data.groupby("ticker")["daily_return"].count()
    if counts.min() < BACKTEST_WINDOW + 2:
        st.info(f"Il faut au moins {BACKTEST_WINDOW + 3} cotations par actif pour tester deux prévisions. Élargis la période.")
        return
    results, details = backtest(data[["trade_date", "ticker", "daily_return"]])
    left, middle, right = st.columns(3)
    ticker = left.selectbox("Actif", tickers, format_func=NAMES.get)
    methods = {"parametric": "Paramétrique", "historical": "Historique"}
    method = middle.selectbox("Méthode", list(methods), format_func=methods.get)
    level = right.selectbox("Confiance", sorted(CONFIDENCE_LEVELS, reverse=True), format_func=lambda x: f"{x} %")
    selected = results[(results.method == method) & (results.level == level)]
    row = selected[selected.ticker == ticker].iloc[0]
    sample = details[(details.ticker == ticker) & (details.method == method) & (details.level == level)]
    breaches = sample[sample["exception"]]
    metrics([("Prévisions", int(row.observations)), ("Dépassements", int(row.exceptions)),
             ("Fréquence observée", f"{row.exception_rate:.2%}"), ("Fréquence attendue", f"{row.expected_rate:.2%}")])
    fig = go.Figure()
    fig.add_scatter(x=sample.trade_date, y=sample.loss, mode="lines", name="Perte", line=dict(color="#99A8C2", width=1))
    fig.add_scatter(x=sample.trade_date, y=sample["var"], mode="lines", name="VaR prévue", line_color="#048979")
    fig.add_scatter(x=breaches.trade_date, y=breaches.loss, mode="markers", name="Dépassement",
                    marker=dict(color="#E4583D", size=7))
    chart(fig, f"{NAMES[ticker]} · pertes et VaR à {level} %", True)
    st.caption(f"Prévisions à une séance, calculées sur les {BACKTEST_WINDOW} rendements précédents dans la période sélectionnée.")
    st.subheader("Couverture et indépendance")
    st.caption(f"Seuil individuel de {SIGNIFICANCE_LEVEL:.0%} · True indique un rejet. Une case vide indique un test indisponible.")
    table(selected[["ticker", "observations", "exceptions", "exception_rate", "kupiec_p",
                    "coverage_rejected", "independence_p", "independence_rejected"]], "validation", ["exception_rate"])
    st.caption("Interprète les tests avec prudence lorsque les dépassements sont rares. Un non-rejet ne garantit pas la validité du modèle.")
    with st.expander("Bilan de toutes les méthodes et des deux niveaux de confiance"):
        total = results.groupby(["method", "level"]).agg(
            actifs=("ticker", "count"), rejets_couverture=("coverage_rejected", "sum"),
            rejets_independance=("independence_rejected", "sum"),
            tests_independance=("independence_rejected", "count")).reset_index()
        table(total, "bilan")
        table(results, "tests_complets", ["exception_rate", "expected_rate"])
    with st.expander("Historique des prévisions de l’actif sélectionné"):
        table(sample, "previsions", ["loss", "var"])


#Navigation et lancement du dashboard

def main():
    st.set_page_config(page_title="MarketLens · Banques européennes", page_icon="📈", layout="wide")
    try:
        prices, source, warning = load_prices(os.getenv("MARKETLENS_SOURCE", "auto"))
    except ValueError as error:
        st.error(str(error))
        return
    except Exception:
        st.error("Lecture impossible. Vérifie la source de données et le CSV local.")
        return

    #on signale la simulation sur chaque page, même quand la barre latérale est fermée
    if source == "Simulation":
        st.warning(warning)
    page, period, data, tickers = filters(prices, source, warning)
    st.title(page, anchor=False)
    try:
        if page == PAGES[0]:
            overview(data, tickers)
        elif page == PAGES[1]:
            performance(data, tickers)
        elif page == PAGES[2]:
            volatility(data)
        elif page == PAGES[3]:
            correlations(period, tickers)
        elif page == PAGES[4]:
            modeling(period, tickers)
        elif page == PAGES[5]:
            risk_view(data)
        else:
            validation(data, tickers)
    except ValueError as error:
        st.error(f"Calcul impossible sur cette sélection. {error}")


if __name__ == "__main__":
    main()
