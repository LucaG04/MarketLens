"""MarketLens 
python reporting.py                 Génère et vérifie le PDF et le classeur
python reporting.py --check         Vérifie les données et les calculs sans écrire
python reporting.py --refresh       Lance main.py avant de lire PostgreSQL
python reporting.py --csv data.csv  Utilise un export joint de load_market_data
"""
import argparse
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from pypdf import PdfReader
import xlsxwriter

import analytics as an
import modeling as model
import risk
from database import get_engine, load_market_data
from config import (BANKS, BENCHMARK, CONFIDENCE_LEVELS, SHORT_WINDOW, LONG_WINDOW,
                    BACKTEST_WINDOW, TRADING_DAYS, AUTOCORRELATION_LAGS,
                    RISK_FREE_RATE, TARGET_RETURN, SIGNIFICANCE_LEVEL)

ROOT = Path(__file__).resolve().parent
TICKERS = [*BANKS, BENCHMARK]
NAMES = {**BANKS, BENCHMARK: "EURO STOXX 50"}
INK, TEAL, RED, GREY = "#122C46", "#00776F", "#B53F31", "#48647B"
COLORS = dict(zip(TICKERS, ["#235DCF", "#008577", "#C64F36", "#805AD5",
                            "#AB7000", "#0284AD", "#BE427F", "#658A28", INK]))


#Récupération et contrôle des données

def read_prices(csv=None):
    if csv:
        return pd.read_csv(csv, encoding="utf-8-sig")

    engine = get_engine()
    try:
        return load_market_data(engine)
    finally:
        if hasattr(engine, "dispose"):
            engine.dispose()


def prepare_data(prices):
    #on conserve uniquement les actifs du projet
    required = {"ticker", "trade_date", "adjusted_close"}
    missing = required - set(prices)
    if missing:
        raise ValueError(f"Colonnes absentes : {sorted(missing)}")
    data = prices.loc[prices.ticker.isin(TICKERS)].copy()
    if set(data.ticker) != set(TICKERS):
        raise ValueError(f"Actifs absents : {sorted(set(TICKERS) - set(data.ticker))}")
    data["trade_date"] = pd.to_datetime(data.trade_date, errors="raise").dt.tz_localize(None).dt.normalize()
    data["adjusted_close"] = pd.to_numeric(data.adjusted_close, errors="raise").astype(float)
    if data.trade_date.isna().any() or data.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("Dates manquantes ou cotations en double.")
    if not np.isfinite(data.adjusted_close).all() or (data.adjusted_close <= 0).any():
        raise ValueError("Cours ajustés non valides.")
    data["asset_name"] = data.ticker.map(NAMES)
    data["asset_type"] = np.where(data.ticker == BENCHMARK, "Index", "Stock")
    data = data.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    counts = data.groupby("ticker").size()
    if counts.min() < BACKTEST_WINDOW + 3:
        raise ValueError(f"Il faut au moins {BACKTEST_WINDOW + 3} cotations par actif.")
    return data


#Calcul des indicateurs à partir des fonctions du projet

def build_report(prices, source):
    confidence_groups() #on vérifie les niveaux avant de calculer les risques
    data = prepare_data(prices)
    #on utilise les mêmes bornes pour comparer les performances, comme dans le dashboard
    common = data.groupby("trade_date").ticker.nunique()
    dates = common[common == len(TICKERS)].index
    if len(dates) < 2:
        raise ValueError("Aucune période commune pour comparer les actifs.")
    first, last = dates.min(), dates.max()
    perf = data[data.trade_date.between(first, last)]
    perf = an.calculate_base_100(an.calculate_cumulative_returns(perf))
    performance = an.calculate_performance_summary(perf).sort_values("cagr", ascending=False)

    #on utilise les historiques individuels pour mesurer les risques et tester la VaR
    history, risks, backtests, details = risk.run_risk_analysis(data)
    history = an.calculate_rolling_volatility(history)
    recent = history.groupby("ticker").tail(1)[["ticker", "volatility_short", "volatility_long"]]
    volatility = an.calculate_volatility(history).merge(recent, on="ticker", validate="one_to_one")
    tests = risk.calculate_var_tests(details)
    checks = backtests.merge(tests, on=["ticker", "method", "level"], validate="one_to_one")
    normality = risk.calculate_return_normality(history)

    #on aligne les rendements des neuf actifs avant les calculs multivariés
    aligned = an.prepare_aligned_returns(data)[TICKERS]
    if len(aligned) < LONG_WINDOW or (aligned.std() == 0).any():
        raise ValueError("Rendements communs insuffisants ou constants.")
    corr = an.calculate_correlation_matrix(aligned)
    covariance = an.calculate_covariance_matrix(aligned)
    pairs = an.calculate_bank_correlations(corr)
    X, Y = model.prepare_model_data(aligned)
    models, _ = model.calculate_market_models(X, Y)
    coefficients = model.calculate_ols_coefficients(X, Y)
    determination = model.calculate_r_squared(models, X, Y)
    _, residuals = model.analyze_residuals(models)
    hac = model.calculate_statistical_tests(model.calculate_hac_models(models))
    rolling = model.calculate_rolling_beta(X, Y)
    models_summary = model.calculate_model_summary(coefficients, determination, hac, residuals, rolling)

    #on vérifie les résultats avant de créer les fichiers
    expected = len(TICKERS) * 2 * len(CONFIDENCE_LEVELS)
    if len(checks) != expected or len(models_summary) != len(BANKS):
        raise ValueError("Résultats de modélisation ou de backtesting incomplets.")
    if not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1):
        raise ValueError("Matrice de corrélation incohérente.")
    if not np.allclose(performance.base_100, 100 * (1 + performance.cumulative_return)):
        raise ValueError("Performances et base 100 incohérentes.")
    if checks.observations.sum() != len(details) or checks.exceptions.sum() != details.exception.sum():
        raise ValueError("Nombre de prévisions ou de dépassements incohérent.")
    for level in CONFIDENCE_LEVELS:
        if (risks[f"expected_shortfall_{level}"] + 1e-12 < risks[f"historical_var_{level}"]).any():
            raise ValueError("Expected Shortfall inférieur à la VaR historique.")

    #on prépare les tableaux communs au PDF et au fichier Excel
    summary = performance.merge(risks[["ticker", "annualized_volatility", "max_drawdown",
                                       "sharpe_ratio", "sortino_ratio"]], on="ticker", validate="one_to_one")
    summary = summary[["asset_name", "ticker", "cumulative_return", "cagr", "annualized_volatility",
                       "max_drawdown", "sharpe_ratio", "sortino_ratio"]]
    params = {
        "Source": source, "Première cotation": data.trade_date.min().date().isoformat(),
        "Dernière cotation": data.trade_date.max().date().isoformat(),
        "Début commun": first.date().isoformat(), "Fin commune": last.date().isoformat(),
        "Cotations": len(data), "Rendements communs": len(aligned), "Indice": BENCHMARK + " · EURO STOXX 50",
        "Séances par an": TRADING_DAYS, "Fenêtre courte": SHORT_WINDOW, "Fenêtre longue": LONG_WINDOW,
        "Fenêtre de VaR": BACKTEST_WINDOW, "Retards HAC": AUTOCORRELATION_LAGS,
        "Taux sans risque annuel": pct(RISK_FREE_RATE), "Cible annuelle": pct(TARGET_RETURN),
        "Seuil des tests": pct(SIGNIFICANCE_LEVEL), "Niveaux de VaR": str(CONFIDENCE_LEVELS),
        "Unités": "Rendements et risques en décimal dans les données, affichés en pourcentage.",
        "Périmètre": "Performance sur bornes communes. Risque sur chaque historique disponible.",
        "Comparabilité": "Les actions ajustées et l’indice de prix peuvent traiter les dividendes différemment.",
        "Valeurs vides": "Fenêtre insuffisante, ratio indéfini, test indisponible ou sommet non retrouvé.",
        "Tests": "Un rejet vaut TRUE. Les tests sont individuels, sans correction multiple."
    }
    return {
        "Synthèse": summary, "Paramètres": pd.DataFrame(params.items(), columns=["Paramètre", "Valeur"]),
        "Performance": performance, "Volatilité": volatility, "Risques": risks, "Modèles": models_summary,
        "Tests HAC": hac, "Résidus": residuals, "Normalité": normality,
        "Corrélations": corr.reset_index(), "Covariances": covariance.reset_index(), "Paires": pairs,
        "Backtesting": checks, "Base 100": perf.pivot(index="trade_date", columns="ticker", values="base_100")[TICKERS].reset_index(),
        "Bêtas glissants": rolling.rename_axis("trade_date").reset_index(),
        "Rendements communs": aligned.reset_index(), "Historique": history, "Prévisions": details
    }


#Mise en page du rapport PDF

def pct(x):
    return f"{x:.2%}".replace(".", ",") if pd.notna(x) else "—"


def num(x):
    return f"{x:.2f}".replace(".", ",") if pd.notna(x) else "—"


def prob(x):
    if pd.isna(x):
        return "n.d."
    return "< 0,0001" if x < .0001 else f"{x:.4f}".replace(".", ",")


#on limite chaque tableau à deux niveaux pour conserver la lisibilité du PDF
def confidence_groups():
    levels = sorted(CONFIDENCE_LEVELS)
    if not levels or len(set(levels)) != len(levels) or not all(0 < level < 100 for level in levels):
        raise ValueError("Les niveaux de confiance doivent être distincts et compris entre 0 et 100 exclus.")
    return [levels[i:i + 2] for i in range(0, len(levels), 2)]


def page_count():
    #on conserve les trois premières pages puis deux pages par groupe de niveaux
    return 3 + 2 * len(confidence_groups())


def page(number, title, source, period):
    fig = Figure(figsize=(11.69, 8.27), facecolor="white")
    fig.text(.055, .947, "rapport pdf MARKETLENS", color=TEAL, weight="bold", size=10)
    fig.text(.945, .947, period, ha="right", color=GREY, size=10)
    fig.text(.055, .871, title, color=INK, size=24, weight="bold")
    fig.text(.945, .032, f"{number:02d}   /   {page_count():02d}", ha="right", color=TEAL, weight="bold", size=9)
    return fig


def grid(fig, box, headers, rows, widths=None, size=9):
    #on ajuste les tableaux à la place disponible sur chaque page
    ax = fig.add_axes(box)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, colWidths=widths, loc="center",
                     cellLoc="right", colLoc="right", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(size)
    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor(INK if r == 0 else ("#EAF2F6" if r % 2 else "#F7FAFC"))
        cell.set_text_props(color="white" if r == 0 else INK,
                            weight="bold" if r == 0 or c == 0 else "normal",
                            ha="left" if c == 0 else "right")


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GREY, labelsize=8, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE6ED", linewidth=.7)


def note(fig, text, y=.09):
    fig.text(.055, y, text, color=GREY, size=9, linespacing=1.5)


def export_pdf(tables, path):
    summary = tables["Synthèse"]
    banks = summary[summary.ticker != BENCHMARK]
    prices = tables["Base 100"]
    source = tables["Paramètres"].iloc[0, 1]
    dates = tables["Historique"].trade_date
    period = f"{dates.min():%d/%m/%Y}   —   {dates.max():%d/%m/%Y}"
    with PdfPages(path, metadata={"Title": "MarketLens | Rapport de marché", "Author": "MarketLens"}) as pdf:
        #page 1 : comparaison des performances
        fig = page(1, "Performance des banques européennes", source, period)
        leader = banks.iloc[0]
        note(fig, f"Meilleure performance bancaire sur la période commune : {leader.asset_name} ({pct(leader.cumulative_return)}).", .816)
        ax = fig.add_axes([.09, .505, .85, .247])
        style(ax)
        for ticker in TICKERS:
            ax.plot(prices.trade_date, prices[ticker], label=ticker, color=COLORS[ticker],
                    lw=1.2, ls="--" if ticker == BENCHMARK else "-")
        ax.set_title("Performance comparée en base 100", loc="left", color=INK, size=11, weight="bold")
        ax.legend(ncol=9, loc="upper center", bbox_to_anchor=(.5, -.155), fontsize=7.6, frameon=False, columnspacing=1.0)
        rows = [[r.asset_name, pct(r.cumulative_return), pct(r.cagr), pct(r.annualized_volatility),
                 pct(r.max_drawdown), num(r.sharpe_ratio), num(r.sortino_ratio)] for r in summary.itertuples()]
        grid(fig, [.055,.125,.89,.28], ["Actif","Performance","CAGR","Vol. annuelle","Drawdown max.","Sharpe","Sortino"],
             rows, [.215,.15,.115,.145,.16,.105,.11])
        note(fig, f"Performance du {prices.trade_date.min():%d/%m/%Y} au {prices.trade_date.max():%d/%m/%Y} sur cours ajustés. Risques calculés sur chaque historique disponible.\nLes actions ajustées et l’indice de prix peuvent traiter les dividendes différemment.", .067)
        pdf.savefig(fig)

        #page 2 : analyse des dépendances
        fig = page(2, "Corrélations et volatilité", source, period)
        pair = tables["Paires"].iloc[0]
        note(fig, f"Corrélation bancaire la plus élevée : {NAMES[pair.ticker_1]} et {NAMES[pair.ticker_2]} ({num(pair.correlation)}).", .81)
        corr = tables["Corrélations"].set_index("ticker")
        ax = fig.add_axes([.13,.205,.425,.55])
        palette = LinearSegmentedColormap.from_list("market", [RED, "#EFF5F8", TEAL])
        ax.imshow(corr.values, cmap=palette, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
        ax.set_yticks(range(len(corr)), corr.index)
        ax.tick_params(length=0, labelsize=8)
        ax.spines[:].set_visible(False)
        for i, j in np.ndindex(corr.shape):
            value = corr.iat[i,j]
            ax.text(j,i,num(value), ha="center", va="center", fontsize=8, color="white" if abs(value)>.64 else INK)
        vol = tables["Volatilité"].sort_values("annualized_volatility", ascending=False)
        fig.text(.6,.738,"Volatilité annualisée", color=INK, weight="bold", size=12)
        grid(fig,[.6,.245,.35,.455],["Actif","Historique",f"{SHORT_WINDOW} j",f"{LONG_WINDOW} j"],
             [[r.ticker,pct(r.annualized_volatility),pct(r.volatility_short),pct(r.volatility_long)] for r in vol.itertuples()],
             [.29,.26,.225,.225],8.3)
        note(fig, f"Corrélations de Pearson sur {len(tables['Rendements communs'])} rendements communs. Les deux dernières colonnes utilisent les dernières fenêtres complètes.\nLes volatilités sont annualisées sur {TRADING_DAYS} séances.", .075)
        pdf.savefig(fig)

        #page 3 : estimation des sensibilités au marché
        fig = page(3, "Sensibilité à l’EURO STOXX 50", source, period)
        m = tables["Modèles"]
        note(fig, f"Régressions linéaires OLS avec constante. Intervalles de confiance à {1-SIGNIFICANCE_LEVEL:.0%} et erreurs standards HAC de Newey-West ({AUTOCORRELATION_LAGS} retards).", .81)
        ax = fig.add_axes([.145,.5,.775,.245])
        style(ax)
        y = np.arange(len(m))
        ax.axvline(1, ls="--", color=GREY, lw=1)
        ax.errorbar(m.beta, y, xerr=[m.beta-m.beta_lower,m.beta_upper-m.beta], fmt="o", ms=5, capsize=3, color=TEAL, label="Bêta historique et intervalle HAC")
        ax.scatter(m.rolling_beta,y,marker="D",s=23,color=RED,label=f"Bêta glissant sur {LONG_WINDOW} rendements")
        ax.set_yticks(y,m.ticker)
        ax.invert_yaxis()
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.15),ncol=2,frameon=False,fontsize=9)
        grid(fig,[.055,.128,.89,.27],["Banque","Alpha / jour","p de l’alpha","Bêta","p du bêta","Bêta glissant","R²"],
             [[r.asset_name,pct(r.alpha),prob(r.alpha_p_value),num(r.beta),prob(r.beta_p_value),num(r.rolling_beta),pct(r.r_squared)] for r in m.itertuples()],
             [.215,.14,.14,.1,.135,.15,.12])
        note(fig, f"Dernière observation commune : {m.last_date.iloc[0]:%d/%m/%Y}. Les p-values testent séparément l’égalité à zéro de chaque coefficient.", .075)
        pdf.savefig(fig)

        #on adapte les colonnes et les titres aux niveaux définis dans config.py
        risks = tables["Risques"]
        for index, levels in enumerate(confidence_groups()):
            number = 4 + 2 * index
            fig = page(number, "Risque de perte et drawdown", source, period)
            note(fig,"VaR journalière historique et gaussienne, puis Expected Shortfall historique (ES). Les pertes sont exprimées en pourcentage.",.81)
            methods = {"historical_var": "Hist.", "parametric_var": "Gauss.", "expected_shortfall": "ES"}
            cols = [f"{method}_{level}" for level in levels for method in methods]
            headers = ["Actif"] + [f"{label} {level} %" for level in levels for label in methods.values()]
            widths = [.22] + [width / len(levels) for _ in levels for width in (.26, .28, .24)]
            rows = [[r.asset_name] + [pct(r[c]) for c in cols] for _, r in risks.iterrows()]
            grid(fig, [.055,.445,.89,.316], headers, rows, widths, size=8.5)
            ax = fig.add_axes([.15,.145,.77,.218])
            style(ax)
            ranked = risks.sort_values("max_drawdown")
            x = np.arange(len(ranked))
            ax.bar(x-.18,ranked.max_drawdown,.36,color=INK,label="Baisse maximale")
            ax.bar(x+.18,ranked.current_drawdown,.36,color=TEAL,label="Baisse à la dernière cotation")
            ax.set_xticks(x,ranked.ticker)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1.0),frameon=False,fontsize=9)
            note(fig,f"Drawdown mesuré depuis le plus haut atteint jusque-là. Sharpe : taux sans risque annuel {pct(RISK_FREE_RATE)}. Sortino : cible annuelle {pct(TARGET_RETURN)}.",.068)
            pdf.savefig(fig)

            #on compare les méthodes au niveau le plus élevé du groupe
            fig = page(number + 1, "Backtesting de la VaR", source, period)
            bt = tables["Backtesting"]
            bt = bt[bt.level.isin(levels)]
            highest = max(levels)
            expected = (100 - highest) / 100
            sample = bt[(bt.level == highest) & (bt.method == "parametric")].sort_values("exception_rate", ascending=False)
            too_many = (sample.exception_rate > sample.expected_rate)
            note(fig,f"VaR gaussienne à {highest} % : {too_many.sum()} actifs sur {len(sample)} dépassent le taux attendu de {pct(expected)}. "
                 f"Le test de Kupiec rejette la couverture pour {sample.coverage_rejected.sum()} actifs.",.81)
            ax = fig.add_axes([.108,.515,.816,.224])
            style(ax)
            a = bt[(bt.level == highest) & (bt.method=="historical")].set_index("ticker").loc[sample.ticker]
            x = np.arange(len(sample))
            ax.bar(x-.18,a.exception_rate,.36,color=TEAL,label="Historique")
            ax.bar(x+.18,sample.exception_rate,.36,color=INK,label="Gaussienne")
            ax.axhline(expected,color=RED,ls="--",lw=1.5,label="Taux attendu")
            ax.set_xticks(x,sample.ticker)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.17),frameon=False,fontsize=9)
            rows=[]
            for (method,level), group in bt.groupby(["method","level"]):
                tested = group.independence_rejected.count()
                rows.append(["Historique" if method=="historical" else "Gaussienne",f"{level} %",
                             pct(group.expected_rate.iloc[0]),pct(group.exception_rate.min()),pct(group.exception_rate.max()),
                             f"{group.coverage_rejected.sum()} / {len(group)}",f"{group.independence_rejected.sum()} / {tested}" if tested else "n.d."])
            grid(fig,[.055,.218,.89,.185],["Méthode","VaR","Attendu","Min. observé","Max. observé","Rejets Kupiec","Rejets indépendance"],
                 rows,[.16,.08,.115,.145,.145,.15,.205],8.6)
            note(fig,f"Chaque prévision utilise les {BACKTEST_WINDOW} rendements précédents. Les taux minimum et maximum sont calculés entre actifs.\n"
                 f"Tests individuels au seuil de {pct(SIGNIFICANCE_LEVEL)} : fréquence (Kupiec) et indépendance des dépassements successifs (Christoffersen).\n"
                 "Les résultats sont à interpréter avec prudence si les dépassements sont rares. Un non-rejet ne garantit pas la validité du modèle.",.091)
            pdf.savefig(fig)


#Export du classeur Excel

def export_excel(tables, path):
    with xlsxwriter.Workbook(str(path), {"constant_memory": True, "strings_to_formulas": False,
                                         "strings_to_urls": False}) as book:
        title = book.add_format({"bold":True,"font_size":15,"bg_color":INK,"font_color":"white","valign":"vcenter"})
        header = book.add_format({"bold":True,"font_color":"white","bg_color":TEAL,"valign":"vcenter"})
        formats = {}
        def style_cell(kind, stripe):
            key = kind, stripe
            if key not in formats:
                options = {"font_color":INK, "bg_color":"#EEF4F8" if stripe else "white"}
                if kind:
                    options["num_format"] = kind
                formats[key] = book.add_format(options)
            return formats[key]

        #on conserve les nombres en pleine précision et on adapte le format à chaque indicateur
        def number_format(col, sheet):
            if col.endswith("_date"):
                return "dd/mm/yyyy"
            if col.endswith("_p_value") or col in ("kupiec_p","independence_p"):
                return '0.000E+00;-0.000E+00;"< 0,0001"'
            if sheet == "Covariances" and col in TICKERS:
                return "0.00000000"
            if (col.startswith(("historical_var_", "parametric_var_", "expected_shortfall_"))
                    or col in ("daily_return","log_return","cumulative_return","cagr","max_drawdown",
                               "current_drawdown","drawdown","daily_volatility","annualized_volatility",
                               "volatility_short","volatility_long","loss","var","exception_rate","expected_rate",
                               "alpha","alpha_upper","alpha_lower","r_squared","adjusted_r_squared","unexplained_variance")
                    or (sheet=="Rendements communs" and col in TICKERS)):
                return "0.00%"
            if col in ("volume","observations","exceptions","drawdown_duration","recovery_duration","level"):
                return "#,##0"
            if sheet=="Paramètres":
                return None
            return "0.0000"

        for name, frame in tables.items():
            ws = book.add_worksheet(name)
            ws.hide_gridlines(2)
            ws.set_tab_color(TEAL if name in ("Synthèse","Risques","Backtesting") else INK)
            ws.set_row(0,30)
            ws.merge_range(0,0,0,len(frame.columns)-1,f"MarketLens   /   {name}",title)
            ws.set_row(1,22)
            ws.freeze_panes(2,1)
            ws.autofilter(1,0,len(frame)+1,len(frame.columns)-1)
            ws.set_landscape()
            ws.fit_to_pages(1,0)
            ws.repeat_rows(0,1)
            kinds = []
            for j,col in enumerate(frame.columns):
                width = max(17,len(col)+5)
                if col in ("asset_name","Paramètre"):
                    width=30
                if col=="Valeur":
                    width=110
                ws.set_column(j,j,width)
                ws.write_string(1,j,col,header)
                kinds.append(number_format(col,name))
            for i, row in enumerate(frame.itertuples(index=False,name=None),start=2):
                for j, value in enumerate(row):
                    fmt=style_cell(kinds[j],i%2)
                    if pd.isna(value):
                        ws.write_blank(i,j,None,fmt)
                    elif isinstance(value,(bool,np.bool_)):
                        ws.write_boolean(i,j,bool(value),fmt)
                    elif isinstance(value,(pd.Timestamp,datetime)):
                        ws.write_datetime(i,j,value,fmt)
                    elif isinstance(value,str):
                        ws.write_string(i,j,value,fmt)
                    else:
                        ws.write_number(i,j,float(value),fmt)


#Vérification des fichiers et lancement du reporting

def verify_files(pdf, excel, tables):
    #on vérifie que toutes les pages sont lisibles et que tous les onglets ont été écrits
    reader = PdfReader(str(pdf))
    if len(reader.pages) != page_count() or any("MARKETLENS" not in p.extract_text() for p in reader.pages):
        raise ValueError("Rapport PDF incomplet.")
    with ZipFile(excel) as archive:
        if archive.testzip() is not None:
            raise ValueError("Classeur Excel endommagé.")
        for i, (name, frame) in enumerate(tables.items(),1):
            xml = archive.read(f"xl/worksheets/sheet{i}.xml")
            if xml.count(b"<row ") != len(frame)+2:
                raise ValueError(f"Onglet incomplet : {name}")


def generate_reports(prices, output_dir=None, source="PostgreSQL", check=False):
    #on calcule tous les indicateurs une seule fois pour les deux formats
    tables = build_report(prices, source)
    print("Cotations :",len(tables["Historique"]))
    print("Actifs :",len(tables["Synthèse"]))
    print("Rendements communs :",len(tables["Rendements communs"]))
    print("Modèles :",len(tables["Modèles"]))
    print("Backtests :",len(tables["Backtesting"]))
    if check:
        print("Contrôles des données et des calculs réussis.")
        return tables

    folder = Path(output_dir or ROOT/"reports").resolve()
    folder.mkdir(parents=True,exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    #on ne publie les exports qu'après validation et on conserve les anciens rapports
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        pdf = Path(temp)/f"MarketLens_{stamp}.pdf"
        excel = pdf.with_suffix(".xlsx")
        export_pdf(tables,pdf)
        export_excel(tables,excel)
        verify_files(pdf,excel,tables)
        paths = (folder/pdf.name,folder/excel.name)
        os.replace(pdf,paths[0])
        os.replace(excel,paths[1])
    print(f"PDF vérifié ({page_count()} pages) : {paths[0]}")
    print(f"Excel vérifié ({len(tables)} onglets) : {paths[1]}")
    return paths


def main():
    parser = argparse.ArgumentParser(description="MarketLens — génération du rapport PDF et Excel")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv",type=Path,help="Historique CSV avec ticker, trade_date et adjusted_close")
    source.add_argument("--refresh",action="store_true",help="Lance main.py pour actualiser PostgreSQL")
    parser.add_argument("--check",action="store_true",help="Contrôle les calculs sans produire de rapport")
    parser.add_argument("--output",type=Path,default=ROOT/"reports",help="Dossier des rapports")
    args = parser.parse_args()
    if args.check and args.refresh:
        parser.error("--check ne peut pas être combiné avec --refresh.")
    if args.refresh:
        #on attend la fin de la collecte et de l'insertion avant de relire la base
        subprocess.run([sys.executable,str(ROOT/"main.py")],cwd=ROOT,check=True)
    prices = read_prices(args.csv)
    generate_reports(prices,args.output,"CSV local" if args.csv else "PostgreSQL",args.check)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, PermissionError) as error:
        raise SystemExit(f"Rapport interrompu : {error}")
    except subprocess.CalledProcessError:
        raise SystemExit("Échec de main.py. Aucun rapport généré.")
