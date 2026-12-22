"""MarketLens — python3 launch.py (macOS / Linux) ou py launch.py (Windows)."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "market_prices.csv"
ENV = ROOT / ".venv-marketlens"
REQUIREMENTS = ROOT / "requirements.txt"


#1. Préparation de l'environnement Python
def prepare_environment():
    #on évite de modifier le Python du système ou le .venv du projet
    if not (3, 11) <= sys.version_info[:2] <= (3, 14):
        raise SystemExit("Utilise Python 3.11 à 3.14, de préférence Python 3.12.")
    python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("Création de l'environnement de MarketLens…", flush=True)
        venv.create(ENV, with_pip=True)
    marker = ENV / "marketlens-dependencies.txt"
    #on contrôle les deux fichiers car requirements.txt inclut les bibliothèques du dashboard
    requested = REQUIREMENTS.read_bytes() + b"\n" + (ROOT / "requirements-launch.txt").read_bytes()
    if not marker.exists() or marker.read_bytes() != requested:
        print("Installation des dépendances de MarketLens…", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)], check=True)
        marker.write_bytes(requested)
    return python


#2. Démarrage du serveur local sur le Mac du propriétaire
def start_postgres():
    from dotenv import dotenv_values
    if sys.platform != "darwin" or not (ROOT / ".env").is_file():
        return
    settings = dotenv_values(ROOT / ".env")
    host = os.getenv("DB_HOST", settings.get("DB_HOST"))
    port = os.getenv("DB_PORT", settings.get("DB_PORT"))
    name = os.getenv("DB_NAME", settings.get("DB_NAME"))
    if host not in ("localhost", "127.0.0.1", "::1") or name != "marketlens":
        return
    if not port or not port.isdecimal() or not 1 <= int(port) <= 65535:
        return

    #on démarre uniquement le cluster existant de MarketLens
    folder = Path.home() / "MarketLensPostgres"
    version = folder / "PG_VERSION"
    if not version.is_file():
        return
    major = version.read_text().strip()
    if not major.isdecimal():
        return
    control = Path("/Library/PostgreSQL") / major / "bin" / "pg_ctl"
    if not control.is_file():
        return
    command = [str(control), "-D", str(folder)]
    status = subprocess.run(command + ["status"], capture_output=True, timeout=10)
    if status.returncode == 3:
        print("Démarrage du serveur PostgreSQL local…", flush=True)
        subprocess.run(command + ["-l", str(folder / "server.log"), "-o",
                       f"-p {int(port)} -h localhost", "-w", "-t", "45", "start"],
                       check=True, timeout=55)


#3. Vérification des cotations et sélection de la source
def validate_prices(data):
    import pandas as pd
    import numpy as np
    from config import BANKS, BENCHMARK
    columns = ["asset_name", "asset_type", "country", "ticker", "trade_date",
               "open_price", "high_price", "low_price", "close_price", "adjusted_close", "volume"]
    if not set(columns).issubset(data.columns):
        raise ValueError("Le fichier doit contenir les onze colonnes de load_market_data.")
    expected = set(BANKS) | {BENCHMARK}
    data = data.loc[data.ticker.isin(expected), columns].copy()
    if set(data.ticker) != expected:
        raise ValueError("Il manque au moins un actif.")
    #on conserve le même format de date après la relecture du CSV
    data["trade_date"] = pd.to_datetime(data.trade_date, errors="raise").dt.normalize().astype("datetime64[ns]")
    if data.isna().any().any() or data.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("Cotations manquantes ou en double.")
    for col in columns[5:]:
        data[col] = pd.to_numeric(data[col], errors="raise")
        if not np.isfinite(data[col]).all():
            raise ValueError(f"Valeurs invalides dans {col}.")
    if (data[columns[5:10]] <= 0).any().any() or (data.volume < 0).any():
        raise ValueError("Cours ou volumes invalides.")
    #on applique le même contrôle des volumes au CSV et à PostgreSQL
    if (data.volume >= 2**63).any() or (data.volume % 1 != 0).any():
        raise ValueError("Le volume doit être un entier compatible avec PostgreSQL.")
    data["volume"] = data.volume.astype("int64")
    if not all(data[c].between(data.low_price, data.high_price).all() for c in ("open_price","close_price")):
        raise ValueError("Prix de marché incohérents.")
    return data.sort_values(["ticker", "trade_date"]).reset_index(drop=True)


def read_csv(path):
    import pandas as pd
    #on conserve la précision des cours lors du passage du CSV à Python
    prices = ["open_price", "high_price", "low_price", "close_price", "adjusted_close"]
    return validate_prices(pd.read_csv(path, encoding="utf-8-sig", converters={c: float for c in prices}))


#on complète les prix avec les mêmes informations que dans la table assets
def add_asset_details(data):
    from config import BANKS, BENCHMARK
    countries = {".PA": "France", ".DE": "Germany", ".MC": "Spain",
                 ".AS": "Netherlands", ".MI": "Italy"}
    names = {**BANKS, BENCHMARK: "EURO STOXX 50"}
    data = data.copy()
    data["asset_name"] = data["ticker"].map(names)
    data["asset_type"] = data["ticker"].map(lambda ticker: "Index" if ticker == BENCHMARK else "Stock")
    data["country"] = data["ticker"].map(lambda ticker: "Europe" if ticker == BENCHMARK else countries[ticker[-3:]])
    return validate_prices(data)


#on récupère les cotations sur l'ordinateur de l'utilisateur sans passer par PostgreSQL
def download_prices():
    from data_collection import download_all_data
    from data_cleaning import clean_market_data, prepare_sql_data
    from config import BACKTEST_WINDOW, LONG_WINDOW
    from analytics import prepare_aligned_returns

    print("Téléchargement des cotations depuis Yahoo Finance…", flush=True)
    raw = download_all_data()
    prices = add_asset_details(prepare_sql_data(clean_market_data(raw)))

    #on évite de conserver un téléchargement incomplet qui empêcherait les calculs
    if prices.groupby("ticker").size().min() < BACKTEST_WINDOW + 3:
        raise ValueError("Historique insuffisant pour le backtesting.")
    if len(prepare_aligned_returns(prices)) < LONG_WINDOW:
        raise ValueError("Trop peu de dates communes aux neuf actifs.")
    return prices


#on génère des séries fictives reproductibles uniquement pour la démonstration
def demo_prices():
    import numpy as np
    import pandas as pd
    from config import BANKS, BENCHMARK

    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", periods=1260)
    market = rng.normal(.0002, .011, len(dates))
    frames = []
    for ticker in [*BANKS, BENCHMARK]:
        #on simule des cours fictifs liés à un même indice de marché
        index = ticker == BENCHMARK
        returns = market if index else rng.uniform(.8, 1.5) * market + rng.normal(0, .014, len(dates))
        initial = 3500 if index else rng.uniform(10, 70)
        close = initial * np.cumprod(1 + returns)
        opening = np.r_[initial, close[:-1]]
        frames.append(pd.DataFrame({
            "ticker": ticker, "trade_date": dates, "open_price": opening,
            "high_price": np.maximum(opening, close) * 1.003,
            "low_price": np.minimum(opening, close) * .997,
            "close_price": close, "adjusted_close": close,
            "volume": rng.integers(100000, 5000000, len(dates))
        }))
    return add_asset_details(pd.concat(frames, ignore_index=True))


def read_source(mode="auto"):
    #on sépare les données fictives des cotations réelles et on ne les enregistre jamais dans le CSV
    if mode == "demo":
        return demo_prices(), "Simulation", "Démonstration · Toutes les cotations et les performances sont fictives."

    if mode == "csv":
        if not CSV.is_file():
            raise ValueError("CSV absent. Lance python3 launch.py pour initialiser les données.")
        return read_csv(CSV), "CSV local", ""

    from database import get_engine, load_market_data
    keys = ("DB_NAME", "DB_HOST", "DB_PORT", "DB_USER", "DB_PASSWORD")
    configured = (ROOT / ".env").is_file() or all(k in os.environ for k in keys)
    warning = ""
    if mode == "postgres" or (mode == "auto" and configured):
        try:
            os.environ.setdefault("PGCONNECT_TIMEOUT", "5")
            engine = get_engine()
            try:
                data = load_market_data(engine)
            finally:
                engine.dispose()
            return validate_prices(data), "PostgreSQL", ""
        except Exception as error:
            warning = f"Lecture PostgreSQL impossible ({type(error).__name__})."
            if mode == "postgres":
                raise ValueError(warning + " Vérifie le serveur, .env et les tables.") from None
    #on réutilise le CSV local pour éviter de télécharger les cotations à chaque lancement
    if mode == "auto" and CSV.is_file():
        return read_csv(CSV), "CSV local", warning

    #on ne remplace le CSV existant que sur demande explicite avec --source yahoo
    try:
        prices = download_prices()
    except Exception as error:
        raise ValueError(f"{warning} Yahoo Finance indisponible ({type(error).__name__}) : {error}") from None
    export_snapshot(prices)
    return prices, "Yahoo Finance", warning


#4. Mise à jour volontaire de la copie locale
def export_snapshot(data):
    CSV.parent.mkdir(exist_ok=True)
    #on prépare le fichier avant de remplacer l'ancien et on contrôle sa lecture
    with tempfile.TemporaryDirectory(dir=CSV.parent) as tmp:
        path = Path(tmp) / CSV.name
        data.to_csv(path, index=False, date_format="%Y-%m-%d")
        import pandas as pd
        saved = read_csv(path)
        pd.testing.assert_frame_equal(data, saved, check_dtype=False, check_exact=True)
        os.replace(path, CSV)
    print("Instantané mis à jour :", CSV)


#5. Lancement du dashboard ou du reporting
def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description="MarketLens — analyse locale des banques européennes")
    parser.add_argument("--source", choices=["auto","csv","postgres","yahoo","demo"], default="auto")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="Contrôler les données et les calculs")
    actions.add_argument("--report", action="store_true", help="Générer le rapport PDF et Excel")
    actions.add_argument("--export-csv", action="store_true", help="Remplacer le CSV à partir de PostgreSQL")
    args = parser.parse_args()
    if args.export_csv and args.source not in ("auto", "postgres"):
        parser.error("L'export nécessite PostgreSQL.")
    if args.report and args.source == "demo":
        parser.error("Les rapports nécessitent des cotations réelles.")
    if Path(sys.prefix).resolve() != ENV.resolve():
        python = prepare_environment()
        raise SystemExit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))

    mode = "postgres" if args.export_csv else args.source
    if mode in ("auto", "postgres"):
        try:
            start_postgres()
        except (OSError, subprocess.SubprocessError):
            print("Démarrage automatique impossible. Vérification de la connexion…")
    #on réserve le secours automatique au dashboard pour ne jamais valider de fausses cotations
    try:
        prices, source, warning = read_source(mode)
    except ValueError as error:
        if mode != "auto" or args.report or args.check or CSV.is_file():
            raise
        print(error, file=sys.stderr)
        mode = "demo"
        prices, source, warning = read_source(mode)
    if warning:
        print(warning)
    print(f"{source} | {len(prices)} cotations | {prices.ticker.nunique()} actifs | "
          f"{prices.trade_date.min():%d/%m/%Y} – {prices.trade_date.max():%d/%m/%Y}", flush=True)

    if args.export_csv:
        export_snapshot(prices)
    elif args.report or args.check:
        from reporting import generate_reports
        generate_reports(prices, source=source, check=args.check)
    else:
        #on ouvre le dashboard sur cet ordinateur uniquement
        #on relit le CSV déjà contrôlé pour éviter un deuxième téléchargement dans Streamlit
        os.environ["MARKETLENS_SOURCE"] = "csv" if source == "Yahoo Finance" else mode
        os.environ["STREAMLIT_SERVER_SHOW_EMAIL_PROMPT"] = "false"
        command = [sys.executable, "-m", "streamlit", "run", "dashboard.py",
                   "--server.address=127.0.0.1", "--browser.serverAddress=127.0.0.1",
                   "--server.headless=false", "--browser.gatherUsageStats=false"]
        raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"MarketLens interrompu : {error}")
