import os
from config import BANKS, BENCHMARK #on récupère les actifs attendus
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
import pandas as pd

load_dotenv() #on récupère les paramètres de connexion du fichier .env

#Fonction permettant de créer le moteur de connexion à PostgreSQL
def get_engine():

    #on récupère les informations de connexion à notre base de données
    host = os.environ["DB_HOST"]
    port = os.environ["DB_PORT"]
    database = os.environ["DB_NAME"]
    user = os.environ["DB_USER"]
    password = os.environ["DB_PASSWORD"]

    #on construit l'adresse de connexion à PostgreSQL
    url = URL.create(
        drivername="postgresql+psycopg",
        username=user,
        password=password,
        host=host,
        port=int(port),
        database=database
    )

    engine = create_engine(url) #on crée le moteur de connexion avec SQLAlchemy

    return engine

#Fonction permettant de contrôler la base et le port définis dans la configuration
def check_database(connection):

    #on compare la connexion réelle aux paramètres utilisés pour créer le moteur
    settings = connection.engine.url
    database, user, port = connection.execute(
        text("SELECT current_database(), current_user, inet_server_port()")
    ).one()

    if database != settings.database or port != settings.port:
        raise ValueError("Unexpected database or port")

    return database, user, port


#Fonction permettant de vérifier la connexion à PostgreSQL
def test_connection(engine):

    with engine.connect() as connection:

        database, user, port = check_database(connection)

        #on vérifie les symboles des actifs pour éviter de valider une liste incorrecte
        tickers = set(connection.execute(text("SELECT ticker FROM public.assets")).scalars())
        expected = set(BANKS) | {BENCHMARK}

        if tickers != expected:
            raise ValueError(f"Missing assets {expected - tickers}, unexpected assets {tickers - expected}")

        print("\nDatabase connection successful")
        print("Database :", database)
        print("User :", user)
        print("Port :", port)
        print("Number of assets :", len(tickers))


#Fonction permettant d'insérer ou de mettre à jour les données de marché dans PostgreSQL
def insert_market_data(engine, data):

    records = data.to_dict(orient="records") #on transforme notre DataFrame en une liste de dictionnaires

    if not records:
        raise ValueError("No market data to insert")

    #on prépare la requête d'insertion des données de marché
    query = text("""
        INSERT INTO public.market_prices (
            ticker,
            trade_date,
            open_price,
            high_price,
            low_price,
            close_price,
            adjusted_close,
            volume
        )

        VALUES (
            :ticker,
            :trade_date,
            :open_price,
            :high_price,
            :low_price,
            :close_price,
            :adjusted_close,
            :volume
        )

        --on actualise les prix et les volumes si la cotation existe déjà
        ON CONFLICT (ticker, trade_date)
        DO UPDATE SET
            open_price = EXCLUDED.open_price,
            high_price = EXCLUDED.high_price,
            low_price = EXCLUDED.low_price,
            close_price = EXCLUDED.close_price,
            adjusted_close = EXCLUDED.adjusted_close,
            volume = EXCLUDED.volume
    """)

    #on ouvre une transaction pour effectuer l'insertion des données
    with engine.begin() as connection:

        #on vérifie qu'on travaille sur la bonne base de données
        check_database(connection)

        connection.execute(query, records) #on exécute la requête pour l'ensemble des observations

    print("\nMarket data successfully processed")
    print("Number of processed observations :", len(records))

#Fonction permettant de récupérer les données de marché depuis PostgreSQL
def load_market_data(engine):

    #on récupère les informations des actifs et leurs cotations historiques
    query = text("""
        SELECT
            a.asset_name,
            a.asset_type,
            a.country,
            m.ticker,
            m.trade_date,
            m.open_price,
            m.high_price,
            m.low_price,
            m.close_price,
            m.adjusted_close,
            m.volume

        FROM public.market_prices m

        INNER JOIN public.assets a
            ON m.ticker = a.ticker

        ORDER BY m.ticker, m.trade_date
    """)

    with engine.connect() as connection:

        check_database(connection) #on vérifie la source avant la lecture
        data = pd.read_sql(query, connection) #on récupère le résultat de la requête SQL dans un DataFrame

    data["trade_date"] = pd.to_datetime(data["trade_date"]) #on convertit les dates au format datetime de Pandas

    return data

#on teste la connexion uniquement si on exécute directement ce fichier
if __name__ == "__main__":

    engine = get_engine()

    test_connection(engine)
