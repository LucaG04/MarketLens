--Création de la table contenant les informations des actifs financiers

CREATE TABLE assets (

    ticker VARCHAR(20) PRIMARY KEY, --on utilise le ticker comme identifiant unique de chaque actif

    asset_name VARCHAR(100) NOT NULL, --nom de l'actif

    asset_type VARCHAR(20) NOT NULL, --type d'actif (action ou indice)

    country VARCHAR(50) NOT NULL, --pays ou zone géographique de l'actif

    currency VARCHAR(3) NOT NULL --devise de cotation

);

--Création de la table contenant les données historiques de marché

CREATE TABLE market_prices (

    ticker VARCHAR(20) NOT NULL,

    trade_date DATE NOT NULL, --date de cotation

    --on vérifie que les prix sont strictement positifs

    open_price NUMERIC(18,8) NOT NULL CHECK (open_price > 0),

    high_price NUMERIC(18,8) NOT NULL CHECK (high_price > 0),

    low_price NUMERIC(18,8) NOT NULL CHECK (low_price > 0),

    close_price NUMERIC(18,8) NOT NULL CHECK (close_price > 0),

    adjusted_close NUMERIC(18,8) NOT NULL CHECK (adjusted_close > 0),

    --on vérifie que le volume échangé est positif ou nul
    volume BIGINT NOT NULL CHECK (volume >= 0),

    --on définit une clé primaire composée du ticker et de la date pour éviter les doublons
    PRIMARY KEY (ticker, trade_date),

    --on relie chaque cotation à un actif existant dans la table assets
    FOREIGN KEY (ticker) REFERENCES assets(ticker),

    --on vérifie la cohérence des prix de marché (OHLC)
    CHECK (high_price >= low_price),
    CHECK (open_price BETWEEN low_price AND high_price),
    CHECK (close_price BETWEEN low_price AND high_price)

);