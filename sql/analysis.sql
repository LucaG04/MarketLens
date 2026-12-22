--on vérifie le nombre total de cotations enregistrées dans la base
SELECT COUNT(*) AS total_observations
FROM market_prices;

--on vérifie le nombre d'observations et la période disponible pour chaque actif
SELECT
    ticker,
    COUNT(*) AS number_of_observations,
    MIN(trade_date) AS first_date,
    MAX(trade_date) AS last_date

FROM market_prices

GROUP BY ticker

ORDER BY number_of_observations DESC;

--on vérifie qu'il n'existe pas plusieurs cotations pour un même actif à une même date
SELECT
    ticker,
    trade_date,
    COUNT(*) AS number_of_duplicates

FROM market_prices

GROUP BY ticker, trade_date

HAVING COUNT(*) > 1;

--on récupère les informations des actifs avec leurs dernières cotations disponibles
SELECT
    a.asset_name,
    a.country,
    a.asset_type,
    m.ticker,
    m.trade_date,
    m.close_price,
    m.volume

FROM market_prices m

INNER JOIN assets a
    ON m.ticker = a.ticker

WHERE m.trade_date = (
    SELECT MAX(trade_date)
    FROM market_prices
    WHERE ticker = m.ticker
)

ORDER BY a.asset_name;