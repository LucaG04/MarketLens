--on insère les informations des 8 banques européennes et du benchmark
INSERT INTO assets (ticker, asset_name, asset_type, country, currency)

VALUES
    ('GLE.PA', 'Societe Generale', 'Stock', 'France', 'EUR'),
    ('BNP.PA', 'BNP Paribas', 'Stock', 'France', 'EUR'),
    ('ACA.PA', 'Credit Agricole', 'Stock', 'France', 'EUR'),
    ('DBK.DE', 'Deutsche Bank', 'Stock', 'Germany', 'EUR'),
    ('SAN.MC', 'Santander', 'Stock', 'Spain', 'EUR'),
    ('INGA.AS', 'ING', 'Stock', 'Netherlands', 'EUR'),
    ('UCG.MI', 'UniCredit', 'Stock', 'Italy', 'EUR'),
    ('ISP.MI', 'Intesa Sanpaolo', 'Stock', 'Italy', 'EUR'),
    ('^STOXX50E', 'EURO STOXX 50', 'Index', 'Europe', 'EUR')
--on évite de réinsérer un actif si son ticker existe déjà dans la table
ON CONFLICT (ticker) DO NOTHING;
