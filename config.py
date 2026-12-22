#Ticker de nos european banking stocks
BANKS = {
    "GLE.PA": "Societe Generale",
    "BNP.PA": "BNP Paribas",
    "ACA.PA": "Credit Agricole",
    "DBK.DE": "Deutsche Bank",
    "SAN.MC": "Santander",
    "INGA.AS": "ING",
    "UCG.MI": "UniCredit",
    "ISP.MI": "Intesa Sanpaolo"
}

#Market benchmark
#on utilise l'indice EURO STOXX 50 pour étudier la sensibilité des banques aux variations du marché européen 
BENCHMARK = "^STOXX50E"

#Historical data parameters
#On prend les données historiques sur 5 ans avec un intervalle journalier 
PERIOD = "5y"
INTERVAL = "1d"

#Data quality parameters
VARIATION_THRESHOLD = 0.10 #seuil d'alerte fixé à 10% pour les variations de prix

#Financial analysis parameters
TRADING_DAYS = 252 #nombre de séances de bourse retenu pour une année
SHORT_WINDOW = 20 #fenêtre de calcul de la volatilité sur environ un mois
LONG_WINDOW = 60 #fenêtre de calcul de la volatilité sur environ trois mois

#Statistical parameters
SIGNIFICANCE_LEVEL = 0.05 #seuil de significativité retenu pour les tests statistiques
AUTOCORRELATION_LAGS = 5 #nombre de retards retenu pour le test d'autocorrélation

#Risk management parameters
CONFIDENCE_LEVELS = (95, 99) #niveaux de confiance retenus pour la VaR et l'Expected Shortfall
BACKTEST_WINDOW = 252 #nombre de rendements utilisés pour estimer la VaR lors du backtesting
RISK_FREE_RATE = 0.0 #hypothèse d'un taux sans risque annuel de 0% pour le ratio de Sharpe
TARGET_RETURN = 0.0 #rendement annuel minimum fixé à 0% pour le ratio de Sortino