import unittest
import tempfile
from statistics import NormalDist

import numpy as np
import pandas as pd

import analytics as an
import modeling as model
import risk
import reporting
from config import BANKS, BENCHMARK, CONFIDENCE_LEVELS, TRADING_DAYS, BACKTEST_WINDOW, LONG_WINDOW


#on utilise des prix simples pour retrouver les résultats à la main
class TestAnalytics(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "ticker": ["A"] * 4 + ["B"] * 4,
            "trade_date": list(pd.date_range("2025-01-01", periods=4)) * 2,
            "adjusted_close": [100, 120, 90, 135, 20, 22, 21, 23]
        })

    def test_returns(self):
        #on vérifie que le changement d'actif réinitialise le calcul
        result = an.calculate_returns(self.data.iloc[::-1])
        self.assertTrue(result.daily_return.iloc[[0, 4]].isna().all())
        np.testing.assert_allclose(result.daily_return.iloc[1:4], [.2, -.25, .5])
        self.assertAlmostEqual(result.log_return.iloc[1], np.log(1.2))

    def test_base_100(self):
        result = an.calculate_base_100(an.calculate_cumulative_returns(self.data))
        np.testing.assert_allclose(result.base_100, [100, 120, 90, 135, 100, 110, 105, 115])

    def test_volatility(self):
        result = an.calculate_volatility(an.calculate_returns(self.data)).set_index("ticker")
        self.assertAlmostEqual(result.loc["A", "annualized_volatility"], np.std([.2, -.25, .5], ddof=1) * np.sqrt(TRADING_DAYS))

    def test_missing_session(self):
        #on évite de comparer un rendement de deux séances à un rendement journalier
        result = an.prepare_aligned_returns(self.data.drop(index=5))
        self.assertEqual(result.index.tolist(), [pd.Timestamp("2025-01-04")])

    def test_drawdown(self):
        result = risk.calculate_drawdown(self.data)
        np.testing.assert_allclose(result.drawdown.iloc[:4], [0, 0, -.25, 0])


#on construit une relation linéaire dont on connaît déjà l'alpha et le bêta
class TestModel(unittest.TestCase):

    def setUp(self):
        self.X = pd.Series([.01, -.02, .03, -.01, .02], name=BENCHMARK)
        self.Y = pd.DataFrame({next(iter(BANKS)): .001 + 1.5 * self.X})

    def test_coefficients(self):
        estimated = model.calculate_ols_coefficients(self.X, self.Y).iloc[0]
        self.assertAlmostEqual(estimated.alpha, .001)
        self.assertAlmostEqual(estimated.beta, 1.5)

    def test_rolling_beta(self):
        result = model.calculate_rolling_beta(self.X, self.Y, window=3)
        self.assertTrue(result.iloc[:2].isna().all().all())
        np.testing.assert_allclose(result.iloc[2:], 1.5)

    def test_constant_market(self):
        with self.assertRaises(ValueError):
            model.calculate_ols_coefficients(self.X * 0, self.Y)


#on contrôle les pertes et les prévisions de risque
class TestRisk(unittest.TestCase):

    def test_historical_var(self):
        returns = -np.arange(1, 101) / 100
        self.assertAlmostEqual(risk.calculate_historical_var(returns, 95), .95)

    def test_expected_shortfall(self):
        #on retient la pire perte et la moitié de la deuxième sur 30 observations
        returns = np.array([-.12, -.06] + [0.] * 28)
        self.assertAlmostEqual(risk.calculate_expected_shortfall(returns, 95), .10)

    def test_parametric_var(self):
        returns = pd.Series([-.01, 0., .01])
        self.assertAlmostEqual(risk.calculate_parametric_var(returns, 99), NormalDist().inv_cdf(.99) * .01)

    def test_backtest(self):
        #on modifie la dernière perte et on vérifie que sa prévision reste identique
        data = pd.DataFrame({"ticker": "A", "trade_date": pd.date_range("2025-01-01", periods=6),
                             "daily_return": [-.01, .02, -.03, .01, .02, -.50]})
        summary, before = risk.backtest_var(data, window=4)
        data.loc[5, "daily_return"] = .50
        _, after = risk.backtest_var(data, window=4)
        self.assertEqual(len(summary), 2 * len(CONFIDENCE_LEVELS))
        self.assertTrue((summary.observations == 2).all())
        np.testing.assert_allclose(before["var"], after["var"])
        self.assertTrue(before.loc[before.trade_date == data.trade_date.max(), "exception"].all())
        self.assertFalse(after.loc[after.trade_date == data.trade_date.max(), "exception"].any())


#on teste la chaîne de calcul et la création des deux rapports dans un dossier temporaire
class TestReporting(unittest.TestCase):

    def test_reports(self):
        #on fixe la graine pour obtenir les mêmes cotations fictives à chaque lancement
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2023-01-02", periods=max(BACKTEST_WINDOW, LONG_WINDOW) + 100)
        market = rng.normal(.0002, .01, len(dates))
        frames = []
        for ticker in [*BANKS, BENCHMARK]:
            returns = market if ticker == BENCHMARK else market + rng.normal(0, .012, len(dates))
            frames.append(pd.DataFrame({"trade_date": dates, "ticker": ticker,
                                        "adjusted_close": 100 * np.cumprod(1 + returns)}))

        #on laisse les rapports personnels et la base de données intacts
        with tempfile.TemporaryDirectory() as folder:
            pdf, excel = reporting.generate_reports(pd.concat(frames, ignore_index=True),
                                                    output_dir=folder, source="Test local")
            self.assertTrue(pdf.is_file())
            self.assertTrue(excel.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
