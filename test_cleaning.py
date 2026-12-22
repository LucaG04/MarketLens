import unittest
import pandas as pd

from data_cleaning import clean_market_data, prepare_sql_data


#on vérifie chaque anomalie séparément sans télécharger de cotations
class TestCleaning(unittest.TestCase):

    def setUp(self):
        #on recrée deux séances valides avant chaque test
        self.data = pd.DataFrame({
            "Date": pd.to_datetime(["2025-01-03", "2025-01-02"]),
            "Ticker": ["GLE.PA", "GLE.PA"],
            "Open": [100., 99.], "High": [104., 101.], "Low": [98., 97.],
            "Close": [102., 100.], "Adj Close": [101., 99.], "Volume": [150., 0.]
        })

    def check_invalid(self, column, value):
        #on modifie uniquement la valeur que l'on souhaite contrôler
        self.data.loc[0, column] = value
        with self.assertRaises(ValueError):
            clean_market_data(self.data)

    def test_order_and_zero_volume(self):
        result = clean_market_data(self.data)
        self.assertTrue(result.Date.is_monotonic_increasing)
        self.assertEqual(result.Volume.tolist(), [0, 150])

    def test_exact_duplicate(self):
        data = pd.concat([self.data, self.data.iloc[[0]]], ignore_index=True)
        self.assertEqual(len(clean_market_data(data)), 2)

    def test_conflicting_prices(self):
        self.check_invalid("Date", self.data.loc[1, "Date"])

    def test_missing_price(self):
        self.check_invalid("Adj Close", float("nan"))

    def test_negative_price(self):
        self.check_invalid("Adj Close", -1)

    def test_infinite_price(self):
        self.check_invalid("Adj Close", float("inf"))

    def test_invalid_open(self):
        self.check_invalid("Open", 105)

    def test_invalid_close(self):
        self.check_invalid("Close", 95)

    def test_negative_volume(self):
        self.check_invalid("Volume", -1)

    def test_fractional_volume(self):
        self.check_invalid("Volume", 10.25)

    def test_infinite_volume(self):
        self.check_invalid("Volume", float("inf"))

    def test_volume_overflow(self):
        self.check_invalid("Volume", float(2**63))

    def test_sql_columns(self):
        #on vérifie les noms de colonnes et le format des dates attendus par PostgreSQL
        result = prepare_sql_data(clean_market_data(self.data))
        self.assertEqual(set(result), {"trade_date", "ticker", "open_price", "high_price",
                                       "low_price", "close_price", "adjusted_close", "volume"})
        self.assertEqual(result.trade_date.iloc[0].isoformat(), "2025-01-02")


if __name__ == "__main__":
    unittest.main(verbosity=2)
