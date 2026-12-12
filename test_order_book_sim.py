import unittest

from order_book_sim import MarketMaker, Order, OrderBook, Trade, simulate


class MatchingTests(unittest.TestCase):
    def test_incoming_sell_receives_resting_bid(self):
        book = OrderBook()
        book.submit(Order("a", "bid", 102, 5))
        self.assertEqual(book.submit(Order("b", "ask", 100, 3)), [Trade("a", "b", 102, 3)])
        self.assertEqual(book.bids[0].quantity, 2)

    def test_price_then_time_and_partial_fill(self):
        book = OrderBook()
        for name, price in [("first", 100), ("second", 100), ("cheap", 98)]:
            book.submit(Order(name, "ask", price, 3))
        trades = book.submit(Order("buyer", "bid", 101, 7))
        self.assertEqual([(t.seller, t.price, t.quantity) for t in trades],
                         [("cheap", 98, 3), ("first", 100, 3), ("second", 100, 1)])
        self.assertEqual(book.asks, [Order("second", "ask", 100, 2)])

    def test_non_crossing_then_equal_price(self):
        book = OrderBook()
        book.submit(Order("a", "bid", 99, 1))
        self.assertEqual(book.submit(Order("b", "ask", 100, 1)), [])
        self.assertEqual(book.submit(Order("c", "bid", 100, 1)), [Trade("c", "b", 100, 1)])

    def test_invalid_orders(self):
        for args in [("bid", 10, 0), ("ask", float("nan"), 1), ("other", 10, 1)]:
            with self.assertRaises(ValueError):
                Order("a", *args)

    def test_short_loses_when_price_rises(self):
        maker = MarketMaker()
        maker.update(Trade("buyer", "maker", 100, 2))
        self.assertEqual(maker.cash + maker.inventory * 101, -2)
        maker.update(Trade("maker", "seller", 101, 2))
        self.assertEqual((maker.cash, maker.inventory), (-2, 0))

    def test_original_seed_and_pricing_sensitivity(self):
        ask = simulate(rule="batch-ask")
        bid = simulate(rule="batch-bid")
        self.assertAlmostEqual(ask[-1]["mtm"], 8489.46, places=2)
        self.assertAlmostEqual(bid[-1]["mtm"], 511.75, places=2)
        self.assertEqual([x["inventory"] for x in ask], [x["inventory"] for x in bid])

    def test_reproducible_and_marked_consistently(self):
        history = simulate(seed=7, rounds=100)
        self.assertEqual(history, simulate(seed=7, rounds=100))
        for row in history:
            self.assertAlmostEqual(row["mtm"], row["cash"] + row["inventory"] * row["mid"])
            self.assertAlmostEqual(row["mid"], 100 - 0.03 * row["inventory"])


if __name__ == "__main__":
    unittest.main()
