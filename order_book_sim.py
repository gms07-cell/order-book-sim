"""Round-based order book experiment. Run with --help for the controls."""

import argparse
import math
from dataclasses import dataclass
from random import Random
from statistics import mean

TRUE_VALUE = 105.0
INITIAL_MID = 100.0
IMPACT = 0.03
RULES = ("resting", "batch-ask", "batch-midpoint", "batch-bid")


@dataclass
class Order:
    owner: str
    side: str
    price: float
    quantity: int

    def __post_init__(self):
        if self.side not in ("bid", "ask"):
            raise ValueError("Expected bid or ask")
        if not math.isfinite(self.price) or self.price <= 0:
            raise ValueError("Price must be positive and finite")
        if type(self.quantity) is not int or self.quantity <= 0:
            raise ValueError("Quantity must be a positive integer")


@dataclass(frozen=True)
class Trade:
    buyer: str
    seller: str
    price: float
    quantity: int


class OrderBook:
    """Small enough to keep orders in arrival order and scan for the best price."""

    def __init__(self):
        self.bids = []
        self.asks = []

    def _add(self, order):
        (self.bids if order.side == "bid" else self.asks).append(order)

    def submit(self, order):
        """Match immediately at the resting order's price. Keep any remainder."""
        self._add(order)
        return self._match("batch-ask" if order.side == "bid" else "batch-bid")

    def batch(self, orders, rule):
        """Reproduce the original end-of-round matching for sensitivity checks."""
        if rule not in RULES[1:]:
            raise ValueError("Unknown batch price rule")
        for order in orders:
            self._add(order)
        return self._match(rule)

    def _match(self, rule):
        trades = []
        while self.bids and self.asks:
            # max and min return the first order in a tie, preserving FIFO.
            bid = max(self.bids, key=lambda order: order.price)
            ask = min(self.asks, key=lambda order: order.price)
            if bid.price < ask.price:
                break
            price = {"batch-ask": ask.price, "batch-bid": bid.price,
                     "batch-midpoint": (bid.price + ask.price) / 2}[rule]
            quantity = min(bid.quantity, ask.quantity)
            trades.append(Trade(bid.owner, ask.owner, price, quantity))
            bid.quantity -= quantity
            ask.quantity -= quantity
            if not bid.quantity:
                self.bids.remove(bid)
            if not ask.quantity:
                self.asks.remove(ask)
        return trades


@dataclass
class MarketMaker:
    inventory: int = 0
    cash: float = 0.0
    imbalance: float = 1 / 6
    max_move: float = 0.0
    buy_volume: int = 0
    sell_volume: int = 0

    def quote(self, mid, remaining, rng):
        self.max_move = max(self.max_move, abs(mid - INITIAL_MID))
        uncertainty = max(1.0, 5.0 - self.max_move * 0.5)
        spread = max(0.5, 2 * self.imbalance * uncertainty)
        centre = mid - self.inventory * 0.05 * remaining
        return [Order("maker", "bid", centre - spread / 2, rng.randint(1, 100)),
                Order("maker", "ask", centre + spread / 2, rng.randint(1, 100))]

    def observe(self, orders, step):
        for order in orders:
            if order.side == "bid":
                self.buy_volume += order.quantity
            else:
                self.sell_volume += order.quantity
        if step % 10 == 0:
            total = self.buy_volume + self.sell_volume
            if total:
                ratio = abs(self.buy_volume - self.sell_volume) / total
                self.imbalance = 0.97 * self.imbalance + 0.03 * ratio
            self.buy_volume = self.sell_volume = 0

    def update(self, trade):
        change = trade.quantity * ((trade.buyer == "maker") - (trade.seller == "maker"))
        self.inventory += change
        self.cash -= change * trade.price


def noise_order(name, mid, rng):
    return Order(name, rng.choice(["bid", "ask"]), rng.uniform(mid - 5, mid + 5),
                 rng.randint(1, 100))


def simulate(seed=42, rounds=500, rule="resting", informed=True):
    if rounds < 1 or rule not in RULES:
        raise ValueError("Expected positive rounds and a valid price rule")
    rng = Random(seed)
    arrival = Random(f"arrival-{seed}")
    maker = MarketMaker()
    mid = INITIAL_MID
    history = []
    for step in range(1, rounds + 1):
        book = OrderBook()
        orders = [noise_order(str(i), mid, rng) for i in range(5)]
        if informed:
            side = "bid" if TRUE_VALUE > mid else "ask"
            low, high = sorted((mid, TRUE_VALUE))
            orders.append(Order("informed", side, rng.uniform(low, high), rng.randint(1, 100)))
        else:
            orders.append(noise_order("5", mid, rng))

        quotes = maker.quote(mid, max(0.2, (rounds - step) / rounds), rng)
        spread = quotes[1].price - quotes[0].price
        # Capture submitted quantities before partial fills change them.
        maker.observe(orders, step)
        arrivals = orders + quotes
        if rule == "resting":
            arrival.shuffle(arrivals)
            trades = [trade for order in arrivals for trade in book.submit(order)]
        else:
            trades = book.batch(arrivals, rule)

        for trade in trades:
            maker.update(trade)
        # The old signed outside flow equals minus the change in maker inventory.
        mid = INITIAL_MID - IMPACT * maker.inventory
        history.append(dict(mid=mid, spread=spread, trades=len(trades), cash=maker.cash,
                            inventory=maker.inventory, imbalance=maker.imbalance,
                            mtm=maker.cash + maker.inventory * mid))
    return history


def plot(history):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    panels = [("mid", "Reference price (£)"), ("spread", "Quoted spread (£)"),
              ("trades", "Trades per round"), ("mtm", "Marked P&L (£)"),
              ("inventory", "Maker inventory"), ("imbalance", "Smoothed volume imbalance")]
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot(range(1, len(history) + 1), [row[key] for row in history])
        ax.set(title=title, xlabel="Round")
        if key == "mid":
            ax.axhline(TRUE_VALUE, color="green", linestyle="--", label="Fundamental value")
            ax.legend()
    fig.tight_layout()
    plt.show()


def compare(seeds, rounds):
    print("Rule              Mean marked P&L    Mean absolute price error")
    for rule, informed in [(r, True) for r in RULES] + [("resting", False)]:
        ends = [simulate(i, rounds, rule, informed)[-1] for i in range(seeds)]
        pnl = mean(row["mtm"] for row in ends)
        error = mean(abs(row["mid"] - TRUE_VALUE) for row in ends)
        label = rule if informed else "resting (noise)"
        print(f"{label:<18} £{pnl:>12,.2f}    £{error:>8.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--rule", choices=RULES, default="resting")
    parser.add_argument("--noise-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--compare", type=int, metavar="N", help="compare rules on seeds 0 to N-1")
    args = parser.parse_args()
    if args.rounds < 1 or (args.compare is not None and args.compare < 1):
        parser.error("rounds and seed count must be positive")
    if args.compare:
        compare(args.compare, args.rounds)
    else:
        rows = simulate(args.seed, args.rounds, args.rule, not args.noise_only)
        end = rows[-1]
        print(f"Reference £{end['mid']:.2f} | Inventory {end['inventory']:+d} | "
              f"Cash £{end['cash']:,.2f} | Marked P&L £{end['mtm']:,.2f}")
        if not args.no_plot:
            plot(rows)
