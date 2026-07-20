import random
import matplotlib.pyplot as plt

random.seed(42)

TOTAL_ROUNDS: int = 500
TRUE_VALUE: float = 105.0
KYLE_LAMBDA: float = 0.03   # cuts per-round noise from ±£5.6 to ±£3.4 std while preserving convergence
VOLATILITY: float = 1.0
EMA_DECAY: float = 0.97     # VPIN smoothing — ~23-round half-life, smoother alpha estimate
N_NOISE_TRADERS: int = 5    # 1 informed : 5 noise ≈ 17% PIN, in line with Easley et al. (1996) NYSE estimates


class OrderBook:
    """
    Central limit order book with price-time priority matching.

    Implements a simplified continuous double auction. Orders are matched when
    the best bid meets or exceeds the best ask. Execution price is set at the ask,
    consistent with the passive liquidity provider quoting and the aggressive
    trader crossing the spread.
    """

    def __init__(self) -> None:
        self.bids: list[dict] = []
        self.asks: list[dict] = []

    def add_order(self, order: dict) -> None:
        if order['type'] == 'bid':
            self.bids.append(order)
        else:
            self.asks.append(order)

    def best_bid(self) -> dict:
        return sorted(self.bids, key=lambda x: x['price'], reverse=True)[0]

    def best_ask(self) -> dict:
        return sorted(self.asks, key=lambda x: x['price'])[0]

    def match_orders(self) -> list[dict]:
        self.trades: list[dict] = []
        while self.bids and self.asks:
            bid = self.best_bid()
            ask = self.best_ask()
            if bid['price'] < ask['price']:
                break
            qty = min(ask['quantity'], bid['quantity'])
            self.trades.append({
                'price': ask['price'],
                'quantity': qty,
                'bid_id': bid['id'],
                'ask_id': ask['id'],
            })
            ask['quantity'] -= qty
            bid['quantity'] -= qty
            if ask['quantity'] == 0:
                self.asks.remove(ask)
            if bid['quantity'] == 0:
                self.bids.remove(bid)
        return self.trades


class NoiseTrader:
    """
    Uninformed trader submitting random orders around the current mid price.

    Represents liquidity-motivated or noise trading (Black 1986). Prices are
    drawn uniformly from [mid - 5, mid + 5], independent of any fundamental
    value. Provides the market maker with a profitable uninformed counterparty.
    """

    def __init__(self, id: int) -> None:
        self.id = id

    def place_order(self, book: OrderBook, mid: float) -> None:
        order = {
            'id': self.id,
            'type': random.choice(['bid', 'ask']),
            'price': random.uniform(mid - 5, mid + 5),
            'quantity': random.randint(1, 100),
        }
        book.add_order(order)


class InformedTrader:
    """
    Trader with private knowledge of the asset's fundamental value.

    Submits bids when the true value exceeds the mid (asset is cheap) and asks
    when the true value is below the mid (asset is expensive). Price is
    randomised between mid and true_value to avoid trivial detection. This
    directional order flow is the mechanism driving Kyle (1985) price impact
    and mid-price convergence toward the fundamental value.
    """

    def __init__(self, id: int, true_value: float) -> None:
        self.id = id
        self.true_value = true_value

    def place_order(self, book: OrderBook, mid: float) -> None:
        if self.true_value > mid:
            order = {
                'id': self.id,
                'type': 'bid',
                'price': random.uniform(mid, self.true_value),
                'quantity': random.randint(1, 100),
            }
        else:
            order = {
                'id': self.id,
                'type': 'ask',
                'price': random.uniform(self.true_value, mid),
                'quantity': random.randint(1, 100),
            }
        book.add_order(order)


class MarketMaker:
    """
    Strategic market maker combining Glosten-Milgrom and Avellaneda-Stoikov models.

    Spread is set using the Glosten-Milgrom (1985) adverse selection framework:
        s = 2 * alpha * value_uncertainty
    where alpha is the estimated probability a counterparty is informed, and
    value_uncertainty is the MM's prior half-range of possible fundamental values.

    Quote midpoint is the Avellaneda-Stoikov (2008) reservation price:
        r = mid - inventory * gamma * sigma^2 * T
    where gamma is risk aversion, sigma is volatility, and T is time remaining.

    Alpha is updated each round using a VPIN-inspired order flow imbalance estimator
    (Easley, de Prado & O'Hara 2012): high |buy_vol - sell_vol| / total_vol signals
    informed activity. An EMA smooths estimates across rounds.
    """

    def __init__(self, id: int, risk_aversion: float, alpha_prior: float,
                 initial_mid: float, value_uncertainty: float = 5.0) -> None:
        self.id = id
        self.risk_aversion = risk_aversion
        self.value_uncertainty = value_uncertainty  # prior half-range of possible values (= noise trader window)
        self.initial_mid = initial_mid              # starting mid, used to track how much info has been revealed

        self.inventory: int = 0
        self.pnl: float = 0.0
        self.spread: float = 0.0
        self.res_price: float = 0.0
        self.alpha: float = alpha_prior  # structural prior: 1 / (N_noise + 1)
        self.max_revealed: float = 0.0  # monotonic ratchet — info revelation is one-directional
        self._vpin_buy_acc: float = 0.0  # accumulated bid volume for current VPIN bucket
        self._vpin_sell_acc: float = 0.0  # accumulated ask volume for current VPIN bucket
        self._vpin_rounds: int = 0       # rounds elapsed in current bucket

    def quote(self, book: OrderBook, mid: float, volatility: float, time_remaining: float) -> None:
        # Ratchet: revealed info only increases — mid reversals don't re-widen uncertainty
        self.max_revealed = max(self.max_revealed, abs(mid - self.initial_mid))
        effective_uncertainty = max(1.0, self.value_uncertainty - self.max_revealed * 0.5)
        # Glosten-Milgrom spread: adverse selection cost based on alpha and remaining uncertainty
        gm_spread = 2 * self.alpha * effective_uncertainty
        self.spread = max(0.5, gm_spread)
        # Avellaneda-Stoikov reservation price: skew quotes to unwind inventory risk
        self.res_price = mid - self.inventory * self.risk_aversion * (volatility ** 2) * time_remaining
        book.add_order({
            'id': self.id,
            'type': 'bid',
            'price': self.res_price - self.spread / 2,
            'quantity': random.randint(1, 100),
        })
        book.add_order({
            'id': self.id,
            'type': 'ask',
            'price': self.res_price + self.spread / 2,
            'quantity': random.randint(1, 100),
        })

    def update(self, trade: dict) -> None:
        if trade['bid_id'] == self.id:
            self.inventory += trade['quantity']
            self.pnl -= trade['quantity'] * trade['price']
        elif trade['ask_id'] == self.id:
            self.inventory -= trade['quantity']
            self.pnl += trade['quantity'] * trade['price']

    def update_alpha(self, buy_vol: float, sell_vol: float) -> None:
        """
        VPIN alpha update using volume buckets (Easley, de Prado & O'Hara 2012).

        Accumulates submitted order volume across 10 rounds before updating. A single
        round has high binomial variance with few traders; aggregating into buckets
        lets the noise cancel and OIB converge toward the true structural alpha (~0.17).
        """
        self._vpin_buy_acc += buy_vol
        self._vpin_sell_acc += sell_vol
        self._vpin_rounds += 1
        if self._vpin_rounds >= 10:
            total = self._vpin_buy_acc + self._vpin_sell_acc
            if total > 0:
                oib = abs(self._vpin_buy_acc - self._vpin_sell_acc) / total
                self.alpha = EMA_DECAY * self.alpha + (1 - EMA_DECAY) * oib
            self._vpin_buy_acc = 0.0
            self._vpin_sell_acc = 0.0
            self._vpin_rounds = 0

    def __repr__(self) -> str:
        return (f"MarketMaker(inv={self.inventory:+d}, spread=£{self.spread:.2f}, "
                f"alpha={self.alpha:.3f}, pnl=£{self.pnl:.2f})")


# ----------------------------- SIMULATION ---------------------------------- #

history: dict = {
    'mid': [],
    'spread': [],
    'pnl': [],
    'mtm_pnl': [],
    'inventory': [],
    'trades': [],
    'alpha': [],
}

mid: float = 100.0

book = OrderBook()
noise_traders = [NoiseTrader(i) for i in range(1, N_NOISE_TRADERS + 1)]
informed = InformedTrader(id=N_NOISE_TRADERS + 1, true_value=TRUE_VALUE)
mm = MarketMaker(id=N_NOISE_TRADERS + 2, risk_aversion=0.05,
                 alpha_prior=1 / (N_NOISE_TRADERS + 1),
                 initial_mid=mid)

for round_num in range(1, TOTAL_ROUNDS + 1):
    mid_before = mid
    book.bids = []
    book.asks = []

    for trader in noise_traders:
        trader.place_order(book, mid)
    informed.place_order(book, mid)

    time_remaining = max(0.2, (TOTAL_ROUNDS - round_num) / TOTAL_ROUNDS)
    mm.quote(book, mid, VOLATILITY, time_remaining)

    # Capture submitted volumes before matching — VPIN should use all submitted orders, not just executed
    non_mm_bid_vol = sum(o['quantity'] for o in book.bids if o['id'] != mm.id)
    non_mm_ask_vol = sum(o['quantity'] for o in book.asks if o['id'] != mm.id)

    trades = book.match_orders()

    # Kyle (1985): mid adjusts by lambda * net signed order flow from non-MM traders
    buy_flow = sum(t['quantity'] for t in trades if t['bid_id'] != mm.id)
    sell_flow = sum(t['quantity'] for t in trades if t['ask_id'] != mm.id)
    mid += KYLE_LAMBDA * (buy_flow - sell_flow)
    mid_after = mid

    for trade in trades:
        mm.update(trade)
    mm.update_alpha(non_mm_bid_vol, non_mm_ask_vol)

    mtm_pnl = mm.pnl + mm.inventory * mid

    print(
        f"Round {round_num:3d} | Mid: £{mid:7.2f} | Spread: £{mm.spread:.2f} "
        f"| Inv: {mm.inventory:+5d} | MTM P&L: £{mtm_pnl:+10.2f} "
        f"| Alpha: {mm.alpha:.3f} | Trades: {len(trades)}"
    )

    history['mid'].append(mid)
    history['spread'].append(mm.spread)
    history['pnl'].append(mm.pnl)
    history['mtm_pnl'].append(mtm_pnl)
    history['inventory'].append(mm.inventory)
    history['trades'].append(len(trades))
    history['alpha'].append(mm.alpha)

print("\n=== FINAL STATE ===")
print(f"Final mid price:   £{mid:.2f}  (True value: £{TRUE_VALUE:.2f})")
print(f"MM cash P&L:       £{mm.pnl:.2f}")
print(f"MM MTM P&L:        £{mm.pnl + mm.inventory * mid:.2f}")
print(f"MM inventory:      {mm.inventory:+d} units")
print(f"MM alpha estimate: {mm.alpha:.3f}")

# -------------------------------- PLOTS ------------------------------------ #

rounds = list(range(1, TOTAL_ROUNDS + 1))

fig, axes = plt.subplots(2, 3, figsize=(18, 8))
fig.suptitle('Market Microstructure Simulation', fontsize=14, fontweight='bold')

axes[0, 0].plot(rounds, history['mid'], label='Mid Price', color='blue')
axes[0, 0].axhline(y=TRUE_VALUE, color='green', linestyle='--', label=f'True Value (£{TRUE_VALUE:.0f})')
axes[0, 0].set_title('Price Convergence')
axes[0, 0].set_xlabel('Round')
axes[0, 0].set_ylabel('Price (£)')
axes[0, 0].legend()

axes[0, 1].plot(rounds, history['spread'], color='red')
axes[0, 1].set_title('Bid-Ask Spread (Glosten-Milgrom)')
axes[0, 1].set_xlabel('Round')
axes[0, 1].set_ylabel('Spread (£)')

axes[0, 2].plot(rounds, history['trades'], color='steelblue')
axes[0, 2].set_title('Trades per Round')
axes[0, 2].set_xlabel('Round')
axes[0, 2].set_ylabel('Number of Trades')

axes[1, 0].plot(rounds, history['pnl'], color='purple', linestyle='--', label='Cash P&L')
axes[1, 0].plot(rounds, history['mtm_pnl'], color='darkviolet', label='MTM P&L')
axes[1, 0].axhline(y=0, color='black', linestyle='--', linewidth=0.8)
axes[1, 0].set_title('Market Maker P&L')
axes[1, 0].set_xlabel('Round')
axes[1, 0].set_ylabel('P&L (£)')
axes[1, 0].legend()

axes[1, 1].plot(rounds, history['inventory'], color='orange')
axes[1, 1].axhline(y=0, color='black', linestyle='--', linewidth=0.8)
axes[1, 1].set_title('Market Maker Inventory')
axes[1, 1].set_xlabel('Round')
axes[1, 1].set_ylabel('Units')

axes[1, 2].plot(rounds, history['alpha'], color='teal')
axes[1, 2].axhline(y=1 / (N_NOISE_TRADERS + 1), color='gray', linestyle='--',
                   label=f'Structural prior ({1/(N_NOISE_TRADERS+1):.2f})')
axes[1, 2].set_title("MM's Alpha Estimate (VPIN)")
axes[1, 2].set_xlabel('Round')
axes[1, 2].set_ylabel('Alpha  P[informed]')
axes[1, 2].legend()

plt.tight_layout()
plt.show()
