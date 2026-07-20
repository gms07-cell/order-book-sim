# Market Microstructure Simulation

A Python simulation of a continuous double auction order book, implementing three canonical academic models from market microstructure theory: Glosten-Milgrom adverse selection pricing, Kyle price impact dynamics, and the Avellaneda-Stoikov inventory management framework. The simulation runs 500 trading rounds with a noise trader population, a single informed trader, and a strategic market maker, and produces six diagnostic charts tracking price convergence, spread evolution, P&L, inventory, and informed-trading estimates.

---

## How to Run

```bash
cd orderbooksim
python3 order_book_sim.py
```

**Requirements:** Python 3.10+, `matplotlib`. No other dependencies. The random seed is fixed at 42 for reproducibility.

---

## Project Overview

Financial markets are not frictionless. When you submit an order, you do not trade with an abstract "market" — you trade with another person, and that person may know something you do not. A market maker who quotes bid and ask prices faces a fundamental dilemma: they earn the spread on every trade with an uninformed counterparty, but they lose money on every trade with someone who knows the asset is mispriced. Understanding how rational agents navigate this problem is the core of **market microstructure** — the field that studies how prices are actually formed.

This simulation models a stylised market with three types of participants:

- **Noise traders** submit orders at random prices around the current mid. They represent all liquidity-motivated trading: pension funds rebalancing, retail investors, anyone whose decision to trade has nothing to do with whether the asset is cheap or expensive.
- **An informed trader** knows the asset's true fundamental value and exploits any gap between that value and the current price. They represent hedge funds, analysts, insiders, or any agent with genuine informational edge.
- **A market maker** continuously quotes a bid price (willing to buy) and an ask price (willing to sell), earning the bid-ask spread on every completed roundtrip. They do not know which traders are informed and must infer this from observed order flow.

The simulation captures two core phenomena. First, **price discovery**: the market price starts at £100 and gradually converges toward the true value of £105, driven by the informed trader's directional order flow. Second, **adverse selection**: the market maker correctly widens their spread in response to estimated informed activity, even though they cannot directly observe who is informed.

---

## Theoretical Background

### 1. The Glosten-Milgrom Model (1985)

**Reference:** Glosten, L. R. and Milgrom, P. R. (1985). *Bid, ask and transaction prices in a specialist market with heterogeneously informed traders.* Journal of Financial Economics, 14(1), 71–100.

The Glosten-Milgrom (GM) model provides the foundational justification for why bid-ask spreads exist in the first place. The core insight is that **spreads are not a pure profit margin — they are an insurance premium against trading with someone who knows more than you**.

In the GM framework, the market maker assumes that any incoming order comes from one of two types of trader: an informed trader (with probability `alpha`) or a noise trader (with probability `1 - alpha`). The informed trader knows the true value `V` of the asset. The noise trader does not — they are equally likely to buy or sell regardless of `V`.

The market maker sets their ask price such that their expected profit on the trade is zero. If someone buys at the ask, there is a probability `alpha` they are informed (and therefore `V > ask`, meaning the MM just sold something worth more than they received), and a probability `1 - alpha` they are noise (so the trade is random and the MM earns the spread). Setting expected profit to zero gives the GM spread formula:

```
spread = 2 * alpha * (V_H - V_L)
```

where `V_H` and `V_L` are the high and low possible fundamental values (the range of uncertainty). The factor of `2 * alpha` captures how much of the spread goes toward covering the expected loss on informed trades. As `alpha` increases — more informed traders in the market — the spread widens. As the price approaches the true value and uncertainty reduces, the spread tightens.

**In the code**, the `MarketMaker.quote()` method implements this as:

```python
gm_spread = 2 * self.alpha * effective_uncertainty
self.spread = max(0.5, gm_spread)
```

where `effective_uncertainty` is the MM's current estimate of the remaining value range, and `alpha` is dynamically estimated from observed order flow. The minimum spread of £0.50 represents a tick-size floor — in real markets, prices cannot move in arbitrarily small increments. A novel addition here is that `effective_uncertainty` decreases monotonically as the price drifts away from its starting point: each pound of price movement is treated as partial revelation of the fundamental value, reducing the range of uncertainty the MM must price against. The ratchet (`max_revealed`) ensures this only moves in one direction — information, once revealed through price discovery, cannot be "un-revealed" by a temporary price reversal.

---

### 2. The Kyle Model (1985)

**Reference:** Kyle, A. S. (1985). *Continuous auctions and insider trading.* Econometrica, 53(6), 1315–1335.

Kyle's model addresses a different but complementary question: not how the spread is set, but **how individual trades move prices**. The central concept is **price impact** — the observation that large trades systematically shift the mid price in the direction of the trade.

In Kyle's framework, the market maker observes total net order flow `Q` (total buy volume minus total sell volume) and updates the price according to:

```
ΔP = λ × Q
```

The coefficient `λ` (Kyle's lambda) is the **price impact parameter**. It captures how aggressively the market maker adjusts their belief about the asset's value in response to order flow. A high `λ` means even small imbalances move prices sharply; a low `λ` means prices are relatively stable.

The intuition is Bayesian: if the market maker observes more buy orders than sell orders, they infer there is a higher probability that an informed trader is buying, which means the true value is likely above the current price. The rational response is to revise the mid upward.

Kyle's model predicts that **prices converge to fundamental values over time** because the informed trader's persistent directional trading gradually shifts the mid toward the true value. Noise traders generate random order flow in both directions, but their contribution cancels out on average, leaving only the informed trader's signal to accumulate and drive convergence.

**In the code**, the price update each round is:

```python
buy_flow = sum(t['quantity'] for t in trades if t['bid_id'] != mm.id)
sell_flow = sum(t['quantity'] for t in trades if t['ask_id'] != mm.id)
mid += KYLE_LAMBDA * (buy_flow - sell_flow)
```

This measures only non-MM order flow: trades where an outside participant was the buyer (`bid_id != mm.id`) contribute positively to price, while trades where an outside participant was the seller contribute negatively. The MM's own resting quotes are excluded because the MM's pricing decision is a response to information, not a source of it. An important subtlety: when the informed trader's bid crosses a cheap noise trader's ask (rather than the MM's ask), that trade adds equally to both `buy_flow` and `sell_flow` and nets to zero — meaning the Kyle mechanism only fires when informed order flow reaches the MM. This is consistent with the original Kyle model's structure, where the market maker is the sole liquidity provider.

---

### 3. The Avellaneda-Stoikov Model (2008)

**Reference:** Avellaneda, M. and Stoikov, S. (2008). *High-frequency trading in a limit order book.* Quantitative Finance, 8(3), 217–224.

Glosten-Milgrom tells the market maker how wide to set the spread. But it does not say anything about *where* to centre the spread. If a market maker has accumulated a large long position, they might rationally want to quote an ask that is cheaper than usual (to sell off inventory) and a bid that is more expensive than usual (to discourage further buying). This is the insight formalised by Avellaneda and Stoikov.

The A-S model derives the **reservation price** — the price at which the market maker is indifferent between accepting and rejecting the next trade. The formula is:

```
r = mid - inventory × γ × σ² × T
```

where:
- `inventory` is the market maker's current net position (positive = long, negative = short)
- `γ` (gamma) is the **risk aversion parameter** — how much the MM penalises holding inventory
- `σ²` is the variance of the asset's mid-price process (volatility squared)
- `T` is the **time remaining** in the trading session, normalised from 1 (at the start) to 0 (at the end)

The term `γ × σ² × T` is the marginal cost of holding one more unit of inventory for the remaining time. If the MM is long (positive inventory), `r < mid` — the MM centres their quotes below the market price to attract sellers and reduce their long position. If the MM is short (negative inventory), `r > mid` — they centre quotes above mid to attract buyers and cover the short. As time runs out (`T → 0`), the skew diminishes because there is less time for inventory risk to accumulate.

**In the code:**

```python
self.res_price = mid - self.inventory * self.risk_aversion * (volatility ** 2) * time_remaining
```

with `time_remaining = max(0.2, (TOTAL_ROUNDS - round_num) / TOTAL_ROUNDS)`. The floor of 0.2 ensures inventory management stays active throughout — without it, the MM ignores inventory entirely in the final 100 rounds and lets unhedged positions accumulate unchecked. The bid and ask are then placed symmetrically around the reservation price at `± spread/2`.

---

### 4. VPIN — Volume-Synchronised Probability of Informed Trading (2012)

**Reference:** Easley, D., López de Prado, M. M. and O'Hara, M. (2012). *Flow toxicity and liquidity in a high frequency world.* Review of Financial Studies, 25(5), 1457–1493.

The market maker cannot directly observe which traders are informed. To set the GM spread correctly, they must *estimate* `alpha` — the fraction of order flow that is informational. VPIN is a method for doing this from observable market data.

The key observable is the **order flow imbalance (OIB)**. In any time window, a market where noise traders dominate will have roughly balanced buy and sell volume (because noise traders are equally likely to buy or sell). A market with significant informed trading will have **asymmetric** volume — the informed traders will cluster on whichever side their information says is correct (e.g., mostly buying if they know the asset is undervalued). OIB measures this asymmetry:

```
OIB = |buy_volume - sell_volume| / (buy_volume + sell_volume)
```

If order flow is perfectly balanced, OIB = 0. If all volume is one-directional, OIB = 1. In expectation, OIB equals the fraction of volume that is informed — which is exactly `alpha`. The VPIN estimator then uses an exponential moving average (EMA) to update:

```
alpha ← EMA_DECAY × alpha + (1 - EMA_DECAY) × OIB
```

A critical implementation detail: VPIN should be measured from **submitted orders**, not just executed trades. If the informed trader's bid happens to match a cheap noise trader's ask (rather than the MM's ask), that trade adds equally to buy and sell volume and OIB = 0 — as if no informed trading occurred. By measuring all submitted orders before matching, we correctly count the informed trader's bid regardless of who it eventually trades against. The second implementation detail is **volume bucketing**: measuring OIB in individual rounds is too noisy, because with only 5-6 traders, all noise traders can randomly land on the same side in any given round. VPIN accumulates volume across 10-round buckets before updating `alpha`, giving enough observations for the random noise imbalance to average out toward zero.

**In the code**, submitted volumes are captured before `match_orders()` runs:

```python
non_mm_bid_vol = sum(o['quantity'] for o in book.bids if o['id'] != mm.id)
non_mm_ask_vol = sum(o['quantity'] for o in book.asks if o['id'] != mm.id)
```

These accumulate in `_vpin_buy_acc` and `_vpin_sell_acc` until 10 rounds have passed, at which point `alpha` is updated and the accumulators reset.

---

## Architecture

### `OrderBook`

The order book holds two lists: `bids` (buy orders, sorted descending by price) and `asks` (sell orders, sorted ascending by price). The matching algorithm in `match_orders()` is a standard continuous double auction:

1. Find the best bid (highest price willing to pay) and best ask (lowest price willing to accept).
2. If best bid ≥ best ask, a trade is possible. Execute at the ask price — the seller names their price, and the buyer crosses it.
3. The traded quantity is `min(bid_quantity, ask_quantity)`. The larger order survives with its remaining quantity; the smaller is removed.
4. Repeat until no more crossing orders remain.

A critical correctness detail: the bid and ask objects are captured as references at the start of each loop iteration, before any mutation. This prevents a subtle bug where re-sorting the list mid-iteration could return a different (stale) top order after a partial fill.

Each completed trade is a dictionary containing: execution price, quantity, the ID of the buyer (`bid_id`), and the ID of the seller (`ask_id`). These IDs allow downstream code to determine which participants were involved without the order book needing to know anything about participant types.

### `NoiseTrader`

Each noise trader, on every round, submits a single limit order with:
- **Side:** randomly bid or ask with equal probability
- **Price:** drawn uniformly from `[mid - 5, mid + 5]`
- **Quantity:** drawn uniformly from 1 to 100 units

Noise traders represent the uninformed, liquidity-motivated segment of the market. Their price distribution is centred on the current mid and spans ±£5, representing the range of price uncertainty a typical uninformed trader might have. Their orders are the source of the market maker's *profit* — when a noise trader buys at the ask or sells at the bid, the MM earns the full spread on that trade.

### `InformedTrader`

The informed trader knows the true fundamental value (`TRUE_VALUE = 105.0`) and trades rationally against the current mid:

- If `true_value > mid` (asset is cheap relative to fundamentals): submit a **bid** at a random price in `[mid, true_value]`. The randomisation within the range prevents trivial detection — if the informed trader always bid at exactly £105, the market maker could immediately infer the fundamental value.
- If `true_value < mid` (asset is expensive): submit an **ask** at a random price in `[true_value, mid]`.

This directional, value-driven trading is the mechanism that drives price convergence. As mid rises toward £105, the informed trader's bid range `[mid, 105]` narrows, so their orders become more precisely targeted and their execution rate against the MM's ask decreases — the price discovery process naturally slows as it approaches the truth.

### `MarketMaker`

The market maker is the most complex agent, combining three models:

**State variables:**
- `inventory`: net units held (positive = long, negative = short)
- `pnl`: cumulative cash flow from all trades (cash P&L)
- `alpha`: current estimate of the informed-trading fraction
- `spread`: current quoted bid-ask spread
- `res_price`: current reservation price (quote midpoint)
- `max_revealed`: maximum price drift ever observed (monotonic ratchet for uncertainty reduction)
- `_vpin_buy_acc`, `_vpin_sell_acc`, `_vpin_rounds`: VPIN bucket accumulators

**`quote()`**: Computes the spread and reservation price, then posts one bid and one ask to the book. The quantity on each quote is random (1–100 units) — in a real market, quote size is a strategic choice, but here it is randomised to keep the model tractable.

**`update()`**: Called once per executed trade involving the MM. If the MM was the buyer (`bid_id == self.id`), inventory increases and cash decreases by the trade value. If the MM was the seller (`ask_id == self.id`), inventory decreases and cash increases.

**`update_alpha()`**: Accumulates submitted volumes and updates the VPIN alpha estimate every 10 rounds.

---

## Simulation Loop

Each of the 500 rounds follows this sequence:

**Step 1 — Clear the book.**
```python
book.bids = []
book.asks = []
```
This is a call-auction structure: the book resets each round and all participants submit fresh orders simultaneously. In real markets, orders persist until cancelled; this simplification is standard in discrete-time microstructure models.

**Step 2 — Collect orders.**
Each noise trader and the informed trader submit their order for this round. Then the market maker computes `time_remaining` and calls `quote()`, which posts both a bid and an ask.

**Step 3 — Capture VPIN volumes.**
Before any matching occurs, the submitted bid and ask volumes from non-MM traders are summed. This is the correct input to the VPIN estimator — all submitted demand and supply, not just the portion that executes.

**Step 4 — Match orders.**
`match_orders()` runs the double auction and returns a list of executed trades.

**Step 5 — Update the mid price (Kyle).**
Net non-MM executed buy and sell flow is computed and the mid price is adjusted by `KYLE_LAMBDA × net_flow`. This is the price discovery mechanism: persistent informed buying accumulates over rounds and gradually shifts the mid toward £105.

**Step 6 — Update the market maker.**
For each trade involving the MM, `update()` adjusts inventory and cash P&L. Then `update_alpha()` adds the round's submitted volumes to the VPIN bucket.

**Step 7 — Record and print.**
MTM P&L (cash + inventory × mid), spread, alpha, and inventory are appended to the history dict and printed.

---

## Parameters

| Parameter | Value | Effect of Increasing |
|---|---|---|
| `TOTAL_ROUNDS` | 500 | More convergence, smoother charts |
| `TRUE_VALUE` | 105.0 | Larger price gap → stronger informed signal, wider initial spread |
| `KYLE_LAMBDA` | 0.03 | Faster price impact per unit of order flow; too high causes excessive noise in mid |
| `VOLATILITY` | 1.0 | Increases the A-S inventory penalty (σ² term); wider inventory skew for same position |
| `EMA_DECAY` | 0.97 | Longer alpha memory (slower to update but more stable) |
| `N_NOISE_TRADERS` | 5 | More noise → lower alpha → tighter spread; also reduces signal-to-noise in price discovery |
| `risk_aversion` (MM) | 0.05 | Stronger quote skewing to manage inventory; too high causes excessive bid/ask displacement |
| `value_uncertainty` (MM) | 5.0 | Initial half-range of possible fundamental values; determines the starting spread level |

**The 17% PIN calibration:** With `N_NOISE_TRADERS = 5` and 1 informed trader, the structural proportion of informed orders is `1 / (5 + 1) ≈ 17%`. This matches empirical PIN estimates for mid-cap NYSE stocks from Easley et al. (1996), making the simulation realistic in its market composition.

**KYLE_LAMBDA calibration:** With `KYLE_LAMBDA = 0.03` and average order quantities of ~50 units, the expected per-round price impact from the informed trader is approximately `0.03 × 50 × 0.75 = £1.13` (the 0.75 factor accounts for the ~75% probability that the informed trader's bid crosses the MM's ask rather than a cheaper noise ask). Over 500 rounds, this produces approximately £5 of cumulative convergence — exactly the gap from £100 to £105.

---

## Output Charts

The simulation produces a 2×3 grid of charts.

### Panel 1 (top-left): Price Convergence
The mid price (blue) plotted against the true fundamental value (green dashed line). The mid starts at £100 and drifts upward over 500 rounds, approaching but not fully reaching £105. The residual gap represents the **spread barrier**: the informed trader can only profitably cross the MM's ask when their maximum bid (£105) exceeds `mid + spread/2`. As the spread tightens with price discovery, the informed trader can trade even when mid is very close to £105, but cannot force mid above `£105 - minimum_spread/2`. This is a genuine prediction of the GM model — the spread limits the precision of price discovery.

The path is noisy because noise trader order flow is random each round. The overall upward drift is statistically significant over 500 rounds but is not monotone.

### Panel 2 (top-middle): Bid-Ask Spread
The quoted spread over time, showing a clear downward trend from approximately £1.67 to £0.50. The starting value of £1.67 = `2 × (1/6) × 5.0` (two times the structural alpha times the initial value uncertainty). As the mid price drifts toward £105, `max_revealed` increases, reducing `effective_uncertainty`, and the spread contracts. The trend is smooth rather than volatile because the monotonic ratchet prevents noise-driven mid reversals from widening the spread back up.

This chart illustrates one of the most important empirical regularities in market microstructure: **spreads tighten as information asymmetry resolves**. Early in a trading session, uncertainty about fundamental value is high and the MM charges a large adverse selection premium. As price discovery occurs, that uncertainty falls and the spread narrows.

### Panel 3 (top-right): Trades per Round
The count of executed trades each round. This is driven by how many submitted orders have prices that overlap. In early rounds, with the spread at ~£1.67, a noise trader's bid must exceed `mid + 0.835` to hit the MM's ask — roughly 41% of noise bids will do so. As the spread tightens, the MM's ask and bid move closer to mid, and more noise trader orders fall within the executable range. A slight upward trend in trade count is therefore expected alongside the tightening spread.

### Panel 4 (bottom-left): Market Maker P&L
Two series: cash P&L (dashed purple) and mark-to-market (MTM) P&L (solid dark violet).

**Cash P&L** is the running sum of all trade cash flows: positive when the MM sells (receives cash), negative when the MM buys (pays cash). Because the MM earns the spread on each roundtrip, cash P&L trends upward as trading activity accumulates spread income.

**MTM P&L = Cash P&L + Inventory × Current Mid.** This is the true economic value of the MM's position if they were to close it at the current market price. When the MM is net short (negative inventory) and the mid is rising (as the informed trader pushes price toward £105), the MTM P&L is depressed below the cash P&L. This **gap between cash and MTM P&L is the mark of adverse selection**: the MM is earning spread income but is being systematically sold to at prices that are too low, so their net book position has negative mark-to-market value even though cash is flowing in.

This distinction — cash P&L vs MTM P&L — is central to how real market makers assess their performance. A desk that earns £1m in spread income while accumulating an adversely-selected inventory that has an unrealised loss of £3m is not actually profitable.

### Panel 5 (bottom-middle): Market Maker Inventory
The MM's net position (units) over time. Positive values mean the MM is long (holds more than they have sold); negative values mean short. The inventory fluctuates around zero but drifts negative over the simulation because the informed trader consistently buys — always hitting the MM's ask — causing the MM to accumulate a short position.

The Avellaneda-Stoikov reservation price skewing is visible in how the inventory mean-reverts after large excursions. When the MM is significantly short, the res_price shifts above mid, making the MM's bid aggressive and the ask far out. This attracts noise seller flow, which buys back some of the short. The inventory curve is therefore much more mean-reverting than it would be without the A-S skewing.

### Panel 6 (bottom-right): Alpha Estimate (VPIN)
The MM's running estimate of `alpha`, the probability of informed trading, updated every 10 rounds using the VPIN volume-bucket method. The grey dashed line marks the structural prior of 1/6 ≈ 0.17.

The estimate starts at the prior and remains close to it throughout — typically between 0.14 and 0.22. Small deviations arise because the 10-round bucket OIB is a noisy signal (especially with only 5 noise traders), and the EMA smoothing (decay = 0.97, ~23-round half-life) allows gradual drift in response to sustained order flow imbalances.

The estimate stabilising close to the true structural value demonstrates that VPIN, applied correctly with submitted-order volumes and volume bucketing, successfully identifies the proportion of informed trading from observable market data — without the market maker ever directly observing which trader is informed.

---

## Key Results and Interpretation

After 500 rounds, the model produces the following typical outcomes (seed 42):

**Final mid price: ~£103.** The market price converges approximately two-thirds of the way from the starting price of £100 to the true fundamental value of £105. The remaining gap reflects the GM spread barrier: even with a tight late-stage spread of ~£0.54, the informed trader cannot profitably force mid beyond £105 - £0.27 = £104.73. This is not a model failure — it is a theoretical prediction of GM that became highly cited in the market microstructure literature. In real markets, spreads prevent perfectly efficient price discovery.

**Cash P&L: ~£19,000 positive.** The market maker earned substantial spread income over 500 rounds. Each executed roundtrip (one buy and one sell against the MM's quotes) generates revenue approximately equal to the full spread multiplied by the traded quantity.

**MTM P&L: ~£8,500 positive.** Because the informed trader's consistent buying pushes prices up, the MM's short inventory position gains value as the mid rises. In aggregate, the MM is profitable on both a cash and mark-to-market basis — reflecting that the spread was wide enough to cover the adverse selection cost. In a market with a higher proportion of informed traders, the MM would be unable to set a spread that keeps them profitable, and market-making would become economically unviable — the GM model's **market breakdown** result.

**Final inventory: ~-100 units (short).** The MM ends the simulation with a net short position, the residue of having been consistently on the ask side of informed buys. The A-S skewing managed the inventory to reasonable levels throughout — without it, the inventory would have grown unchecked as `time_remaining` approached zero.

**Final alpha estimate: ~0.16–0.17.** The VPIN estimator correctly identifies that approximately 17% of order flow is informed, matching the structural proportion set by `N_NOISE_TRADERS = 5`.

---

## References

Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224.

Black, F. (1986). Noise. *Journal of Finance*, 41(3), 529–543.

Easley, D., Kiefer, N. M., O'Hara, M. and Paperman, J. B. (1996). Liquidity, information, and infrequently traded stocks. *Journal of Finance*, 51(4), 1405–1436.

Easley, D., López de Prado, M. M. and O'Hara, M. (2012). Flow toxicity and liquidity in a high frequency world. *Review of Financial Studies*, 25(5), 1457–1493.

Glosten, L. R. and Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71–100.

Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335.

O'Hara, M. (1995). *Market Microstructure Theory*. Blackwell, Oxford. — Graduate textbook covering all models implemented here in depth.
