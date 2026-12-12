# A small order book in Python

I built this to understand what happens to a market maker when one trader knows more than everyone else. In my model, the asset is worth £105. The market starts at £100 and only one trader knows the £105 figure.

The part I found most useful was changing how trades get priced. Say someone has already offered to buy at £102 and a seller comes along willing to accept £100. My first version always traded at the ask, so the seller received £100. In the current version the order already in the book sets the price. The seller gets £102.

## Try it

With Python 3.10 or later, run these from the repository root. The simulation and tests use the standard library.

```sh
python3 order_book_sim.py --no-plot
python3 order_book_sim.py --compare 200
python3 -m unittest
```

For charts, install Matplotlib with `python3 -m pip install matplotlib` and run `python3 order_book_sim.py`. Try `--noise-only` to replace the informed trader with a sixth random trader, or `--seed 7` to change the sequence of orders.

## How much does the pricing rule matter?

These are averages over seeds 0 to 199, with 500 rounds per run. I measure the final price error as the absolute distance between the reference price and £105.

| Matching rule | Maker's final marked P&L | Final price error |
| --- | ---: | ---: |
| Resting order sets the price | £8,192.66 | £2.464 |
| Same rule, six random traders | £8,742.46 | £5.264 |
| Batch, always use the ask | £8,279.85 | £2.562 |
| Batch, use the midpoint of the two orders | £4,249.38 | £2.562 |
| Batch, always use the bid | £218.92 | £2.562 |

The bottom three rows are the cleanest comparison. I collect the orders first and match exactly the same quantities in each run. Changing only the fill price moves average P&L by over £8,000. The first two rows use a different arrival process, so I compare those separately. Adding the informed trader roughly halves the average price error in that experiment.

## What's going on in the model?

Each round starts with an empty book. Five traders submit random orders. The sixth trades towards the fundamental value. The maker quotes both sides, shifting both quotes down when long and up when short. Orders arrive in a shuffled sequence, with price priority, first-in-first-out ties and partial fills. Unfilled orders expire at the end of the round. The maker carries cash and inventory forward.

I borrowed ideas from Glosten and Milgrom on adverse selection, Kyle on price impact, and Avellaneda and Stoikov on inventory risk. The simplifications matter here.

* The spread responds to a smoothed imbalance in submitted volume. I haven't calibrated that measure as a probability of informed trading.
* The reference price is `100 - 0.03 × maker inventory`. Trades between two outside traders cancel in the original flow calculation. That makes the price and inventory charts two views of the same variable.
* I mark the position as `cash + inventory × reference price`. A £1 rise costs a maker who is short 10 units £10, all else equal. The model doesn't simulate liquidating that position.

The next question I'd test is how much of the result survives when unfilled orders stay in the book between rounds.
