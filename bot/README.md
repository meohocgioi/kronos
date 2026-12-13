# Kronos Forecast: Telegram bot

A personal Telegram bot that runs Kronos forecasts in the cloud, for when your PC is off. You message it something
like `#LTC:Binance H4 500`; it replies with a chart image, the key numbers, and a link to an interactive chart you
can share. Nothing runs, and nothing is billed, while the bot is idle.

## How it runs

Everything is on [Modal](https://modal.com) (`bot/modal_app.py`), on CPUs only:

| Part | What it does |
|---|---|
| `web` | Receives Telegram's webhook calls and serves the shareable chart pages (`/c/<id>`) |
| `process` | Handles one message: fetches candles, samples the paths with Kronos, draws the chart, replies. Pinned to a region (`KRONOS_REGION`, default `ap`) because some exchanges block US servers |

Crypto candles come from the exchange you name; if it can't be reached the bot tries Binance, OKX, Bybit and others
in turn and says which one it used. Stocks, forex, indices and futures come from Yahoo Finance.

### Why no GPU is needed

The Kronos reference sampler pushes the whole history through the model again for every path at every step, which
is why the PC app wants a GPU. But every path shares the same history, and the model is causal, so `bot/fast.py`
computes the history once and reuses it: each new candle then costs one position of work instead of the whole
window. 500 paths × 6 candles take about a second on two CPU cores, against minutes for the reference sampler.

The reuse is exact as long as the model's window never slides, that is, as long as history + forecast fit in its
context (512 candles for Kronos-small and Kronos-base, 2048 for Kronos-mini). So the bot normalises and tokenises
all the candles exactly as the reference does, and then lets the model work on the most recent `512 - steps` of
them (506 for the default 6-candle forecast). That is the window the reference itself ends up with at its last
step; at earlier steps the reference still sees up to `steps` older candles that the bot has already dropped. It
is the one place where the bot and the PC app differ, and it only concerns the oldest few of 512 candles.

`bot/test_fast.py` checks the claim on real numbers, from the same random state: the fast sampler must produce
the same paths as the reference's own inference loop on that window, and the same paths as the public
`KronosPredictor.predict_batch` whenever nothing has to be dropped. The deploy workflow runs these tests before
every deploy, then repeats the check on the real worker, and `/diag` in the bot repeats it on the live server.

The check only holds for the model code and library versions pinned in `bot/versions.py`. If you change them, the
tests tell you whether the fast sampler still matches.

## One-time setup

1. In Telegram, message **@BotFather**, send `/newbot`, and copy the token it gives you.
2. On modal.com: **Settings → API Tokens → New Token**. Copy the token ID and token secret. No payment method is
   needed.
3. In this repository: **Settings → Secrets and variables → Actions → New repository secret**. Add three secrets:
   `TELEGRAM_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.
4. Open the **Actions** tab, choose **Deploy Telegram bot**, and press **Run workflow**. The first deploy takes
   about 5 minutes.
5. Open your bot in Telegram and send `/start`. The first account to do this becomes the owner; the bot ignores
   everyone else. Do it straight away (or even before step 4: Telegram keeps the message until the bot is up).
   To fix the owner in advance instead, add a repository secret `KRONOS_OWNER_ID` with your numeric Telegram id.

After that, every push to `main` that touches `bot/` runs the tests and redeploys the bot automatically.

## Using it

```
#LTC:Binance H4 500          LTC perpetual on Binance, 4h candles, 500 paths
btc d1                       BTC daily
sol bybit m15 300 tới 3 giờ  forecast the next 3 hours
eth h4 30 nến base           next 30 candles with Kronos-base
eth/btc okx d1 spot
HOSE:HPG D1    NASDAQ:AAPL H1    FX:EURUSD H4    OANDA:XAUUSD D1
```

Defaults when you leave something out: USDT pair, perpetual (add `spot` for spot), H4, the next 6 candles,
500 paths, Kronos-small. Send a `.csv` file to forecast from your own data (for example a TradingView "Export
chart data" file); the bot reads the candle size from the file, and an optional caption such as `300 base` sets
paths and model.
`/help` shows this in the chat. `/diag` reports which exchanges the server can reach, how fast it is, and whether
the fast sampler still matches the reference.

Limits: up to 1000 paths, 200 candles ahead, and 30,000 path-candles per forecast.

## Changing the region

If `/diag` shows the exchange you want is blocked, add a repository **variable** (not secret) named
`KRONOS_REGION` with `eu` (or back to `ap`) and re-run the deploy workflow.

## Testing locally

```
python -m pytest bot/test_parse.py bot/test_core.py                  # parser and message handling (no network)
KRONOS_CODE_DIR=/path/to/Kronos python -m pytest bot/test_fast.py    # fast sampler vs reference (needs torch)
```

`bot/core.py` takes its sampler and storage through `Ctx`; `bot/test_core.py` runs the whole flow with stand-ins
for Telegram and Kronos. The deploy workflow runs all of these, then `modal run -m bot.modal_app::check`, which
repeats the sampler check on the real worker and tries the exchanges, before it deploys.

## Who can use the bot

Only the owner. Messages from anyone else are dropped by the web endpoint before any worker starts, so strangers
cannot run forecasts or run up costs. Chart links are public to whoever has them: the id in the link is random
and cannot be guessed, and the page shows only the chart.
