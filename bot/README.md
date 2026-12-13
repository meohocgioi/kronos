# Kronos Forecast: Telegram bot

A personal Telegram bot that runs Kronos forecasts on a pay-per-second GPU. Nothing runs while it is idle.
You message it something like `#LTC:Binance H4 500`; it replies with a chart image, the key numbers and a link to
an interactive chart you can share.

## How it runs

Everything is on [Modal](https://modal.com) (`bot/modal_app.py`):

| Part | What it does |
|---|---|
| `web` | Receives Telegram's webhook calls and serves the shareable chart pages (`/c/<id>`) |
| `process` | Handles one message: fetches candles, calls the GPU, draws the chart, replies. Pinned to a region (`KRONOS_REGION`, default `ap`) because some exchanges block US servers |
| `Forecaster` | Runs Kronos. On a GPU (L4, falling back to A10G or T4) if the Modal account allows GPUs, otherwise on 8 CPU cores. Shuts down 20 s after the last forecast |

**GPU or CPU.** Modal only starts GPUs for accounts that have a payment method on file. The deploy workflow tries
the GPU version first; if Modal refuses, it deploys the CPU version instead, which gives the same results but is
slower and is limited to 6,000 path-candles per forecast (30,000 on a GPU). To switch to the GPU later: add a card
under **Settings → Usage and billing** on modal.com, set the **spend limit** there to $0 if you never want to pay
beyond the free monthly credits, then re-run the deploy workflow. `/diag` in the bot shows which mode is running
and how fast it is.

Crypto candles come from the exchange you name; if it can't be reached the bot tries Binance, OKX, Bybit and others
in turn and says which one it used. Stocks, forex, indices and futures come from Yahoo Finance.

## One-time setup

1. In Telegram, message **@BotFather**, send `/newbot`, and copy the token it gives you.
2. On modal.com: **Settings → API Tokens → New Token**. Copy the token ID and token secret.
3. In this repository: **Settings → Secrets and variables → Actions → New repository secret**. Add three secrets:
   `TELEGRAM_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.
4. Open the **Actions** tab, choose **Deploy Telegram bot**, and press **Run workflow**. The first deploy takes
   about 5-10 minutes because it builds the GPU image.
5. Open your bot in Telegram and send `/start`. The first account to do this becomes the owner; the bot ignores everyone else.

After that, every push to `main` that touches `bot/` redeploys the bot automatically.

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
200 paths, Kronos-small. Send a `.csv` file with a caption such as `H4 300` to forecast from your own data.
`/help` shows this in the chat; `/diag` reports which exchanges the server can reach, what hardware runs
Kronos and how fast it is.

Limits: up to 1000 paths, 200 candles ahead, and 30,000 path-candles per forecast (6,000 in CPU mode).

## Changing the region

If `/diag` shows the exchange you want is blocked, add a repository **variable** (not secret) named
`KRONOS_REGION` with `eu` (or back to `ap`) and re-run the deploy workflow.

## Testing locally

`python -m pytest bot/test_parse.py` checks the message parser. `bot/core.py` takes its GPU call and storage
through `Ctx`, so the whole flow can be run on a CPU with a stand-in for Telegram.
