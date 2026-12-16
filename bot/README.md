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
| `tick` | Every five minutes, for a few seconds in the light image: looks which watches (`/watch`) have a candle closing now, and starts `watch_run` only if some do |
| `watch_run` | Forecasts the watches that are due and sends the results, then shuts down after two seconds (nothing follows it, unlike a chat message) |

Crypto candles come from the exchange you name; if it can't be reached the bot tries Binance, OKX, Bybit and others
in turn and says which one it used. Stocks, forex, indices and futures come from Yahoo Finance.

### Why no GPU is needed

The Kronos reference sampler pushes the whole history through the model again for every path at every step, which
is why the PC app wants a GPU. But every path shares the same history, and the model is causal, so `bot/fast.py`
computes the history once and reuses it: each new candle then costs one position of work instead of the whole
window. 500 paths × 6 candles take two to three seconds on two CPU cores, against minutes for the reference sampler.

The reuse is exact as long as the model's window never slides, that is, as long as history + forecast fit in its
context (512 candles for Kronos-small and Kronos-base, 2048 for Kronos-mini). So with Kronos-small and
Kronos-base the bot gives the model the most recent `512 - steps` candles (506 for the default 6-candle forecast)
and nothing older; Kronos-mini's window is large enough to take all 512. Its paths are then the paths the public
`KronosPredictor.predict_batch` returns for those same candles, number for number.

`bot/test_fast.py` checks that claim from the same random state. The deploy workflow runs these tests before
every deploy, then repeats the check on the real worker, and `/diag` in the bot repeats it on the live server.
The check only holds for the model code and library versions in `bot/versions.py`, which are all pinned exactly.
To take a newer library, change its number there and push: the workflow tests with it before it deploys.

The PC app makes a slightly different call: it hands Kronos all 512 candles and lets it slide its window. Six
candles more or less should not matter, but with Kronos they do; see the next section.

## How far to trust a result

A result is Kronos's reaction to one slice of history. It is not a measured probability. Three things were
measured while building the bot, all with the unmodified Kronos weights.

**Tested on the past, the direction was right half the time.** For each market the test walked back through real
history six candles at a time. At each stop it gave the bot's own code the 512 candles the bot would have loaded
then, sampled 200 paths with Kronos-small, and compared the result with what the next six candles really did.
That makes 120 forecasts per market, none overlapping (run on 13 December 2026: about four months of 4-hour
candles, two to three years of daily ones).

| Market | Forecasts | Real price ended inside the 10–90% band | Median pointed the right way | …among results labelled a lean | …among results labelled unusual |
|---|---|---|---|---|---|
| BTC 4h | 120 | 62% | 52% | 50% of 70 | none |
| BTC 1d | 120 | 56% | 52% | 56% of 71 | 44% of 27 |
| ETH 4h | 120 | 65% | 52% | 51% of 65 | 1 of 1 |
| ETH 1d | 120 | 66% | 46% | 46% of 65 | 35% of 23 |
| LTC 4h | 120 | 48% | 47% | 45% of 64 | 1 of 1 |
| SOL 4h | 120 | 54% | 44% | 41% of 68 | 2 of 2 |
| HPG 1d | 120 | 53% | 48% | 53% of 70 | 34% of 29 |
| AAPL 1d | 120 | 42% | 55% | 53% of 72 | 59% of 27 |
| **All** | 960 | 56% | 49% | 50% of 545 | 45% of 110 |

Two things to take from it. The band is too narrow: a band that says "8 times in 10" held the real price between
4 and 7 times in 10. And the direction carried no information in this test: the median pointed the right way in
49.5% of the 960 forecasts, where a coin gets 50% and chance alone moves that figure by about 3 points either
way. Results labelled a lean were right 50% of the time. Those in which at least 80% of the paths agreed, leaving
out the ones labelled unusual, were right 52% of the time (300 results).

It is one test: one forecast length, eight markets, one stretch of time. It does not prove Kronos is useless
everywhere. It does mean that nothing measured here supports reading a lean as a signal.

**The lean changes with the amount of history.** Same market, same moment, only the number of candles handed to
Kronos differs. Share of paths that end higher after 6 candles (one snapshot per market, 20,000 paths per cell,
800 to 1,500 for the last row):

| History given to Kronos | BTC 4h | ETH 1d | LTC 15m | HPG 1d |
|---|---|---|---|---|
| 506 candles (the bot) | 27% | 86% | 33% | 78% |
| 504 | 33% | 90% | 31% | 82% |
| 500 | 42% | 93% | 16% | 90% |
| 480 | 80% | 90% | 5% | 87% |
| 400 | 48% | 99% | 42% | 95% |
| 256 | 69% | 99% | 52% | 95% |
| 512, window sliding (the PC app) | 32% | 66% | 34% | 53% |

A lean that flips when 26 old candles are left out is not telling you much about the next six.

**Far from its recent average, Kronos predicts a snap back.** On the day this was written, a weekly AAPL chart
after ten years of rising gave a median of -56% in six weeks with no path ending higher, and daily BTC after a
fall gave +12% in six days with 98% of paths higher. Kronos-base answered the same way. In the cases tried, the
further the last price was from the average of the candles shown, the harder the paths jumped back toward it.
Daily and weekly charts are where a price is most often far from that average.

Measured on 16 December 2026 over three years of 4-hour candles of BTC, ETH, SOL and LTC, forecasting 18 candles
(100 paths, forecasts that do not overlap). "Far" means the last close was at least 1.5 standard deviations from
the mean of the closes handed to Kronos; "near" means under 0.75.

| 360 far moments | Median forecast move | Pointed back at the mean | Direction right | Median error | Real price inside the 10–90% band | Labelled unusual |
|---|---|---|---|---|---|---|
| small, full history | 5.3% | 95% | 52% | 5.9% | 24% | 25% |
| small, 256 candles | 4.9% | 91% | 54% | 6.6% | 25% | 28% |
| base, full history | 15.0% | 100% | 52% | 15.8% | 4% | 92% |
| base, 256 candles | 5.0% | 92% | 54% | 6.3% | 31% | 28% |

The real move over those 18 candles had a median of 3.6%, which is also the error of forecasting no change at
all, and the price went back toward the mean in 52% of the moments. So far from the mean every setting did worse
than "the price stays where it is", and Kronos-base with the full history did far worse. In the 160 near moments
the settings were alike (median error 3.1% to 4.1% against a real move of 2.4%, band 43% to 56%).

On the scalping timeframes (30 days of M5 and 60 days of M15 of the same four coins, 1,600 forecasts of 6 candles
per model, 14 December 2026) the median pointed the right way in 50.2% (small) and 52.0% (base) of the forecasts,
the band held the real price in 57% for both, and the real spread of outcomes was about 1.7 times the band.

What the bot does about it: it works out how far that market usually moves over the same number of candles
(`render.usual_move`: about the size nine in ten of its moves stay under, estimated from its single-candle moves
and, when the history holds at least 100 stretches of that length, also measured over them; the larger of the
two counts). When the median move is larger than that, the result is delivered with the label **Dự báo bất
thường** and the comparison, not as a lean. This catches the absurd cases only. A result without the label is
not confirmed by it.

Every result also records how far the last close is from the mean of the candles Kronos was given. A result
labelled unusual then says so as the likely reason (and, for Kronos-base, that small does this less). A result
that is not labelled unusual but is far from that mean and points back at it gets no lean, and a note saying why.

So use the bot to see the range Kronos expects (knowing the real range is wider) and to compare timeframes, and
take a lean as a reason to look at the chart, not as a signal.

## One-time setup

1. In Telegram, message **@BotFather**, send `/newbot`, and copy the token it gives you.
2. On modal.com: **Settings → API Tokens → New Token**. Copy the token ID and token secret. The bot runs on CPUs
   only and fits in the compute Modal includes each month on its free plan, so it was set up without a payment
   method.
3. In this repository: **Settings → Secrets and variables → Actions → New repository secret**. Add three secrets:
   `TELEGRAM_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.
4. Open the **Actions** tab, choose **Deploy Telegram bot**, and press **Run workflow**. The first deploy takes
   about 5 minutes.
5. Open your bot in Telegram and send `/start`. The first account to do this becomes the owner; the bot ignores
   everyone else. Do it straight away (or even before step 4: Telegram keeps the message until the bot is up).
   To fix the owner in advance instead, add a repository secret `KRONOS_OWNER_ID` with your numeric Telegram id
   (digits only; a secret, not a variable, because the deploy log is public and prints variables).

After that, every push to `main` that touches `bot/` runs the tests and redeploys the bot automatically.

### If something goes wrong with the owner or the token

- **The bot answers "bot riêng" to you** (someone else sent `/start` first): open **Actions → Deploy Telegram
  bot → Run workflow**, tick **Forget the bot's owner**, run it, then send `/start` again. The last step of every
  run says whether the bot has an owner, never who.
- **The bot token leaked**: send `/revoke` to @BotFather, put the new token in the `TELEGRAM_TOKEN` secret, and
  run the workflow again. The old token stops working at once.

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
paths and model. Times in the file are read as UTC. A last candle that is still forming is left out when the
bot can tell (the file is recent and the market trades straight after that candle). On 2-hour and 4-hour candles
of a market with a lunch break (Vietnam, Hong Kong, China, Japan) the candle before the break is also left out
until the break is over; export after the afternoon session opens to have it counted.
`/help` shows this in the chat. `/setting` changes the defaults (below). `/diag` reports which exchanges the server can reach, how fast it is, whether the
fast sampler still matches the reference, and the last few errors.

Limits: up to 1000 paths, 200 candles ahead, and 30,000 path-candles per forecast.

### Settings (`/setting`)

`/setting` shows the defaults a message gets when it does not say, with a row of buttons under each; pressing one
changes the value and redraws the message. Any other value can be typed: `/setting paths 300`,
`/setting t 0.8 model base`, `/setting khung H1 nen 18`, `/setting reset`. What a message says still wins.

| Setting | Typed as | Values | Default |
|---|---|---|---|
| Model | `model` | mini, small, base | small |
| Paths | `paths` | 4–1000 | 500 |
| Candles ahead | `nen` / `steps` | 1–200 | 6 |
| Timeframe | `khung` / `tf` | M1 … W1 | H4 |
| Crypto market | `market` | perp, spot | perp |
| Crypto exchange tried first | `san` / `exchange` | auto, binance, okx, bybit | auto |
| Temperature | `t` | 0.1–2 | 1 |
| Top-p | `top_p` | 0.1–1 | 0.9 |
| Top-k | `top_k` | 1–1024, or 0 for off | off |
| History candles given to Kronos | `lichsu` / `history` | 64–512, or 0 for as many as fit | as many as fit |

Temperature, top-p and top-k are Kronos's own sampling arguments (`T`, `top_p`, `top_k`), passed through unchanged;
as in upstream Kronos, top-p is ignored while top-k is on. A result made with non-default sampling says so in its
footer and on its chart page. The numbers under "How far to trust a result" were measured with the defaults.
Settings are kept in the bot's state file next to the owner (`bot/settings.py`).

### Cost (`/status` and the footer of a result)

Each result's footer says what it cost ("chi phí ≈ $0.0042"), and `/status` shows this month's free credit, what
is left of it, and a table of the last ten days (UTC): results per day and spend per day.

Modal bills a container for every second it exists. So a message costs (the worker's start-up + the work + the
60 seconds the worker then stays up waiting for the next message) x the worker's price per second, plus a little
for the web endpoint. `bot/usage.py` holds Modal's public prices (2 cores and 3 GiB in a broad region: about
$0.136 an hour) and does that sum; the bot writes one small record per message it handles (`usage/` on the
volume). Those figures are estimates. Where the Modal plan lets the bot read the account's own figures
(`Workspace.billing.summary()` for the month, `.report()` per day), `/status` shows those instead and marks only
the remaining estimates with ≈. The deploy workflow says which of the two the account allows. Days before the
bot kept records are estimated from the stored results. Deploys themselves (tests on Modal, image builds) are
not in the estimate.

### Versions (`/status`)

`/status` ends with a table of what is running and when it last changed:

- **Bot**: redeployed automatically on every push to `main` that touches `bot/`, after the tests pass. The table
  shows a running number (the count of commits), the commit, and the date of the deploy.
- **Kronos code**: NOT followed automatically. `bot/versions.py` pins one commit of `shiyu-coder/Kronos`, because
  `bot/fast.py` is verified against exactly that code. `/status` asks GitHub whether upstream has newer commits and
  says how many. To move to a newer commit, change `KRONOS_COMMIT` and push: the workflow reruns the
  sampler-against-reference check on the new code and deploys only if it passes.
- **Model weights**: copied from Hugging Face into the image when the image is built, so they change only when the
  image is rebuilt. `/status` compares them with what Hugging Face serves now.

### Watching (`/watch`)

`/watch btc h4` makes a forecast now and then one each time an H4 candle of BTC closes. `/watch` alone shows the
list (when each runs next, how often it has run, about what it costs per month); `/unwatch btc h4`, `/unwatch 2`
or `/unwatch all` stop one, as do the buttons in the list and the 🔕 button under a result. A result that is not
watched has a 🔔 button that starts a watch without forecasting again.

- A watch is one market and one timeframe. Asking again for the same one changes its paths, model or horizon.
- At most 10 watches, and no timeframe under M15: the scheduler looks every five minutes, and an M15 watch already
  makes 2,880 forecasts a month.
- Around the clock (crypto), a candle's close is plain arithmetic. With trading hours, the next close is the next
  candle the market has been seen trading, cut short at the session's close when Yahoo says when that is.
- A look that finds no new candle (data that lags, a holiday) costs one worker start and is repeated after 5, 10,
  20... minutes, up to every two hours. Errors are repeated the same way; the owner is told after 3 in a row, and
  after 12 the watch is paused until its `/watch` command is sent again.
- The watch's own cost is in the list; `/status` counts its results with the others. The scheduler itself is about
  8,640 runs of a few seconds a month on Modal's smallest container.
- `/diag` says when the scheduler last looked. The deploy workflow's last step waits for one look by the new version.

### Rich messages

Every message the bot sends is a Telegram rich message (`sendRichMessage`, Bot API 10.x): the result is one message
holding the title, the chart, a table of the numbers and the buttons as button rows inside the message
(`bot/rich.py` builds the HTML). Because the buttons are part of the message, they travel with it when the owner
forwards a result; anyone else who presses one is told the bot is private. If Telegram ever refuses a rich message,
the bot sends the same content the old way (photo with caption, inline keyboard) and notes the refusal for `/diag`.
After every deploy the workflow sends each kind of message to the owner silently and deletes it at once, and fails
if Telegram refused any; `bot/test_rich.py` checks the HTML against the list of tags Telegram supports.

## Changing the region

If `/diag` shows the exchange you want is blocked, add a repository **variable** (not secret) named
`KRONOS_REGION` with `eu` (or back to `ap`) and re-run the deploy workflow.

## Testing locally

```
python -m pytest bot/test_parse.py bot/test_market.py bot/test_core.py bot/test_render.py bot/test_rich.py   # no network, no torch
KRONOS_CODE_DIR=/path/to/Kronos python -m pytest bot/test_fast.py    # fast sampler vs reference (needs torch)
```

`bot/core.py` takes its sampler and storage through `Ctx`; `bot/test_core.py` runs the whole flow with stand-ins
for Telegram and Kronos. The deploy workflow runs all of these, then `modal run -m bot.modal_app::check`, which
repeats the sampler check on the real worker and tries the exchanges, before it deploys.

## Who can use the bot

Only the owner. Messages from anyone else are dropped by the web endpoint before any worker starts, so strangers
cannot run forecasts or run up costs. Chart links are public to whoever has them: the id in the link is random
and cannot be guessed, and the page shows only the chart.
