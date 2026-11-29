# HOWTO: the things only you can do

## 0. The easy way: no commands

Double-click **Start.bat** in the project folder. The first time, it sets everything up (about 10
minutes). After that it opens the **Control panel** in your browser, with a button for every step
below: run each experiment (quick test or full run), update the pages, train RonGPT, open the ping
pong window, let the models learn, run the checks. Output appears at the bottom of the page.
Keep the black window open while you use it; close it to stop.

The rest of this file is the same thing with commands, for when you want them.

Everything else is automated. Commands are for Windows PowerShell, typed in the
project folder. There is **no API key to set**: the project uses no accounts and
no external AI services.

## 1. First-time setup (once, about 10 minutes)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

- If `Activate.ps1` is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.
- The first `pytest` after installing can sit silent for several minutes while Windows scans the
  new library files. That happens once.
- Every new PowerShell window needs `.\.venv\Scripts\Activate.ps1` again. You will see `(.venv)`
  at the start of the prompt when it is active.

## 2. Run the study

Try a fast smoke test first (a few minutes per domain):

```powershell
python run.py medical --quick
```

Then the real thing. Each domain saves its own results file as soon as it finishes,
so you can stop and continue later with the domains that are left.

```powershell
python run.py medical          # about 5 minutes
python run.py daytoday         # about 1 hour
python run.py games            # about 30 minutes
python run.py markets_long     # about 30 minutes
python run.py markets_short    # several hours: start it before bed
```

or everything in one go: `python run.py all`. Times are rough and depend on your computer;
plug the laptop in and stop it from sleeping (Settings > System > Power > Screen and sleep > Never).

When the runs are done, produce statistics, charts, leakage report and the website in one step:

```powershell
python run.py finish
```

Then open `docs\index.html` (double-click it, or `start docs\index.html`).

## 3. Choose other stocks or currencies (optional)

Open `config.yaml`, find the `markets:` section and edit the two lists:

```yaml
markets:
  stocks: [AAPL, MSFT, JPM]
  forex: ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
```

- Use Yahoo Finance symbols. Currency pairs end in `=X` and need the quotes.
- Then re-run `python run.py markets_short`, `python run.py markets_long` and `python run.py finish`.
- Changing tickers after seeing results is a change to the study: add a line to `DECISIONS.md` saying why.

Other things you can change in `config.yaml`: `seeds`, `tuning.n_candidates`, the date range, the
trading cost (`cost_bps`). The frozen rules in the README (same budget for every model,
walk-forward for markets, costs included, statistical test before any claim) should stay as they are.

## 4. Put the dashboard online with GitHub Pages (optional)

1. Publish your commits: `git push`
2. On github.com open the repository, then **Settings > Pages**.
3. Under **Build and deployment**, set **Source** to *Deploy from a branch*.
4. Choose branch **main** and folder **/docs**, then **Save**.
5. After a minute or two the page shows the address, usually
   `https://<your-user-name>.github.io/<repository-name>/`.

Whenever you have new results: `python run.py finish`, then commit and push.

```powershell
git add -A
git commit -m "Update results and dashboard"
git push
```

## 6. Try the pieces one at a time (demos)

Each script in `demos/` runs on its own, from any folder, and does one thing.
Activate the environment first (`.\.venv\Scripts\Activate.ps1`).

```powershell
# Ping pong: a window, a terminal match, or two models playing each other
python demos\play_pingpong.py                               # menu: pick players, then Start
python demos\play_pingpong.py --me random_forest            # you (Up/Down or W/S) vs a model, starts at once
python demos\play_pingpong.py --watch expert knn            # two players in the window
python demos\play_pingpong.py --terminal svm random         # one match drawn in the terminal, with commentary
python mlstudy\play.py                                      # the game window on its own (same as: python run.py play)

# One patient: the models diagnose a person they never saw while learning
python demos\patient.py                                     # random heart-disease patient, all models
python demos\patient.py --dataset diabetes --patient 12     # also: breast_cancer
python demos\patient.py --model random_forest               # only one model

# Ask RonGPT about the experiment (needs Node.js, like the tests)
python demos\ask_rongpt.py                                  # chat; empty line to stop
python demos\ask_rongpt.py "which method was best overall?"
```

### Let the ping pong models learn from their own games

```powershell
python run.py learn                      # 1 generation: every model plays 24 games, learns, is tested
python run.py learn --generations 10     # longer; run it in the background, it can take an hour+
python run.py learn --status             # where every model stands
python run.py play                       # menu, right column: the learning versions. They learn from your match.
python demos\play_pingpong.py --me learn:random_forest
```

Progress is kept in `models\learning\`, so every session continues where the last one stopped.
In the window, "Learning progress" shows each model's curve; each session also saves a chart
in `results\learning_<date>.png`. To start over from generation 0, delete `models\learning\`.

`python demos\<name>.py --help` lists every option. `python -m pytest tests\test_demos.py -v`
checks that all of them start and work (about 1.5 minutes).

## 5a. Run the study live in the browser

`docs
un.html` re-runs the classification part of the study (heart disease, breast cancer,
diabetes, spam, tic tac toe) from scratch while you watch. One monitor per method, each in its own
CPU thread, shows the cross-validated score of every setting as it lands, what happens inside the
final training (loss curves, the tree, out-of-bag accuracy, support vectors), and right/wrong for
every test row. The leaderboard compares all six with the baselines and with the Python study.
Choose **Quick** (2 seeds, 3 settings, 3 folds: about a minute) or **The full study** (the protocol
in config.yaml: much longer, especially with spam).

```powershell
python run.py live                   # export the datasets and protocol (seconds)
node tests\test_live.js              # check: metrics, every method learns, same splits for all
cd docs; python -m http.server 8000  # then open http://localhost:8000/run.html
```

The methods there are written from scratch in `docs\run\ml.js` (no libraries), following
scikit-learn's and XGBoost's definitions. Random splits differ from Python's, so numbers land
within the study's spread rather than matching it exactly.

## 5b. Ask RonGPT: the chat language model

`docs
ongpt.html` answers questions about the experiment. A search finds the knowledge card that fits
your question; RonGPT's own small transformer (about 1.7 million weights, trained from scratch) reads
your question and the card and writes the answer word by word, in the browser. It samples, so asking
the same question twice gives two different answers. Every answer is fact-checked (numbers and names
must be on the card); after 3 failed tries the card itself is shown.

```powershell
python run.py knowledge              # 1. the knowledge cards (rebuild after new results)
python run.py chat                   # 2. train the chat model, measure it, export it (about 45 minutes)
python run.py chat --quick           #    the same in 1 minute, only to check that the code runs
node tests\test_chat.js              # check: the browser gives the same scores as PyTorch
python -m pytest tests\test_chat.py  # check: tokens, training examples and the fact-check
```

Retrain the chat model after rebuilding the knowledge cards, so it has read the new ones.
Each training run writes `results\chat_loss_<time>.csv/.png` and `results\chat_eval_<time>.json`
(how often answers pass the fact-check, and how many different answers one question gets).

## 6a. Practicals: watch the models think, and check them

`docs\practicals.html` has one hands-on page per topic. The real trained models run in the browser,
and every page lets you check the answers against the truth:

- **Ping pong**: two AIs (or you) play; both heads are shown live (what each sees, how sure it is,
  ball vs paddle, inside the model). A round-robin ranks all players by wins and decision accuracy.
- **Tic tac toe**: play x or o against the study's tic-tac-toe models, a random player, or a perfect
  player (minimax, unbeatable). The models only learned "has x won on this finished board?"; to play,
  each one picks the square whose resulting board it rates best for its side, without looking ahead.
  Every finished game grades all six as judges, and a table checks them on the unseen test boards.
- **Medical**: step through real patients the models never saw (or guess first yourself), or build a
  custom patient. A grid shows every model right/wrong on every unseen patient.
- **Housing**: click the California map, describe the houses, compare six estimates with the true value;
  error table and estimate-vs-truth scatter over all unseen blocks.
- **Markets**: pick a ticker, a date and 3/6/12 months; see the calls and what happened. Only dates
  after the cut-off count as a test; the backtest uses only those. Extra tickers that are not in the
  study are listed under `practicals: extra_tickers` in config.yaml.
- **RonGPT**: the real 2.8M-parameter transformer writes reports in the browser; each report is
  fact-checked, and "Write 20" measures the pass rate.

```powershell
python run.py practicals             # export models + RonGPT to docs\data (about 1 minute; downloads extra tickers once)
node tests\test_practicals.js        # check: every browser answer equals Python's / PyTorch's
cd docs; python -m http.server 8000  # then open http://localhost:8000/practicals.html
```

`python run.py practicals --only tictactoe rongpt` re-exports just those tabs.

Opening `docs\practicals.html` by double-click also works. The data files are 0.3 to 15 MB
(whole forests of trees, RonGPT's weights); each tab loads only its own.


## 7. If something goes wrong

| What you see | What to do |
|---|---|
| `Problem: ... How to fix: ...` | The message says what to do. These are the expected kinds of problem. |
| `python` is not recognised | Install Python from python.org and tick "Add python.exe to PATH". |
| `No module named ...` | The environment is not active: `.\.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt`. |
| `DLL load failed ... blockiert` / `blocked` | Windows security scanned a library file. Run the command again; if it keeps happening: `pip install --force-reinstall --no-deps scikit-learn`, or set Smart App Control (Windows Security, App & browser control) to Off. |
| Could not download prices | Yahoo sometimes rate-limits. Wait a minute and run the same command again; finished downloads are kept. |
| A run was interrupted | Just run the same command again. Nothing is overwritten; the newest complete file per domain is used. |
| A long red Python traceback | That is a real bug, not your mistake. Copy the last lines and ask for help. |

## Good to know

- Results are never overwritten. Every run writes a new file in `results/` with the date and time in
  its name, plus a copy of the settings used.
- `--quick` results are marked as such, are ignored by `python run.py finish`, and are not committed.
- Nothing in this project trades, places orders or touches real money.

## 9. The Streamlit web app (a shareable link)

`webapp/streamlit_app.py` is a web app with the results, "diagnose a patient", "re-run an experiment", the
seven methods and how they are tested. Try it on this computer:

```powershell
pip install streamlit
python -m streamlit run webapp/streamlit_app.py
```

Put it online (free, like the Backtester): go to https://share.streamlit.io, sign in with GitHub, click
**Create app**, choose repository `ron-btnk/ml-comparison-study`, branch `main`, main file path
`webapp/streamlit_app.py`, pick an app URL, and **Deploy**. It installs `webapp/requirements.txt` (no PyTorch).
New results appear after `python run.py finish` + commit + push. The free server sleeps after 12 hours
without visitors, so the first load can take a minute.
