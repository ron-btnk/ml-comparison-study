# HOWTO: the things only you can do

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

## 5. Train the small language model (optional, about an hour on CPU)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
python run.py llm-data         # make the synthetic training examples
python run.py llm-train        # train both variants; loss curves go to results/
python run.py llm-eval         # number accuracy and variety, written to docs/LLM.md
python run.py llm-sample       # write reports for your real results
python run.py dashboard        # the website now shows them (template text is the fallback)
```

`docs/LLM.md` explains how the model works and how to retrain it.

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

# RonGPT's transformer writes reports about a made-up result, and each is fact-checked
python demos\rongpt_write.py                                # needs: python run.py llm-train
python demos\rongpt_write.py --domain medical --verdict significant --n 5
```

`python demos\<name>.py --help` lists every option. `python -m pytest tests\test_demos.py -v`
checks that all of them start and work (about 1.5 minutes).

## 6a. Practicals: watch the models think, in the browser

One hands-on page per topic: ping pong (two AIs, both heads visible), heart disease,
house prices, markets and RonGPT. Every model shows a picture of its inside while it
decides (KNN's neighbours, a tree's questions, the forest's votes, ...).

```powershell
python run.py practicals            # export the trained models to docs\data (about 1 minute)
node tests\test_practicals.js # check the browser gives exactly Python's answers
cd docs; python -m http.server 8000 # then open http://localhost:8000/practicals.html
```

Opening `docs\practicals.html` by double-click also works. The ping pong and house price
files are large (about 15 MB each, whole forests of trees), so give the first load a second.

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
