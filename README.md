# Inbox Triage

A personal email organizer that runs **entirely on my laptop**. It reads my Gmail (read-only), uses a
local open-weight LLM to decide what each email is and how urgent it is, and shows an organized
inbox: what to read first, what needs action, upcoming events, and conversations as chat threads.

It is also an **NLP and LLM evaluation** project. The plan:

1. Start with a prompted open-weight LLM running locally (Ollama).
2. Collect and correct labels on my own emails.
3. Train a small classifier, both supervised and distilled from the LLM.
4. Compare prompting against fine-tuning on a frozen held-out test set, with confidence intervals.

**Privacy:** no paid APIs, and no email content leaves the machine. The only network calls are to
the Gmail API. Credentials, tokens, the email database, trained models and eval reports are all
gitignored.

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Setup and sanity checks | done |
| 1 | Fetch and parse Gmail | done |
| 2 | Prompted LLM pipeline | done |
| 3 | Web app (React) and labeling | done |
| 4 | Evaluation harness | done (waiting on hand labels for real numbers) |
| 5 | Supervised and distilled classifiers | done (distilled runs now; supervised needs labels) |
| 6 | Hybrid pipeline | done |
| 7 | Feedback loop | done |
| 8 | (optional) LoRA fine-tune with MLX | |

## Requirements

- macOS on Apple Silicon (built on an M2 Pro with 16 GB). Other machines may work, but the
  classifier is set up to train on Apple's GPU through PyTorch MPS.
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for environments and dependencies
- [Ollama](https://ollama.com) for running the local LLM
- [Node.js](https://nodejs.org) 20+ to build the web app once (`brew install node`)

## Setup

### 1. Install the Python environment

```bash
uv sync
```

This creates `.venv/` and installs the exact versions pinned in `uv.lock`. Then build the web
app (needed again only after changing files in `web/`):

```bash
cd web && npm install && npm run build && cd ..
```

### 2. Install Ollama and pull the model

Either download the Mac app from [ollama.com/download](https://ollama.com/download) (it runs the
server in the menu bar), or use Homebrew:

```bash
brew install ollama
brew services start ollama   # runs the server in the background
```

Then download the default model (about 5 GB, 4-bit quantized):

```bash
ollama pull qwen3:8b
```

The model is set by `llm.model` in `config.yaml`. Any Ollama tag works; `llama3.1:8b` is a good
alternative.

### 3. Create Google OAuth credentials (read-only Gmail)

Needed from Phase 1. Use a personal `@gmail.com` account: Google Workspace accounts (school or
work) often block personal apps from reading mail.

1. Go to the [Google Cloud Console](https://console.cloud.google.com/) and create a new project,
   for example `inbox-triage`.
2. Go to **APIs & Services → Library**, search for **Gmail API**, and click **Enable**.
3. Go to **Google Auth Platform** (called **OAuth consent screen** in older console versions):
   - **Branding:** set an app name and your email as the support and developer contact.
   - **Audience:** choose **External**, leave publishing status as **Testing**, and add your own
     Gmail address under **Test users**.
   - **Data Access:** add the scope `https://www.googleapis.com/auth/gmail.readonly`.
4. Go to **Clients → Create client**, choose application type **Desktop app**, and create it.
5. Download the client JSON, rename it to `credentials.json`, and put it in the project root.
   It is gitignored. Never commit it.

> While the app is in **Testing** mode, Google expires the sign-in token after 7 days. When that
> happens, delete `token.json` and sign in again. This is expected for a personal app; publishing
> the app for verification is not needed.

### 4. Check the setup

```bash
uv run scripts/check_setup.py
```

This checks the Python version, the config file, PyTorch's access to the Apple GPU (MPS), that
the Ollama server is running and has the model, that the model returns schema-valid JSON, and that
secrets are gitignored. A missing `credentials.json` is reported as a warning until Phase 1.

## Usage

### Everyday use

```bash
uv run scripts/serve.py      # open http://localhost:8000
```

Sign in with Google on the first page, then press **Sync mail** in the sidebar to fetch new mail
and triage it. `uv run scripts/sync.py` does the same from the command line. Sync uses the hybrid pipeline once a classifier is trained (`scripts/retrain.py`), and the
LLM alone before that. The sections below cover each step on its own.

### Fetch email (Phase 1)

```bash
uv run scripts/fetch.py            # 200 most recent inbox messages + their full threads
uv run scripts/fetch.py --limit 50
```

The first run opens a browser to sign in to Google with read-only access, and saves `token.json`.
Re-running is safe: messages are keyed by Gmail id and updated in place, never duplicated. The
database keeps each message's raw Gmail data, so after a parser change you can re-parse
everything offline with `uv run scripts/reparse.py`.

### Look at the data

```bash
uv run scripts/inspect_db.py                  # latest emails, one line each
uv run scripts/inspect_db.py --stats          # inbox profile: tabs, senders, threads, lengths
uv run scripts/inspect_db.py --id MSG_ID      # one email's full cleaned text
uv run scripts/inspect_db.py --thread THREAD_ID
```

### How emails are cleaned

`parsing.py` decodes each MIME part with its declared charset, prefers the HTML body, and removes
quoted replies structurally (Gmail, Apple Mail and Outlook quote containers) before converting to
text. It then removes remaining quotes with line rules ("On … wrote:", `>` lines, Outlook
"Original Message" headers) and signatures (`-- ` delimiter, "Sent from my iPhone"). The rules
favour precision: when unsure, text is kept. Forwarded messages are kept, because the forwarded
content is usually the point.

### Classify with the local LLM (Phase 2)

```bash
uv run scripts/classify.py            # every email not yet processed by this model + prompt
uv run scripts/classify.py --limit 10
uv run scripts/classify.py --stats    # JSON failure rate, latency, category counts
```

Each email gets one LLM call returning JSON constrained to a Pydantic schema: a short reason, a
category, a confidence, and which display functions to use (summary, events, action items,
thread view). Invalid output is retried once with the validation error, then falls back to
`show_plain`. Predictions are keyed by model and prompt (version label + hash of the rendered
prompt), so changing either re-processes everything, and an interrupted run resumes.

### The web app (Phase 3)

```bash
uv run scripts/serve.py              # http://localhost:8000 (only reachable from this Mac)
```

- **Sign in:** the first page links your Gmail with Google's own sign-in page (read-only
  access). **Each Google account gets its own private inbox**, so two people's mail never
  mixes: the first account uses `data/inbox.db` and `token.json`; any other account gets
  `data/profiles/<email>/`. Switch accounts, or add one, from the gear menu next to your
  address. Anyone else who signs in must first be added as a test user in Google Cloud (OAuth
  consent screen → Test users), with their consent.
- **Overview:** what needs your attention, upcoming events and current to-dos, plus a count and
  the top senders for every other category.
- **Category inboxes:** one row per thread from the last 14 days by default (7, 30, 90 days or
  everything from the sidebar), with search and `j`/`k` to move. Each email shows the model's
  summary, events and to-dos, then the **original email** as the sender designed it. The HTML is
  cleaned first (no scripts, forms or iframes), shown in a sandboxed frame, and remote images
  (which are often trackers) stay blocked until you press **Load images**. **Gmail** opens the
  same email in Gmail. Change the category with the dropdown: corrections are saved as labels.
- **Label emails:** unlabeled emails one at a time, without the model's guess. Keys `1`–`6`
  choose a category, `S` skips, `U` undoes. Emails the model thinks are rare come first.

Each labeled email is assigned to train/val/test by a seeded hash of its thread id. See
[docs/decisions.md](docs/decisions.md) for why.

To work on the web app with live reload, run the API (`uv run scripts/serve.py`) and, in a
second terminal, `npm --prefix web run dev`, then open http://localhost:5173.

`uv run scripts/sync.py` syncs the first account; `--account EMAIL` syncs another account
that has signed in once in the web app. To run the app against a copy of the database, point it
at another config: `INBOX_TRIAGE_CONFIG=/path/to/config.yaml uv run scripts/serve.py --port 8001`.

### Evaluate (Phase 4)

Label emails first (the test split needs ≥150 labels for trustworthy numbers), then:

```bash
uv run evals/build_test_set.py                 # labels per split and category, warnings
uv run evals/build_test_set.py --freeze        # write data/test_set_<version>.json
uv run evals/run_eval.py --list                # predictors with stored predictions
uv run evals/run_eval.py -p llm -p baseline:gmail_tab -p baseline:majority
uv run evals/run_eval.py --compare llm hybrid  # paired: McNemar + bootstrap of the difference
uv run evals/self_agreement.py                 # Cohen's kappa of my own re-labels
```

Reports (accuracy, macro-F1, cost-weighted error, each with a 95% bootstrap CI, per-class
scores, confusion matrix and misclassified examples) are written to `evals/reports/`.

### Train the classifier (Phase 5)

```bash
uv run scripts/train_classifier.py --mode distilled --dry-run   # show the training data
uv run scripts/train_classifier.py --mode distilled             # LLM labels + hand labels
uv run scripts/train_classifier.py --mode supervised            # hand labels only
```

Fine-tunes `distilbert-base-multilingual-cased` on the Apple GPU. Emails in test-split threads
are never used for training, even with LLM labels. The model and `metadata.json` go to
`models/<name>/`, and its predictions are stored like any other predictor's.

### Hybrid pipeline (Phase 6)

```bash
uv run scripts/hybrid.py            # every email not yet processed by this classifier + LLM
uv run scripts/hybrid.py --stats    # routes taken, latency
```

The classifier picks every category in milliseconds. The LLM is only called for emails that need
extraction (`important`, `school`, `events`), long threads, when the classifier's confidence is
below 0.6, or when the email might be important although the classifier says otherwise (some
probability of `important`, Gmail's Primary tab, or no unsubscribe header). In the last two cases
the LLM decides the category. Settings are under `hybrid:` in `config.yaml`.

### Retrain from corrections (Phase 7)

```bash
uv run scripts/retrain.py           # train on all labels, promote only if not worse on test
uv run scripts/retrain.py --status  # trained models; * marks the current one
uv run scripts/retrain.py --promote NAME   # re-check a trained model, e.g. after labeling
```

Corrections made in the web app are saved as labels, so they are part of the next retrain.
A new model replaces the current one only if its test macro-F1 is at least as good. Until there
are enough test labels, the validation emails decide instead and the promotion is marked
provisional. Each run writes `models/<name>/retrain.md`.

### Run the tests

```bash
uv run pytest
```

## Project structure

```
config.yaml              # all tunable settings: model, categories, paths, batch sizes
src/inbox_triage/
  config.py              # typed config loader
  gmail_client.py        # read-only Gmail API access
  parsing.py             # MIME/HTML → clean text, quote and signature stripping
  db.py                  # SQLite schema and queries
  schemas.py             # Pydantic models for LLM output and display functions
  llm.py                 # prompt, few-shot examples, Ollama call with validation + retry
  pipeline.py            # fetch → parse → store → classify
  labels.py              # train/val/test splits, labels, labeling queue
  evaluation/            # Phase 4: metrics, predictors and baselines, reports
  classifier/            # Phase 5: dataset building, training, inference, model registry
  hybrid.py              # Phase 6: classifier category + LLM where needed
  retrain.py             # Phase 7: retrain on corrections, promote if not worse
  sync.py                # fetch + triage, shared by the script and the web app
  profiles.py            # one database + token per Google account
  email_html.py          # original email HTML, sanitized, with remote images blocked
  api/                   # FastAPI JSON API and sign-in for the web app
web/                     # React + TypeScript web app (Vite, Tailwind)
docs/decisions.md        # design decisions and open questions
evals/                   # Phase 4: test-set status, eval runner, reports (gitignored)
scripts/                 # command-line entry points
tests/                   # pytest suite (synthetic data only, never real email)
data/, models/           # local only, gitignored
```
