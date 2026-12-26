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
| 2 | Prompted LLM pipeline | |
| 3 | Streamlit UI and labeling | |
| 4 | Evaluation harness | |
| 5 | Supervised and distilled classifiers | |
| 6 | Hybrid pipeline | |
| 7 | Feedback loop | |
| 8 | (optional) LoRA fine-tune with MLX | |

## Requirements

- macOS on Apple Silicon (built on an M2 Pro with 16 GB). Other machines may work, but the
  classifier is set up to train on Apple's GPU through PyTorch MPS.
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for environments and dependencies
- [Ollama](https://ollama.com) for running the local LLM

## Setup

### 1. Install the Python environment

```bash
uv sync
```

This creates `.venv/` and installs the exact versions pinned in `uv.lock`.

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

### Run the tests

```bash
uv run pytest
```

## Project structure

```
config.yaml              # all tunable settings: model, categories, paths, batch sizes
src/inbox_triage/
  config.py              # typed config loader
  classifier/            # Phase 5: dataset building, training, inference
  ui/                    # Phase 3: Streamlit app
evals/                   # Phase 4: test set, eval runner, reports (gitignored)
scripts/                 # command-line entry points
tests/                   # pytest suite (synthetic data only, never real email)
data/, models/           # local only, gitignored
```
