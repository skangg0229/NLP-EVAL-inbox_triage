# Design decisions

Judgment calls made while building, with the reasoning, so they can be reviewed and revisited.
Newest phase last.

## Phase 1: fetching and parsing

- **Fetch scope:** `in:inbox`, 200 most recent messages, plus every message in their threads.
- **Raw storage:** each message's full Gmail API JSON is kept, so parser fixes only need
  `scripts/reparse.py`, never a re-fetch. `parser_version` on each row records which parser ran.
- **Incremental fetch:** a thread is skipped when all of its listed messages are already stored.
  `--refresh` re-fetches everything (e.g. to update labels such as UNREAD).
- **Rate limits:** Gmail's quota is per user per minute. Besides googleapiclient's short retries,
  the client waits 15–60 s and retries up to 5 times.
- **HTML first:** quoted replies are removed structurally from HTML (Gmail, Apple Mail, Outlook
  containers) before falling back to line heuristics. Hidden preheader text is dropped (it
  duplicated the first line of most marketing emails). Forwarded content is kept.

## Phase 2: prompted LLM

- **Flat output schema instead of a function-call list.** The model fills fixed fields
  (`reason`, `category`, `confidence`, `show_as_thread`, `summary`, `events`, `action_items`);
  code converts them into the display-function list from the plan. Flat, all-required fields are
  easier for an 8B model and map onto a JSON schema for constrained decoding (`format=`).
- **`reason` is generated first**, so the model justifies before choosing a category (a cheap
  form of chain-of-thought with thinking mode off).
- **The summary is produced in the same call** (as `summarize.args.summary`) rather than a second
  LLM call, to keep one call per email.
- **Ollama ignores regex `pattern`** in the schema (observed: it produced `19:00:00` where the
  pattern allowed only `HH:MM`). Dates are validated by Pydantic; invalid output triggers the one
  retry with the error message.
- **Prompt identity = `prompt_version` + hash of the rendered prompt.** Results can't silently
  mix prompts if the label isn't bumped. A new prompt or model re-processes all emails; an
  interrupted run resumes.
- **Few-shot examples are synthetic**, never real emails, so nothing can leak into the test set.
- **The Gmail tab (Promotions/Updates/…) is not given to the LLM.** It's kept as a free baseline
  predictor for Phase 4 instead.
- **No prompt tuning by eye on real emails.** Early outputs show social-network notifications
  labeled `fyi` despite a rule saying they are `low_priority`. Fixing that by looking at
  real emails would leak test-set information into the prompt. Prompt changes should be judged
  on the labeled validation split once it exists.
- **Invalid output after the retry** is stored with `valid = 0`, the configured
  `fallback_category` (fyi) and `show_plain`, so every email still appears in the UI and the
  failure rate is measurable.

## Phase 3: UI and labeling

- **Split assignment by seeded hash of the thread id**, at label time (55% train / 15% val /
  30% test). Splits never depend on the label or on who picked the email, emails in one thread
  share a split, and the assignment is reproducible from the seed.
- **Labeling queue puts emails predicted as rare categories first.** Without this, labeling
  would be ~95% low-priority mail and rare classes would have almost no examples. It changes
  which emails get labeled, but equally for train and test. Caveat for Phase 4: the labeled
  test set will be richer in rare classes than the real inbox, so report macro-F1 and also
  reweight to the natural class distribution where it matters.
- **The LLM's suggestion is hidden while labeling** (toggle in the sidebar, default off, never
  shown for test emails): seeing it would bias labels toward the model and inflate its score.
- **Every label is also appended to `label_history`**, including later re-labels, for the
  self-agreement check in Section 8 of the plan.
- **Dashboard corrections are labels too** (`source = 'dashboard'`). Note that an email corrected
  on the dashboard was seen *with* the LLM's guess, unlike labeling mode. Phase 4 can report
  results on labeling-mode labels only if this matters.

## Open questions for the owner

1. **The inbox is ~98% automated mail** (200 most recent: 51% Promotions, 42% Updates, 5.5%
   Social, 1.5% Primary; 91% have an unsubscribe header; 99% of threads are one message; no
   human-written emails). `read_first` and chat-bubble threads will be nearly empty. Options:
   keep the plan's categories, redefine them for an automated-mail inbox (e.g. job search,
   finance/accounts, shopping, social, school), or add a personal mail account.
2. **Job-alert digests** (~20% of the sample) — low priority, or their own category given an
   active job search?
3. **Korean-language email** is present. `distilbert-base-uncased` is English-only; Phase 5
   should probably use a multilingual encoder (e.g. `distilbert-base-multilingual-cased` or
   `xlm-roberta-base`).
4. **Test set size:** the plan asks for ≥150 hand-labeled test emails stratified across
   categories. With 30% of labels going to test, that needs ~500 labels, and rare classes need a
   bigger pool than 200 emails. Fetching 1,000–2,000 emails (needed for Phase 5b anyway) would
   help.
