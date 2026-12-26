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

## Phase 4: evaluation

- **Macro-F1 is the headline metric**, with accuracy and a cost-weighted error next to it.
  Accuracy alone would reward predicting `low_priority` for everything in an inbox like this.
  Macro-F1 skips classes absent from the test labels, rather than counting them as 0.
- **Cost-weighted error:** missing an important email (`read_first`/`needs_action` predicted as
  anything unimportant) costs 5, a false alarm costs 1, other mistakes 1. The weights are in
  `config.yaml` and printed in every report.
- **Every number has a 95% percentile bootstrap CI** (2,000 resamples, fixed seed). With ~150
  test emails, differences of a few points are usually noise, and the CIs make that visible.
- **Comparisons are paired:** exact McNemar on per-email correctness plus a paired bootstrap of
  the metric difference, computed only on emails both predictors cover.
- **Two free baselines** set the floor: Gmail's own tab (Promotions/Social/Forums →
  `low_priority`, Updates/Primary → `fyi`) and the majority class of the *train* labels.
- **Reports record the data version** (hash of the labels used) and the git commit (`-dirty` if
  the tree had changes), so numbers can be traced back to their inputs.
- **The test set is frozen with `evals/build_test_set.py --freeze`**, which writes the test email
  ids and labels to `data/test_set_<version>.json`.

## Phase 5: classifier

- **`distilbert-base-multilingual-cased`** instead of the plan's English-only
  `distilbert-base-uncased`, because the inbox has Korean email. 135M parameters, fine on MPS.
- **Input is `From: … Subject: … body`**, body cut at 2,000 characters and 256 tokens. Sender
  and subject carry most of the signal for automated mail.
- **A plain PyTorch training loop** instead of the HF `Trainer` and `datasets`: fewer moving
  parts on MPS, and easy to add per-example weights (teacher labels can be down-weighted with
  `teacher_weight`) and square-root inverse class weights.
- **Early stopping on hand-labeled val macro-F1.** In distilled mode, if there are fewer than
  `min_hand_val` hand-labeled val emails, teacher labels on val threads are added, and the
  metadata says so (`val_source`).
- **Test-split threads are never trained on, even with teacher labels.** The split is decided by
  thread hash for every email, labeled or not, so an LLM label on a test-thread email can't leak
  into training.
- **Teacher = the stored LLM predictions** (`--teacher` takes any predictor spec). A hand label
  always beats the teacher label for the same email.

## Phase 6: hybrid pipeline

- **The classifier always picks the category; the LLM is called only when it adds something:**
  categories with things to extract (`needs_action`, `event_info`), threads of 3+ messages (chat
  view and summary), or classifier confidence below 0.6 (then the LLM's category is used).
  Everything is set in `hybrid:` in `config.yaml`.
- **Stored LLM answers are reused** (temperature 0, same model and prompt → same answer), but
  their original latency is still counted, so speed comparisons stay honest.
- **The route taken is stored per prediction** (`extra_json`), so the eval can break quality and
  speed down by route.

## Phase 7: feedback loop

- **Dashboard corrections are already labels**, so they join the training pool with no extra
  step. `scripts/retrain.py` trains a new model on the current pool.
- **Promotion is gated on the test set:** the new model replaces the current one only if its
  test macro-F1 is not lower (configurable `tolerance`). The first model ever trained becomes
  current automatically.
- **Before there are enough test labels** (`min_test_labels`), both models are compared on the
  validation emails instead, and the promotion is marked *provisional*. Neither model trained on
  val threads (splits come from thread hashes), so this is fair, but with teacher-only val labels
  it measures agreement with the LLM, not correctness. Without this fallback, the first weak
  model (114 training emails) would have stayed current until the owner labeled ~100 test
  emails. `scripts/retrain.py --promote NAME` re-checks an already trained model.
- **The current model is a pointer file** (`models/current.json`, with the reason it was
  promoted). Old models are kept, so a bad promotion is reverted by editing one line.
- Caveat: gating every retrain on the same test set slowly overfits model *selection* to it.
  For a personal tool with occasional retrains this is acceptable; refreeze a new test set if
  retrains become frequent.

## Categories v2: topic tabs (2026-12-26)

- **Why the change:** a profile of 1,001 received emails showed the plan's priority categories
  don't fit this inbox: about 50% promotions, 17% job alerts, 12% social notifications, and only
  5–8% that matters. `read_first` had 14 emails, and priority alone made every tab a mix.
- **New set (one per email, one dashboard tab each):** `important`, `school`, `events`,
  `social`, `updates`, `promotions`. Action is handled separately: the Schedule and To-dos tabs
  collect extracted events and tasks from any category, and cards show 📅/☑️ badges.
- **Owner's decisions:** job search is not done through this account, so job alerts fold into
  `updates`. Anything that gives useful information is `updates`; `promotions` is only active
  advertising (so the bank's daily exchange-rate mail is `updates`). `events` gets its own tab,
  small here but useful for inboxes subscribed to concert or sports notifications.
- **Tie-breaks in the prompt:** about the owner personally beats topic (→ `important`); selling
  beats topic (→ `promotions`); job matches are `updates` however well they fit; school events
  stay in `school`.
- **Extraction:** announcements of upcoming shows are categorized `events` but should not add
  Schedule entries unless the owner booked or was invited. A spot check of 6 announcement emails
  went from 6 with extracted events to 2 after making this explicit; the rest is left to labels.
- **Consequences:** `prompt_version` v2; `fallback_category` → `updates`; the protected class in
  eval is `important`; the hybrid calls the LLM for `important`, `school` and `events`. The
  Gmail-tab baseline now maps Primary → `important`, Social/Forums → `social`. Config validation
  rejects category references that don't exist. Models trained on the old categories are kept
  but ignored, so the first model trained on v2 is promoted automatically.

## First evaluation against hand labels (2026-12-26)

- **Labels:** 514 hand labels (train 294, val 63, test 157). Test: promotions 64, updates 48,
  social 28, important 9, events 8, school 0 (the owner labeled every LLM "school" email as
  promotions or updates: grad-school recruiting is selling).
- **Labeling bug:** the labeling page recomputed the front of the queue on each click while a
  classify run re-sorted it, so some labels landed on the wrong email (fixed in `3540ce7`).
  Labels saved within 15 s of their email's prediction agree with the LLM 37% of the time
  versus 89% otherwise; on test, 26 such labels agree 19%. Results are reported on all 157 test
  labels and on the 131 "clean" ones; the owner chose to keep the suspect labels for now.
- **Training:** the 5-epoch cap stopped training while val macro-F1 was still rising; 10 epochs
  (early stopping, patience 2) raised distilled test macro-F1 from 0.553 to 0.611.

| Predictor (clean test, n=131) | Accuracy | Macro-F1 | Cost-weighted error | Important recall |
|---|---|---|---|---|
| LLM (qwen3:8b, prompt v2) | 81.7% | 83.6% | 0.183 | 7/7 |
| Hybrid (supervised + LLM) | 80.2% | 76.1% | 0.351 | 2/7 |
| Classifier, supervised | 78.6% | 65.3% | 0.397 | 1/7 |
| Classifier, distilled | 77.9% | 66.8% | 0.405 | 1/7 |
| Gmail-tab baseline | 79.4% | 63.8% | 0.298 | 4/7 |

(All 157 test labels: LLM 71.3% / 72.8% macro-F1, hybrid 73.9% / 70.9%.)

- **Reading:** the LLM is clearly best on the classes that matter; accuracy alone barely
  separates anything from Gmail's own tabs because promotions and updates dominate. The
  classifiers have 10 important training examples and miss almost all important mail with high
  confidence, so the hybrid's confidence routing doesn't send those emails to the LLM. LLM vs
  hybrid accuracy is not significantly different (McNemar p = 0.82), but the cost-weighted error
  roughly doubles. The tiny important/events supports make every per-class number very noisy.
- **Next:** route to the LLM by the classifier's probability of `important` (cost-sensitive
  routing) and/or Gmail's Primary tab, not only its top-class confidence (done, next section);
  more important examples (targeted fetch). Any prompt change for the grad-school-recruiting confusion must be
  checked on train/val, not on these test errors.

## Hybrid routing: "might be important" checks (2026-12-26)

- **Problem:** the hybrid sent an email to the LLM only when the classifier's top-class
  confidence was low, but the classifier (10 important training examples) misses important mail
  *confidently*, so the hybrid caught 2/7 important test emails.
- **Fix:** a new route, `llm_protect`. If the classifier picks a non-important category but the
  email might be important, the LLM decides the category. Signals: the classifier's probability
  of an important category ≥ `protect_threshold` (0.1), Gmail's Primary tab, or no
  `List-Unsubscribe` header (personal and transactional mail: payments, security alerts, login
  codes). The unsubscribe signal is model-free, so it survives retraining and other inboxes.
- **Chosen on validation only** (155 val-split emails, 5 important by hand label): the
  probability alone at 0.1 sent 3/5 to the LLM; adding Primary tab and no-unsubscribe sent
  5/5, raising LLM calls from 42 to 53 of 155. Five positives is thin evidence.
- **Hybrid model names include a hash of the routing settings** (`…+routing-8f2b87`), so a
  routing change starts a new run instead of being skipped as already processed.

| Clean test (n=131) | Accuracy | Macro-F1 | Cost-weighted error | Important recall | Mean latency |
|---|---|---|---|---|---|
| LLM only | 81.7% | 83.6% | 0.183 | 7/7 | 5.5 s |
| Hybrid, old routing | 80.2% | 76.1% | 0.351 | 2/7 | 1.5 s |
| Hybrid, new routing | 84.7% | 86.5% | 0.153 | 7/7 | 2.1 s |

(All 157 test labels: new hybrid 73.9% accuracy, 74.0% macro-F1.) The new hybrid calls the LLM
for 28% of emails. Against the LLM alone the accuracy difference is +3.1 points
[−2.3, +8.4], McNemar p = 0.39: as good as the LLM, not demonstrably better, at 2.6× less
compute per email.

## Web app replaces Streamlit (2026-12-26)

The Streamlit UI was hard to navigate and flattened emails into Markdown, which broke the layout
of most real (HTML) email. It is replaced by a React app served by a small FastAPI server.

- **Local only.** The server listens on 127.0.0.1 and rejects any other `Host` header (guards
  against DNS rebinding). Every request that changes data needs an `X-Inbox-Triage: 1` header,
  which a cross-site form or image can't send, so other websites can't label or sync for you.
  No email content leaves the machine: the browser talks only to localhost.
- **Fewer emails on screen.** Lists show one row per thread, from the last 14 days by default
  (changeable), 40 at a time. Labelling and evaluation still use every stored email.
- **Original email, rendered safely.** Instead of converting HTML to text, the server cleans the
  sender's HTML (drops scripts, iframes, forms, event handlers, `javascript:` links; links open
  in a new tab) and the app shows it in a sandboxed iframe that may not run scripts, under a
  Content-Security-Policy of `default-src 'none'`. Remote images are blocked until the user
  clicks "Load images", because many are tracking pixels that tell the sender you opened it.
  Inline (`cid:`) images are fetched through the Gmail API. Wide newsletters are scaled to fit.
- **Embedding Gmail itself isn't possible:** Gmail forbids being shown in a frame
  (`X-Frame-Options`). The closest option is a "Gmail" button that opens the same message in
  Gmail (`#all/<message id>`, with `authuser` set to the signed-in account).
- **Sign in from the browser.** The login page uses the same Desktop OAuth client with a
  loopback redirect (`http://localhost:8000/api/auth/callback`) and PKCE, so no new Google Cloud
  setup was needed. The scope stays read-only.
- **One profile per Google account.** Each database records its account in a `meta` table.
  The first account keeps the configured paths (so the scripts and evals still use it); any
  other account that signs in gets `data/profiles/<email>/` with its own database and token.
  The app shows one account at a time and switches between accounts that have signed in. A
  first version refused other accounts outright, which made adding a family member's inbox
  fail; separate profiles keep the "mail never mixes" guarantee without that. Trained models
  are shared (they contain no email); predictions and labels stay in each profile's database.
  Evaluation still reads only the first account's labels.
- **SQLite in WAL mode** with a 15 s busy timeout, because a background sync now writes while
  the app reads.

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
