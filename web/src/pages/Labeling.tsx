import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { PartyPopper, SkipForward, Undo2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { EmailFrame } from "../components/EmailFrame";
import { Avatar, Empty, Loading } from "../components/ui";
import { api } from "../lib/api";
import { categoryLabel, categoryStyle } from "../lib/categories";
import { longDate } from "../lib/format";
import { useEmail, useMeta, usePredictor } from "../lib/hooks";

/** One email at a time, keys 1–6 to label. The model's guess is never shown: seeing it would
 * nudge labels toward the model and inflate its measured accuracy. */
export function Labeling() {
  const meta = useMeta();
  const predictor = usePredictor();
  const qc = useQueryClient();
  const [skipped, setSkipped] = useState<string[]>([]);
  const [history, setHistory] = useState<string[]>([]);
  const [session, setSession] = useState(0);
  const [toast, setToast] = useState<string | null>(null);
  const shownAt = useRef(Date.now());

  const next = useQuery({
    queryKey: ["labeling-next", predictor, skipped],
    queryFn: () => api.nextToLabel(predictor, skipped),
    refetchOnWindowFocus: false,
  });
  const emailId = next.data?.email_id ?? undefined;
  const email = useEmail(emailId);
  const categories = meta.data?.categories ?? [];

  useEffect(() => {
    shownAt.current = Date.now();
  }, [emailId]);

  const flash = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((t) => (t === msg ? null : t)), 1600);
  };

  const label = useCallback(
    async (category: string) => {
      if (!emailId) return;
      const id = emailId; // the email on screen, whatever the queue does meanwhile
      const seconds = Math.round((Date.now() - shownAt.current) / 100) / 10;
      const res = await api.setLabel(id, category, "labeling", seconds);
      setHistory((h) => [...h, id]);
      setSession((n) => n + 1);
      flash(`${categoryLabel(category)} · ${res.split}`);
      qc.invalidateQueries({ queryKey: ["labeling-next"] });
      qc.invalidateQueries({ queryKey: ["meta"] });
    },
    [emailId, qc],
  );

  const undo = useCallback(async () => {
    const last = history[history.length - 1];
    if (!last) return;
    await api.deleteLabel(last);
    setHistory((h) => h.slice(0, -1));
    setSession((n) => Math.max(0, n - 1));
    flash("Undone");
    qc.invalidateQueries({ queryKey: ["labeling-next"] });
  }, [history, qc]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).tagName === "INPUT") return;
      const n = Number(e.key);
      if (n >= 1 && n <= categories.length) label(categories[n - 1].name);
      else if (e.key.toLowerCase() === "s" && emailId) setSkipped((s) => [...s, emailId]);
      else if (e.key.toLowerCase() === "u") undo();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [categories, label, undo, emailId]);

  const labels = next.data?.labels ?? {};
  const totalLabels = Object.values(labels).reduce((a, b) => a + b, 0);

  return (
    <div className="flex h-full min-w-0 flex-1 flex-col">
      <header className="flex items-center gap-6 border-b border-zinc-200 bg-white px-8 py-3">
        <div className="flex-1">
          <h1 className="text-base font-semibold">Label emails</h1>
          <p className="text-xs text-zinc-500">Your labels train the classifier and measure every model. Rare categories come first.</p>
        </div>
        <dl className="flex gap-5 text-xs">
          {[["This session", session], ["Total", totalLabels], ["Test set", labels.test ?? 0], ["Left", next.data?.remaining ?? 0]].map(([k, v]) => (
            <div key={k} className="text-right">
              <dt className="text-zinc-400">{k}</dt>
              <dd className="text-sm font-semibold tabular-nums">{v}</dd>
            </div>
          ))}
        </dl>
      </header>

      <div className="scroll-thin flex-1 overflow-y-auto bg-zinc-50">
        {next.isLoading || (emailId && email.isLoading) ? (
          <Loading />
        ) : !emailId ? (
          <Empty icon={<PartyPopper className="h-5 w-5" />} title="Everything is labeled">
            {skipped.length > 0 && (
              <button type="button" className="text-indigo-600 hover:underline" onClick={() => setSkipped([])}>
                Bring back {skipped.length} skipped
              </button>
            )}
          </Empty>
        ) : email.data ? (
          <article className="mx-auto max-w-4xl px-8 py-6">
            <h2 className="mb-4 text-xl font-semibold tracking-tight">{email.data.subject}</h2>
            <div className="mb-5 flex items-center gap-3">
              <Avatar name={email.data.sender} email={email.data.sender_email} size="lg" />
              <div className="min-w-0 flex-1 text-sm">
                <p className="truncate">
                  <span className="font-semibold">{email.data.sender}</span>{" "}
                  <span className="text-zinc-500">&lt;{email.data.sender_email}&gt;</span>
                </p>
                <p className="text-xs text-zinc-500">{longDate(email.data.date)}</p>
              </div>
            </div>
            <EmailFrame emailId={email.data.id} />
          </article>
        ) : null}
      </div>

      <footer className="border-t border-zinc-200 bg-white px-8 py-3">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-2">
          {categories.map((c, i) => {
            const s = categoryStyle(c.name);
            return (
              <button
                key={c.name}
                type="button"
                disabled={!emailId}
                onClick={() => label(c.name)}
                title={c.description}
                className="flex flex-1 items-center justify-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2.5 text-sm font-medium text-zinc-700 shadow-sm transition hover:border-zinc-300 hover:bg-zinc-50 disabled:opacity-40"
              >
                <kbd>{i + 1}</kbd>
                <span className={clsx("h-2 w-2 rounded-full", s.dot)} />
                {categoryLabel(c.name)}
              </button>
            );
          })}
          <button
            type="button"
            disabled={!emailId}
            onClick={() => emailId && setSkipped((s) => [...s, emailId])}
            className="flex items-center gap-1.5 rounded-lg px-3 py-2.5 text-sm text-zinc-500 hover:bg-zinc-100 disabled:opacity-40"
          >
            <kbd>S</kbd> <SkipForward className="h-4 w-4" /> Skip
          </button>
          <button
            type="button"
            disabled={history.length === 0}
            onClick={undo}
            className="flex items-center gap-1.5 rounded-lg px-3 py-2.5 text-sm text-zinc-500 hover:bg-zinc-100 disabled:opacity-40"
          >
            <kbd>U</kbd> <Undo2 className="h-4 w-4" /> Undo
          </button>
        </div>
      </footer>

      {toast && (
        <div className="pointer-events-none fixed bottom-24 left-1/2 -translate-x-1/2 rounded-lg bg-zinc-900 px-3 py-2 text-sm text-white shadow-lg">
          {toast}
        </div>
      )}
    </div>
  );
}
