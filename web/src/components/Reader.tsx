import clsx from "clsx";
import { CalendarDays, ExternalLink, MapPin, Paperclip, Sparkles, X } from "lucide-react";
import { useState } from "react";
import type { EmailDetail } from "../lib/api";
import { dueLabel, eventWhen, fileSize, longDate } from "../lib/format";
import { useEmail, useMeta, useSetLabel, useSetTodo } from "../lib/hooks";
import { EmailFrame } from "./EmailFrame";
import { Avatar, CategoryPicker, Loading } from "./ui";

function AiPanel({ email }: { email: EmailDetail }) {
  const p = email.prediction;
  const setTodo = useSetTodo();
  if (!p) return null;
  const hasExtras = p.summary || p.events.length > 0 || p.todos.length > 0;
  if (!hasExtras && !p.reason) return null;
  return (
    <div className="mb-5 rounded-xl border border-indigo-100 bg-gradient-to-b from-indigo-50/70 to-white p-4">
      <div className="flex items-start gap-2.5">
        <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-indigo-500" />
        <div className="min-w-0 flex-1 space-y-3">
          {p.summary ? (
            <p className="text-sm leading-relaxed text-zinc-800">{p.summary}</p>
          ) : (
            <p className="text-sm text-zinc-600">{p.reason}</p>
          )}
          {p.events.length > 0 && (
            <div className="space-y-1.5">
              {p.events.map((ev) => {
                const w = eventWhen(ev.start, ev.end);
                return (
                  <div key={ev.id} className="flex items-center gap-3 rounded-lg bg-white px-3 py-2 ring-1 ring-zinc-200">
                    <CalendarDays className="h-4 w-4 text-violet-500" />
                    <div className="min-w-0 text-sm">
                      <p className="font-medium text-zinc-800">{ev.title}</p>
                      <p className="text-xs text-zinc-500">
                        {w.day}
                        {w.time && ` · ${w.time}`}
                        {ev.location && (
                          <>
                            {" · "}
                            <MapPin className="inline h-3 w-3" /> {ev.location}
                          </>
                        )}
                      </p>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          {p.todos.length > 0 && (
            <div className="space-y-1">
              {p.todos.map((t) => {
                const due = dueLabel(t.due_date);
                return (
                  <label key={t.id} className="flex cursor-pointer items-center gap-2.5 text-sm">
                    <input
                      type="checkbox"
                      checked={t.done}
                      onChange={(e) => setTodo.mutate({ id: t.id, done: e.target.checked })}
                      className="h-4 w-4 rounded border-zinc-300 accent-indigo-600"
                    />
                    <span className={clsx("flex-1", t.done && "text-zinc-400 line-through")}>{t.task}</span>
                    {due && <span className={clsx("text-xs", due.overdue && !t.done ? "text-rose-600" : "text-zinc-500")}>{due.text}</span>}
                  </label>
                );
              })}
            </div>
          )}
          <p className="text-[11px] text-zinc-400">
            {p.route_note}
            {p.confidence !== null && ` · ${Math.round(p.confidence * 100)}% sure`}
            {p.summary && p.reason && ` · ${p.reason}`}
          </p>
        </div>
      </div>
    </div>
  );
}

export function Reader({ emailId, onClose }: { emailId: string; onClose?: () => void }) {
  const { data: email, isLoading, error } = useEmail(emailId);
  const meta = useMeta();
  const setLabel = useSetLabel();
  const [threadIndex, setThreadIndex] = useState<number | null>(null);

  if (isLoading) return <Loading />;
  if (error || !email) return <p className="p-6 text-sm text-rose-600">Couldn't load this email.</p>;

  const category = email.label ?? email.prediction?.category ?? "updates";
  const shownId = threadIndex !== null ? email.thread[threadIndex]?.id ?? email.id : email.id;

  return (
    <article className="mx-auto max-w-4xl px-6 py-5 xl:px-8">
      <div className="mb-3 flex flex-wrap items-center justify-end gap-2">
        <div className="flex shrink-0 items-center gap-2">
          <CategoryPicker
            value={category}
            labeled={email.label !== null}
            categories={meta.data?.categories.map((c) => c.name) ?? []}
            onChange={(c) => setLabel.mutate({ id: email.id, category: c })}
            disabled={setLabel.isPending}
          />
          <a
            href={email.gmail_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-sm font-medium text-zinc-700 shadow-sm hover:bg-zinc-50"
            title="Open this email in Gmail (reply, archive, …)"
          >
            <ExternalLink className="h-3.5 w-3.5" /> Gmail
          </a>
          {onClose && (
            <button type="button" onClick={onClose} className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700" title="Close">
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>
      <h1 className="mb-4 text-xl font-semibold leading-snug tracking-tight text-zinc-900">{email.subject}</h1>

      <div className="mb-5 flex items-center gap-3">
        <Avatar name={email.sender} email={email.sender_email} size="lg" />
        <div className="min-w-0 flex-1 text-sm">
          <p className="truncate">
            <span className="font-semibold text-zinc-900">{email.sender}</span>{" "}
            <span className="text-zinc-500">&lt;{email.sender_email}&gt;</span>
          </p>
          <p className="truncate text-xs text-zinc-500">to {email.to.length ? email.to.join(", ") : "me"}</p>
        </div>
        <p className="shrink-0 text-xs text-zinc-500">{longDate(email.date)}</p>
      </div>

      <AiPanel email={email} />

      {email.thread.length > 1 && (
        <div className="mb-4 flex flex-wrap gap-1.5">
          {email.thread.map((m, i) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setThreadIndex(i)}
              className={clsx(
                "rounded-full px-2.5 py-1 text-xs ring-1",
                m.id === shownId ? "bg-zinc-900 text-white ring-zinc-900" : "bg-white text-zinc-600 ring-zinc-200 hover:bg-zinc-50",
              )}
              title={m.snippet}
            >
              {m.mine ? "You" : m.sender} ·{" "}
              {new Date(m.date).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}
            </button>
          ))}
        </div>
      )}

      <EmailFrame emailId={shownId} />

      {email.attachments.length > 0 && (
        <div className="mt-4 flex flex-wrap gap-2">
          {email.attachments.map((a) => (
            <a
              key={a.filename}
              href={email.gmail_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2 text-xs text-zinc-700 hover:bg-zinc-50"
              title="Open in Gmail to download"
            >
              <Paperclip className="h-3.5 w-3.5 text-zinc-400" />
              <span className="max-w-56 truncate font-medium">{a.filename}</span>
              <span className="text-zinc-400">{fileSize(a.size)}</span>
            </a>
          ))}
        </div>
      )}
    </article>
  );
}
