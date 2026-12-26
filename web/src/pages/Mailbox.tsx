import clsx from "clsx";
import { CalendarDays, Check, Inbox, MessagesSquare, Search, SquareCheck } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router";
import { Reader } from "../components/Reader";
import { Avatar, Empty, Loading, Spinner } from "../components/ui";
import type { EmailRow } from "../lib/api";
import { categoryLabel, categoryStyle } from "../lib/categories";
import { shortDate } from "../lib/format";
import { useEmailList, useMeta } from "../lib/hooks";
import { DAY_OPTIONS, useSettings } from "../lib/settings";

function Row({ row, active, onClick }: { row: EmailRow; active: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={clsx(
        "group flex w-full gap-3 border-b border-zinc-100 px-4 py-3 text-left transition",
        active ? "bg-indigo-50/80" : "hover:bg-zinc-50",
      )}
    >
      <Avatar name={row.sender} email={row.sender_email} />
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <p className="min-w-0 flex-1 truncate text-sm font-semibold text-zinc-900">{row.sender}</p>
          {row.labeled && (
            <span title="You labeled this email">
              <Check className="h-3 w-3 shrink-0 text-emerald-600" />
            </span>
          )}
          <p className="shrink-0 text-[11px] tabular-nums text-zinc-400">{shortDate(row.date)}</p>
        </div>
        <p className="truncate text-[13px] text-zinc-800">{row.subject}</p>
        <p className="line-clamp-1 text-xs text-zinc-500">{row.summary ?? row.snippet}</p>
        {(row.has_event || row.has_todo || row.thread_size > 1) && (
          <div className="mt-1.5 flex items-center gap-2 text-[11px] text-zinc-500">
            {row.has_event && (
              <span className="inline-flex items-center gap-1 text-violet-600">
                <CalendarDays className="h-3 w-3" /> Event
              </span>
            )}
            {row.has_todo && (
              <span className="inline-flex items-center gap-1 text-indigo-600">
                <SquareCheck className="h-3 w-3" /> To-do
              </span>
            )}
            {row.thread_size > 1 && (
              <span className="inline-flex items-center gap-1">
                <MessagesSquare className="h-3 w-3" /> {row.thread_size}
              </span>
            )}
          </div>
        )}
      </div>
    </button>
  );
}

export function Mailbox() {
  const { category = "important", emailId } = useParams();
  const navigate = useNavigate();
  const meta = useMeta();
  const { days } = useSettings();
  const [input, setInput] = useState("");
  const [q, setQ] = useState("");
  useEffect(() => {
    const t = setTimeout(() => setQ(input), 250);
    return () => clearTimeout(t);
  }, [input]);
  useEffect(() => setInput(""), [category]);

  const list = useEmailList(category, q);
  const rows = useMemo(() => list.data?.pages.flatMap((p) => p.items) ?? [], [list.data]);
  const total = list.data?.pages[0]?.total ?? 0;
  const s = categoryStyle(category);
  const Icon = s.icon;
  const description = meta.data?.categories.find((c) => c.name === category)?.description;
  const period = DAY_OPTIONS.find((o) => o.value === days)?.label.toLowerCase() ?? "";

  // Keyboard: j/k move through the list.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT" || e.metaKey || e.ctrlKey) return;
      if (e.key !== "j" && e.key !== "k") return;
      const i = rows.findIndex((r) => r.id === emailId);
      const next = rows[e.key === "j" ? i + 1 : Math.max(0, i - 1)];
      if (next) navigate(`/inbox/${category}/${next.id}`);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [rows, emailId, category, navigate]);

  return (
    <div className="flex h-full min-w-0 flex-1">
      <section className="flex h-full w-[330px] shrink-0 flex-col border-r border-zinc-200 bg-white xl:w-[380px]">
        <header className="border-b border-zinc-100 px-4 pb-3 pt-4">
          <div className="flex items-center gap-2">
            <div className={clsx("rounded-lg p-1.5", s.soft)}>
              <Icon className={clsx("h-4 w-4", s.text)} />
            </div>
            <h1 className="flex-1 text-base font-semibold">{categoryLabel(category)}</h1>
            <span className="text-xs text-zinc-400">{total} · {period}</span>
          </div>
          {description && <p className="mt-1.5 line-clamp-2 text-xs text-zinc-500" title={description}>{description}</p>}
          <div className="relative mt-3">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={`Search ${categoryLabel(category).toLowerCase()}…`}
              className="w-full rounded-lg border border-zinc-200 bg-zinc-50 py-1.5 pl-8 pr-3 text-sm outline-none placeholder:text-zinc-400 focus:border-indigo-300 focus:bg-white focus:ring-2 focus:ring-indigo-100"
            />
          </div>
        </header>
        <div className="scroll-thin flex-1 overflow-y-auto">
          {list.isLoading ? (
            <Loading />
          ) : rows.length === 0 ? (
            <Empty icon={<Inbox className="h-5 w-5" />} title={q ? "No matches" : "Nothing here"}>
              {q ? "Try another search." : `No ${categoryLabel(category).toLowerCase()} emails in the ${period}.`}
            </Empty>
          ) : (
            <>
              {rows.map((r) => (
                <Row key={r.id} row={r} active={r.id === emailId} onClick={() => navigate(`/inbox/${category}/${r.id}`)} />
              ))}
              {list.hasNextPage && (
                <div className="p-3">
                  <button
                    type="button"
                    onClick={() => list.fetchNextPage()}
                    disabled={list.isFetchingNextPage}
                    className="flex w-full items-center justify-center gap-2 rounded-lg py-2 text-sm font-medium text-zinc-600 hover:bg-zinc-100"
                  >
                    {list.isFetchingNextPage && <Spinner className="h-4 w-4" />}
                    Show more ({total - rows.length} left)
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      </section>
      <section className="scroll-thin h-full min-w-0 flex-1 overflow-y-auto bg-zinc-50">
        {emailId ? (
          <Reader key={emailId} emailId={emailId} />
        ) : (
          <Empty icon={<Inbox className="h-5 w-5" />} title="Select an email to read">
            Tip: press <kbd>j</kbd> and <kbd>k</kbd> to move through the list.
          </Empty>
        )}
      </section>
    </div>
  );
}
