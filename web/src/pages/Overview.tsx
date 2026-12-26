import clsx from "clsx";
import { AlertCircle, ArrowRight, CalendarDays, CircleCheck, ListTodo, MapPin } from "lucide-react";
import { Link, useNavigate } from "react-router";
import { Avatar, Card, Empty, Loading } from "../components/ui";
import { categoryLabel, categoryStyle } from "../lib/categories";
import { dueLabel, eventWhen, greeting, shortDate } from "../lib/format";
import { useMeta, useOverview, useSetTodo } from "../lib/hooks";
import { DAY_OPTIONS, useSettings } from "../lib/settings";

export function Overview() {
  const { data, isLoading } = useOverview();
  const meta = useMeta();
  const { days } = useSettings();
  const navigate = useNavigate();
  const setTodo = useSetTodo();
  const period = DAY_OPTIONS.find((o) => o.value === days)?.label.toLowerCase() ?? "";
  if (isLoading || !data) return <Loading />;

  const important = meta.data?.important[0] ?? "important";
  const total = Object.values(data.counts).reduce((a, b) => a + b, 0);
  const nImportant = data.counts[important] ?? 0;
  const others = (meta.data?.categories ?? []).filter((c) => c.name !== important);

  return (
    <div className="scroll-thin h-full flex-1 overflow-y-auto">
      <div className="mx-auto max-w-6xl px-8 py-8">
        <header className="mb-7">
          <p className="text-sm text-zinc-500">
            {new Date().toLocaleDateString([], { weekday: "long", month: "long", day: "numeric" })}
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight">
            {greeting()}
          </h1>
          <p className="mt-1.5 text-sm text-zinc-600">
            {total} emails in the {period}.{" "}
            {nImportant > 0 ? (
              <>
                <span className="font-medium text-rose-600">{nImportant} need your attention</span>
                {data.todo_count > 0 && <>, with {data.todo_count} open to-do{data.todo_count > 1 ? "s" : ""}</>}.
              </>
            ) : (
              "Nothing needs your attention."
            )}
          </p>
        </header>

        <div className="grid gap-5 lg:grid-cols-3">
          <Card
            className="lg:col-span-2"
            title="Needs your attention"
            icon={<AlertCircle className="h-4 w-4 text-rose-500" />}
            action={
              <Link to={`/inbox/${important}`} className="inline-flex items-center gap-1 text-xs font-medium text-zinc-500 hover:text-zinc-900">
                View all <ArrowRight className="h-3 w-3" />
              </Link>
            }
          >
            {data.important.items.length === 0 ? (
              <Empty icon={<CircleCheck className="h-5 w-5" />} title="All clear">
                No important emails in the {period}.
              </Empty>
            ) : (
              <ul className="divide-y divide-zinc-100">
                {data.important.items.map((r) => (
                  <li key={r.id}>
                    <button
                      type="button"
                      onClick={() => navigate(`/inbox/${important}/${r.id}`)}
                      className="flex w-full items-center gap-3 px-4 py-3 text-left hover:bg-zinc-50"
                    >
                      <Avatar name={r.sender} email={r.sender_email} />
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm">
                          <span className="font-semibold text-zinc-900">{r.sender}</span>
                          <span className="text-zinc-400"> · </span>
                          <span className="text-zinc-800">{r.subject}</span>
                        </p>
                        <p className="truncate text-xs text-zinc-500">{r.summary ?? r.snippet}</p>
                      </div>
                      <span className="shrink-0 text-[11px] text-zinc-400">{shortDate(r.date)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </Card>

          <div className="space-y-5">
            <Card
              title="Coming up"
              icon={<CalendarDays className="h-4 w-4 text-violet-500" />}
              action={<Link to="/schedule" className="text-xs font-medium text-zinc-500 hover:text-zinc-900">Schedule</Link>}
            >
              {data.events.length === 0 ? (
                <p className="px-4 py-6 text-center text-sm text-zinc-500">No upcoming events.</p>
              ) : (
                <ul className="divide-y divide-zinc-100">
                  {data.events.slice(0, 5).map((ev) => {
                    const w = eventWhen(ev.start, ev.end);
                    return (
                      <li key={ev.id}>
                        <button
                          type="button"
                          onClick={() => navigate(`/inbox/${ev.category}/${ev.email_id}`)}
                          className="flex w-full items-center gap-3 px-4 py-2.5 text-left hover:bg-zinc-50"
                        >
                          <div className="w-10 shrink-0 rounded-md bg-violet-50 py-1 text-center leading-none">
                            <p className="text-[9px] font-semibold text-violet-600">{w.month}</p>
                            <p className="text-base font-semibold text-violet-900">{w.date}</p>
                          </div>
                          <div className="min-w-0">
                            <p className="truncate text-sm font-medium text-zinc-800">{ev.title}</p>
                            <p className="truncate text-xs text-zinc-500">
                              {w.time ?? "All day"}
                              {ev.location && (
                                <>
                                  {" · "}
                                  <MapPin className="inline h-3 w-3" /> {ev.location}
                                </>
                              )}
                            </p>
                          </div>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </Card>

            <Card
              title="To-dos"
              icon={<ListTodo className="h-4 w-4 text-indigo-500" />}
              action={<Link to="/todos" className="text-xs font-medium text-zinc-500 hover:text-zinc-900">All</Link>}
            >
              {data.todos.length === 0 ? (
                <p className="px-4 py-6 text-center text-sm text-zinc-500">Nothing to do.</p>
              ) : (
                <ul className="space-y-0.5 p-2">
                  {data.todos.slice(0, 5).map((t) => {
                    const due = dueLabel(t.due_date);
                    return (
                      <li key={t.id} className="flex items-start gap-2.5 rounded-lg px-2 py-1.5 hover:bg-zinc-50">
                        <input
                          type="checkbox"
                          checked={t.done}
                          onChange={(e) => setTodo.mutate({ id: t.id, done: e.target.checked })}
                          className="mt-0.5 h-4 w-4 rounded accent-indigo-600"
                        />
                        <button
                          type="button"
                          onClick={() => navigate(`/inbox/${t.category}/${t.email_id}`)}
                          className="min-w-0 flex-1 text-left"
                        >
                          <p className="text-sm text-zinc-800">{t.task}</p>
                          <p className={clsx("text-[11px]", due?.overdue ? "text-rose-600" : "text-zinc-400")}>
                            {due ? due.text : t.sender}
                          </p>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </Card>
          </div>
        </div>

        <h2 className="mb-3 mt-9 text-sm font-semibold text-zinc-800">Everything else</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {others.map((c) => {
            const s = categoryStyle(c.name);
            const Icon = s.icon;
            const senders = data.digest[c.name] ?? [];
            return (
              <Link
                key={c.name}
                to={`/inbox/${c.name}`}
                className="group rounded-xl border border-zinc-200 bg-white p-4 shadow-[0_1px_2px_rgba(0,0,0,0.04)] transition hover:border-zinc-300 hover:shadow-md"
              >
                <div className="flex items-center justify-between">
                  <div className={clsx("rounded-lg p-1.5", s.soft)}>
                    <Icon className={clsx("h-4 w-4", s.text)} />
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 text-zinc-300 transition group-hover:translate-x-0.5 group-hover:text-zinc-500" />
                </div>
                <p className="mt-3 text-2xl font-semibold tabular-nums">{data.counts[c.name] ?? 0}</p>
                <p className="text-sm font-medium text-zinc-700">{categoryLabel(c.name)}</p>
                <p className="mt-2 line-clamp-2 text-xs text-zinc-500">
                  {senders.length ? senders.map((x) => x.sender).join(", ") : "None"}
                </p>
              </Link>
            );
          })}
        </div>
      </div>
    </div>
  );
}
