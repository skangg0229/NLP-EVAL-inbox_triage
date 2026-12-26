import clsx from "clsx";
import { ListTodo } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate } from "react-router";
import { Empty, Loading } from "../components/ui";
import { api } from "../lib/api";
import { dueLabel } from "../lib/format";
import { usePredictor, useSetTodo } from "../lib/hooks";

export function Todos() {
  const predictor = usePredictor();
  const navigate = useNavigate();
  const setTodo = useSetTodo();
  const { data, isLoading } = useQuery({
    queryKey: ["todos", predictor],
    queryFn: () => api.todos(predictor),
    enabled: predictor !== null,
  });
  const [showPast, setShowPast] = useState(false);
  const todos = data?.todos ?? [];
  const today = new Date().toISOString().slice(0, 10);
  const upcoming = todos.filter((t) => !t.done && t.due_date && t.due_date >= today);
  const undated = todos.filter((t) => !t.done && !t.due_date);
  const past = todos.filter((t) => !t.done && t.due_date && t.due_date < today).reverse();
  const done = todos.filter((t) => t.done);
  const groups = [
    { title: `Upcoming · ${upcoming.length}`, items: upcoming },
    { title: `No due date · ${undated.length}`, items: undated },
    { title: `Past due · ${past.length}`, items: showPast ? past : [], toggle: past.length },
    { title: `Done · ${done.length}`, items: done },
  ];
  return (
    <div className="scroll-thin h-full flex-1 overflow-y-auto">
      <div className="mx-auto max-w-3xl px-8 py-8">
        <h1 className="text-2xl font-semibold tracking-tight">To-dos</h1>
        <p className="mb-6 mt-1 text-sm text-zinc-500">Tasks found in your email. Check them off as you go; open them to see the email.</p>
        {isLoading ? (
          <Loading />
        ) : todos.length === 0 ? (
          <Empty icon={<ListTodo className="h-5 w-5" />} title="Nothing to do" />
        ) : (
          <>
            {groups.map(
              (group) =>
                (group.items.length > 0 || group.toggle) && (
                  <section key={group.title} className="mb-6">
                    <h2 className="mb-2 flex items-center gap-3 text-xs font-medium uppercase tracking-wide text-zinc-400">
                      {group.title}
                      {group.toggle ? (
                        <button type="button" onClick={() => setShowPast((v) => !v)} className="normal-case tracking-normal text-indigo-600 hover:underline">
                          {showPast ? "Hide" : "Show"}
                        </button>
                      ) : null}
                    </h2>
                    {group.items.length > 0 && (
                    <ul className="divide-y divide-zinc-100 rounded-xl border border-zinc-200 bg-white shadow-[0_1px_2px_rgba(0,0,0,0.04)]">
                      {group.items.map((t) => {
                        const due = dueLabel(t.due_date);
                        return (
                          <li key={t.id} className="flex items-start gap-3 px-4 py-3">
                            <input
                              type="checkbox"
                              checked={t.done}
                              onChange={(e) => setTodo.mutate({ id: t.id, done: e.target.checked })}
                              className="mt-0.5 h-4 w-4 rounded accent-indigo-600"
                            />
                            <button type="button" onClick={() => navigate(`/inbox/${t.category}/${t.email_id}`)} className="min-w-0 flex-1 text-left">
                              <p className={clsx("text-sm", t.done ? "text-zinc-400 line-through" : "text-zinc-800")}>{t.task}</p>
                              <p className="truncate text-xs text-zinc-400">
                                {t.sender} · {t.subject}
                              </p>
                            </button>
                            {due && (
                              <span className={clsx("shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium",
                                due.overdue && !t.done ? "bg-rose-50 text-rose-700" : "bg-zinc-100 text-zinc-600")}>
                                {due.text}
                              </span>
                            )}
                          </li>
                        );
                      })}
                    </ul>
                    )}
                  </section>
                ),
            )}
          </>
        )}
      </div>
    </div>
  );
}
