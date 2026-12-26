import { useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import {
  CalendarDays,
  LayoutDashboard,
  ListTodo,
  LogOut,
  RefreshCw,
  Settings,
  Tag,
  UserPlus,
  Users,
} from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { NavLink } from "react-router";
import { api } from "../lib/api";
import { categoryLabel, categoryStyle } from "../lib/categories";
import { switchAccount, useAccounts, useAuth, useMeta, useOverview, useSync } from "../lib/hooks";
import { DAY_OPTIONS, useSettings } from "../lib/settings";
import { Avatar, Spinner } from "./ui";

function Item({ to, icon, label, count, end }: { to: string; icon: ReactNode; label: string; count?: number; end?: boolean }) {
  return (
    <NavLink
      to={to}
      end={end}
      className={({ isActive }) =>
        clsx(
          "group flex items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-sm transition",
          isActive ? "bg-white font-medium text-zinc-900 shadow-sm ring-1 ring-zinc-200" : "text-zinc-600 hover:bg-zinc-200/60 hover:text-zinc-900",
        )
      }
    >
      {icon}
      <span className="flex-1 truncate">{label}</span>
      {count !== undefined && count > 0 && <span className="text-xs tabular-nums text-zinc-400">{count}</span>}
    </NavLink>
  );
}

function SettingsMenu() {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const meta = useMeta();
  const { predictor, setPredictor } = useSettings();
  const qc = useQueryClient();
  const accounts = useAccounts();
  const others = accounts.data?.accounts.filter((a) => !a.active) ?? [];
  const onSwitch = async (email: string) => {
    try {
      await switchAccount(email);
    } catch (e) {
      alert(e instanceof Error ? e.message : String(e));
    }
  };
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);
  const signOut = async () => {
    if (!confirm("Sign out of Gmail? Your emails and labels stay on this Mac; you can sign in again any time.")) return;
    await api.logout();
    qc.invalidateQueries({ queryKey: ["auth"] });
    qc.invalidateQueries({ queryKey: ["accounts"] });
  };
  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="rounded-md p-1.5 text-zinc-500 hover:bg-zinc-200/70 hover:text-zinc-800"
        title="Settings"
      >
        <Settings className="h-4 w-4" />
      </button>
      {open && (
        <div className="absolute bottom-9 left-0 z-30 w-80 rounded-xl border border-zinc-200 bg-white p-3 shadow-xl">
          <label className="text-xs font-medium text-zinc-500">Predictions from</label>
          <select
            className="mt-1 w-full rounded-lg border border-zinc-200 bg-white px-2 py-1.5 text-sm"
            value={predictor ?? ""}
            onChange={(e) => setPredictor(e.target.value || null)}
          >
            <option value="">Default (what Sync uses)</option>
            {meta.data?.predictors.map((p) => (
              <option key={p.spec} value={p.spec}>
                {p.label} · {p.count}
              </option>
            ))}
          </select>
          <p className="mt-1.5 text-xs text-zinc-400">Compare models side by side. Your labels always win.</p>
          <div className="mt-3 border-t border-zinc-100 pt-3 text-xs text-zinc-500">
            {meta.data && (
              <p>
                {meta.data.emails} emails stored · {Object.values(meta.data.labels).reduce((a, b) => a + b, 0)} labeled by you
              </p>
            )}
          </div>
          <div className="mt-3 border-t border-zinc-100 pt-3">
            <p className="mb-1 flex items-center gap-1.5 text-xs font-medium text-zinc-500">
              <Users className="h-3.5 w-3.5" /> Accounts on this Mac
            </p>
            {others.map((a) =>
              a.signed_in ? (
                <button
                  key={a.email}
                  type="button"
                  onClick={() => onSwitch(a.email)}
                  className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-sm text-zinc-700 hover:bg-zinc-100"
                  title={`Switch to ${a.email}`}
                >
                  <Avatar name={a.email} email={a.email} size="sm" />
                  <span className="truncate">{a.email}</span>
                </button>
              ) : (
                <a
                  key={a.email}
                  href="/api/auth/login"
                  className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-sm text-zinc-500 hover:bg-zinc-100"
                  title="Signed out: sign in with Google to open this account"
                >
                  <Avatar name={a.email} email={a.email} size="sm" />
                  <span className="truncate">{a.email}</span>
                  <span className="ml-auto text-[11px] text-zinc-400">sign in</span>
                </a>
              ),
            )}
            <a
              href="/api/auth/login"
              className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-sm text-zinc-600 hover:bg-zinc-100"
            >
              <UserPlus className="h-4 w-4" /> Add another Gmail account
            </a>
          </div>
          <button
            type="button"
            onClick={signOut}
            className="mt-3 flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-sm text-zinc-600 hover:bg-zinc-100"
          >
            <LogOut className="h-4 w-4" /> Sign out of Gmail
          </button>
        </div>
      )}
    </div>
  );
}

function SyncButton() {
  const { status, start, starting } = useSync();
  const running = status?.running || starting;
  const last = status?.finished_at ? new Date(status.finished_at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : null;
  return (
    <div>
      <button
        type="button"
        onClick={start}
        disabled={running}
        className="flex w-full items-center justify-center gap-2 rounded-lg bg-zinc-900 px-3 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-zinc-800 disabled:cursor-default disabled:bg-zinc-700"
      >
        {running ? <Spinner className="h-4 w-4 text-white" /> : <RefreshCw className="h-4 w-4" />}
        {running ? "Syncing…" : "Sync mail"}
      </button>
      <p className={clsx("mt-1.5 truncate text-center text-[11px]", status?.error ? "text-rose-600" : "text-zinc-400")} title={status?.error ?? status?.message}>
        {running ? status?.message : status?.error ?? (last ? `${status?.message} · ${last}` : "Fetches new Gmail messages")}
      </p>
    </div>
  );
}

export function Sidebar() {
  const meta = useMeta();
  const auth = useAuth();
  const overview = useOverview();
  const { days, setDays } = useSettings();
  const counts = overview.data?.counts ?? {};
  const todoCount = overview.data?.todo_count;
  return (
    <aside className="flex h-full w-56 shrink-0 flex-col border-r border-zinc-200 bg-zinc-100/70 xl:w-60">
      <div className="flex items-center gap-2.5 px-4 pb-3 pt-4">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm">
          <svg viewBox="0 0 24 24" className="h-4.5 w-4.5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round">
            <path d="M4 7h16v10H4z" />
            <path d="M4 12h5l1.5 2h3l1.5-2h5" />
          </svg>
        </div>
        <div className="leading-tight">
          <p className="text-sm font-semibold">Inbox Triage</p>
          <p className="text-[11px] text-zinc-500">Private · on this Mac</p>
        </div>
      </div>

      <div className="px-3 pb-2">
        <select
          value={days}
          onChange={(e) => setDays(Number(e.target.value))}
          className="w-full rounded-lg border border-zinc-200 bg-white px-2 py-1.5 text-xs font-medium text-zinc-600 shadow-sm"
          title="Only mail from this period is shown"
        >
          {DAY_OPTIONS.map((o) => (
            <option key={o.value} value={o.value}>{o.label}</option>
          ))}
        </select>
      </div>

      <nav className="scroll-thin flex-1 space-y-0.5 overflow-y-auto px-3">
        <Item to="/" end icon={<LayoutDashboard className="h-4 w-4" />} label="Overview" />
        <p className="px-2.5 pb-1 pt-4 text-[11px] font-medium uppercase tracking-wide text-zinc-400">Inbox</p>
        {meta.data?.categories.map((c) => {
          const s = categoryStyle(c.name);
          const Icon = s.icon;
          return (
            <Item
              key={c.name}
              to={`/inbox/${c.name}`}
              icon={<Icon className={clsx("h-4 w-4", s.text)} />}
              label={categoryLabel(c.name)}
              count={counts[c.name]}
            />
          );
        })}
        <p className="px-2.5 pb-1 pt-4 text-[11px] font-medium uppercase tracking-wide text-zinc-400">Plan</p>
        <Item to="/schedule" icon={<CalendarDays className="h-4 w-4 text-zinc-500" />} label="Schedule" />
        <Item to="/todos" icon={<ListTodo className="h-4 w-4 text-zinc-500" />} label="To-dos" count={todoCount} />
        <p className="px-2.5 pb-1 pt-4 text-[11px] font-medium uppercase tracking-wide text-zinc-400">Improve</p>
        <Item to="/labeling" icon={<Tag className="h-4 w-4 text-zinc-500" />} label="Label emails" />
      </nav>

      <div className="space-y-3 border-t border-zinc-200 p-3">
        <SyncButton />
        <div className="flex items-center gap-2">
          <Avatar name={auth.data?.email ?? "?"} email={auth.data?.email ?? ""} size="sm" />
          <p className="flex-1 truncate text-xs text-zinc-600" title={auth.data?.email ?? ""}>{auth.data?.email}</p>
          <SettingsMenu />
        </div>
      </div>
    </aside>
  );
}
