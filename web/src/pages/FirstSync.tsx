import { Inbox, RefreshCw } from "lucide-react";
import { Spinner } from "../components/ui";
import { useAuth, useSync } from "../lib/hooks";

/** Shown for an account with no sorted mail yet (a brand-new profile). */
export function FirstSync() {
  const auth = useAuth();
  const { status, start, starting } = useSync();
  const running = status?.running || starting;
  return (
    <div className="flex flex-1 items-center justify-center px-6">
      <div className="w-full max-w-md rounded-2xl border border-zinc-200 bg-white p-8 text-center shadow-sm">
        <div className="mx-auto mb-4 flex h-11 w-11 items-center justify-center rounded-full bg-indigo-50 text-indigo-600">
          <Inbox className="h-5 w-5" />
        </div>
        <h1 className="text-lg font-semibold tracking-tight">Welcome{auth.data?.email ? `, ${auth.data.email}` : ""}</h1>
        <p className="mt-2 text-sm text-zinc-600">
          This account has its own private inbox on this Mac. The first sync downloads your recent
          mail and sorts it with the local AI. It can take several minutes.
        </p>
        <button
          type="button"
          onClick={start}
          disabled={running}
          className="mt-6 inline-flex items-center justify-center gap-2 rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-zinc-800 disabled:bg-zinc-700"
        >
          {running ? <Spinner className="h-4 w-4 text-white" /> : <RefreshCw className="h-4 w-4" />}
          {running ? "Syncing…" : "Sync my mail"}
        </button>
        <p className={`mt-3 min-h-5 text-xs ${status?.error ? "text-rose-600" : "text-zinc-500"}`}>
          {running ? status?.message : status?.error ?? ""}
        </p>
      </div>
    </div>
  );
}
