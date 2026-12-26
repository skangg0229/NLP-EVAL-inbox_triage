import { ChevronRight, Lock, Mail, ShieldCheck, Sparkles } from "lucide-react";
import { useSearchParams } from "react-router";
import { Avatar } from "../components/ui";
import type { AuthStatus } from "../lib/api";
import { switchAccount, useAccounts } from "../lib/hooks";

const ERRORS: Record<string, string> = {
  access_denied: "Sign-in was cancelled. You can try again whenever you're ready.",
  cancelled: "Sign-in was cancelled.",
  expired: "That sign-in link expired. Please try again.",
  exchange_failed: "Google didn't accept the sign-in. Please try again.",
  no_credentials: "credentials.json is missing: create an OAuth Desktop client first (README, step 3).",
  other_account: "That Google account couldn't be matched to its profile. Please try again.",
};

function GoogleLogo() {
  return (
    <svg viewBox="0 0 48 48" className="h-5 w-5" aria-hidden>
      <path fill="#FFC107" d="M43.6 20.5H42V20H24v8h11.3C33.7 32.7 29.2 36 24 36c-6.6 0-12-5.4-12-12s5.4-12 12-12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 12.9 4 4 12.9 4 24s8.9 20 20 20 20-8.9 20-20c0-1.3-.1-2.4-.4-3.5z" />
      <path fill="#FF3D00" d="M6.3 14.7l6.6 4.8C14.7 15.1 19 12 24 12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 16.3 4 9.7 8.3 6.3 14.7z" />
      <path fill="#4CAF50" d="M24 44c5.2 0 9.9-2 13.4-5.2l-6.2-5.2C29.2 35.1 26.7 36 24 36c-5.2 0-9.6-3.3-11.3-7.9l-6.5 5C9.5 39.6 16.2 44 24 44z" />
      <path fill="#1976D2" d="M43.6 20.5H42V20H24v8h11.3c-.8 2.2-2.2 4.2-4.1 5.6l6.2 5.2C37 39.2 44 34 44 24c0-1.3-.1-2.4-.4-3.5z" />
    </svg>
  );
}

export function Login({ status }: { status?: AuthStatus }) {
  const [params] = useSearchParams();
  const error = params.get("error");
  const accounts = useAccounts();
  const ready = accounts.data?.accounts.filter((a) => a.signed_in) ?? [];
  return (
    <div className="flex min-h-full items-center justify-center bg-gradient-to-b from-zinc-50 to-indigo-50/40 px-4">
      <div className="w-full max-w-md">
        <div className="mb-6 flex items-center justify-center gap-2.5">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
            <Mail className="h-5 w-5" />
          </div>
          <span className="text-lg font-semibold">Inbox Triage</span>
        </div>
        <div className="rounded-2xl border border-zinc-200 bg-white p-8 shadow-sm">
          <h1 className="text-xl font-semibold tracking-tight">Connect your Gmail</h1>
          <p className="mt-1.5 text-sm text-zinc-600">
            Sign in with Google to let Inbox Triage read your inbox and sort it for you.
          </p>
          {error && (
            <div className="mt-5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-sm text-rose-700">
              {ERRORS[error] ?? `Sign-in failed (${error}).`}
            </div>
          )}
          {status && !status.credentials_file ? (
            <div className="mt-6 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2.5 text-sm text-amber-800">
              {ERRORS.no_credentials}
            </div>
          ) : (
            <a
              href="/api/auth/login"
              className="mt-6 flex w-full items-center justify-center gap-3 rounded-lg border border-zinc-300 bg-white px-4 py-2.5 text-sm font-medium text-zinc-800 shadow-sm transition hover:bg-zinc-50"
            >
              <GoogleLogo /> Sign in with Google
            </a>
          )}
          {ready.length > 0 && (
            <div className="mt-5">
              <p className="mb-1.5 text-xs font-medium text-zinc-500">Or open an account already on this Mac</p>
              <div className="divide-y divide-zinc-100 rounded-lg border border-zinc-200">
                {ready.map((a) => (
                  <button
                    key={a.email}
                    type="button"
                    onClick={() => switchAccount(a.email).catch((e) => alert(String(e)))}
                    className="flex w-full items-center gap-3 px-3 py-2 text-left text-sm text-zinc-700 hover:bg-zinc-50"
                  >
                    <Avatar name={a.email} email={a.email} size="sm" />
                    <span className="flex-1 truncate">{a.email}</span>
                    <ChevronRight className="h-4 w-4 text-zinc-400" />
                  </button>
                ))}
              </div>
            </div>
          )}
          <p className="mt-3 text-center text-xs text-zinc-500">
            Each Google account gets its own private inbox, so mail from different people never mixes.
          </p>
          <ul className="mt-7 space-y-3 border-t border-zinc-100 pt-6 text-sm text-zinc-600">
            <li className="flex gap-3">
              <Lock className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
              <span><span className="font-medium text-zinc-800">Read-only.</span> It can't send, delete or change anything in Gmail.</span>
            </li>
            <li className="flex gap-3">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
              <span><span className="font-medium text-zinc-800">Stays on this Mac.</span> Your mail is stored and analyzed locally; it only talks to Google's Gmail API.</span>
            </li>
            <li className="flex gap-3">
              <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
              <span><span className="font-medium text-zinc-800">Local AI.</span> A model running on your Mac sorts mail into topics and finds events and to-dos.</span>
            </li>
          </ul>
        </div>
        <p className="mt-4 text-center text-xs text-zinc-400">
          Google may warn that the app isn't verified: it's your own app in testing mode.
        </p>
      </div>
    </div>
  );
}
