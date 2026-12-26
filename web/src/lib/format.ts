// Date and text formatting for the interface (local time zone).

const sameDay = (a: Date, b: Date) =>
  a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();

/** List dates, like Gmail: "14:05" today, "Yesterday", "Dec 22", "Dec 22, 2025". */
export function shortDate(iso: string): string {
  const d = new Date(iso);
  const now = new Date();
  if (sameDay(d, now)) return d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const yesterday = new Date(now);
  yesterday.setDate(now.getDate() - 1);
  if (sameDay(d, yesterday)) return "Yesterday";
  const opts: Intl.DateTimeFormatOptions = { month: "short", day: "numeric" };
  if (d.getFullYear() !== now.getFullYear()) opts.year = "numeric";
  return d.toLocaleDateString([], opts);
}

/** "Fri, Dec 26, 2026, 7:24 PM" */
export function longDate(iso: string): string {
  return new Date(iso).toLocaleString([], {
    weekday: "short",
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

/** Event starts are local wall-clock strings: "2027-03-13" or "2027-03-13T20:00". */
export function eventWhen(start: string, end?: string | null): { day: string; time: string | null; month: string; date: string } {
  const [ymd, hm] = start.split("T");
  const [y, m, dd] = ymd.split("-").map(Number);
  const d = new Date(y, m - 1, dd);
  let time: string | null = null;
  if (hm) {
    const [h, mi] = hm.split(":").map(Number);
    const t = new Date(y, m - 1, dd, h, mi);
    time = t.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    if (end && end.includes("T")) {
      const [eh, emi] = end.split("T")[1].split(":").map(Number);
      time += ` – ${new Date(y, m - 1, dd, eh, emi).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`;
    }
  }
  return {
    day: d.toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" }),
    month: d.toLocaleDateString([], { month: "short" }).toUpperCase(),
    date: String(dd),
    time,
  };
}

export function dueLabel(due: string | null): { text: string; overdue: boolean } | null {
  if (!due) return null;
  const [y, m, d] = due.split("-").map(Number);
  const date = new Date(y, m - 1, d);
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const days = Math.round((date.getTime() - today.getTime()) / 86_400_000);
  const text =
    days === 0 ? "Due today" : days === 1 ? "Due tomorrow" : days === -1 ? "Due yesterday"
      : days < 0 ? `Due ${date.toLocaleDateString([], { month: "short", day: "numeric" })}`
        : `Due ${date.toLocaleDateString([], { month: "short", day: "numeric" })}`;
  return { text, overdue: days < 0 };
}

export function fileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function initials(name: string): string {
  const clean = name.replace(/[^\p{L}\p{N} ]/gu, "").trim();
  const parts = clean.split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "?";
  return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}

const AVATAR_COLORS = [
  "bg-indigo-100 text-indigo-700",
  "bg-sky-100 text-sky-700",
  "bg-emerald-100 text-emerald-700",
  "bg-amber-100 text-amber-800",
  "bg-rose-100 text-rose-700",
  "bg-violet-100 text-violet-700",
  "bg-teal-100 text-teal-700",
  "bg-orange-100 text-orange-700",
];

export function avatarColor(key: string): string {
  let h = 0;
  for (const ch of key) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return AVATAR_COLORS[h % AVATAR_COLORS.length];
}

export function greeting(): string {
  const h = new Date().getHours();
  return h < 5 ? "Good evening" : h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
}
