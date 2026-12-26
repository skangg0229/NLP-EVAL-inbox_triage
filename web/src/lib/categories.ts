import {
  AlertCircle,
  Bell,
  GraduationCap,
  Megaphone,
  Ticket,
  Users,
  type LucideIcon,
} from "lucide-react";

type Style = { icon: LucideIcon; dot: string; pill: string; soft: string; text: string };

const STYLES: Record<string, Style> = {
  important: { icon: AlertCircle, dot: "bg-rose-500", pill: "bg-rose-50 text-rose-700 ring-rose-600/15", soft: "bg-rose-50", text: "text-rose-600" },
  school: { icon: GraduationCap, dot: "bg-sky-500", pill: "bg-sky-50 text-sky-700 ring-sky-600/15", soft: "bg-sky-50", text: "text-sky-600" },
  events: { icon: Ticket, dot: "bg-violet-500", pill: "bg-violet-50 text-violet-700 ring-violet-600/15", soft: "bg-violet-50", text: "text-violet-600" },
  social: { icon: Users, dot: "bg-emerald-500", pill: "bg-emerald-50 text-emerald-700 ring-emerald-600/15", soft: "bg-emerald-50", text: "text-emerald-600" },
  updates: { icon: Bell, dot: "bg-amber-500", pill: "bg-amber-50 text-amber-800 ring-amber-600/20", soft: "bg-amber-50", text: "text-amber-600" },
  promotions: { icon: Megaphone, dot: "bg-orange-400", pill: "bg-orange-50 text-orange-700 ring-orange-600/15", soft: "bg-orange-50", text: "text-orange-600" },
};

const FALLBACK: Style = { icon: Bell, dot: "bg-zinc-400", pill: "bg-zinc-100 text-zinc-700 ring-zinc-500/15", soft: "bg-zinc-100", text: "text-zinc-600" };

export const categoryStyle = (name: string): Style => STYLES[name] ?? FALLBACK;

export const categoryLabel = (name: string) =>
  name.split("_").map((w) => w[0].toUpperCase() + w.slice(1)).join(" ");
