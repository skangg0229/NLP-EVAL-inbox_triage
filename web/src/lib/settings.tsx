import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

// Per-browser view settings, kept in localStorage.
type Settings = {
  days: number; // time window for lists and the overview (0 = all mail)
  predictor: string | null; // null = the default (newest hybrid run)
  setDays: (d: number) => void;
  setPredictor: (p: string | null) => void;
};

const Ctx = createContext<Settings | null>(null);

function stored<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : (JSON.parse(v) as T);
  } catch {
    return fallback;
  }
}

export function SettingsProvider({ children }: { children: ReactNode }) {
  const [days, setDays] = useState<number>(() => stored("triage.days", 14));
  const [predictor, setPredictor] = useState<string | null>(() => stored("triage.predictor", null));
  useEffect(() => localStorage.setItem("triage.days", JSON.stringify(days)), [days]);
  useEffect(() => localStorage.setItem("triage.predictor", JSON.stringify(predictor)), [predictor]);
  return <Ctx.Provider value={{ days, predictor, setDays, setPredictor }}>{children}</Ctx.Provider>;
}

export function useSettings(): Settings {
  const s = useContext(Ctx);
  if (!s) throw new Error("useSettings outside SettingsProvider");
  return s;
}

export const DAY_OPTIONS = [
  { value: 7, label: "Last 7 days" },
  { value: 14, label: "Last 14 days" },
  { value: 30, label: "Last 30 days" },
  { value: 90, label: "Last 90 days" },
  { value: 0, label: "All mail" },
];
