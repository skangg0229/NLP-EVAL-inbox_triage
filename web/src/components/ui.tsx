import clsx from "clsx";
import { Check, ChevronDown, LoaderCircle } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { categoryLabel, categoryStyle } from "../lib/categories";
import { avatarColor, initials } from "../lib/format";

export function CategoryPill({ name, className }: { name: string; className?: string }) {
  const s = categoryStyle(name);
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset",
        s.pill,
        className,
      )}
    >
      {categoryLabel(name)}
    </span>
  );
}

export function Avatar({ name, email, size = "md" }: { name: string; email: string; size?: "sm" | "md" | "lg" }) {
  return (
    <div
      className={clsx(
        "flex shrink-0 items-center justify-center rounded-full font-semibold",
        avatarColor(email || name),
        size === "sm" && "h-7 w-7 text-[11px]",
        size === "md" && "h-9 w-9 text-xs",
        size === "lg" && "h-11 w-11 text-sm",
      )}
    >
      {initials(name)}
    </div>
  );
}

export function Spinner({ className }: { className?: string }) {
  return <LoaderCircle className={clsx("animate-spin text-zinc-400", className ?? "h-5 w-5")} />;
}

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="flex h-full min-h-40 items-center justify-center gap-2 text-sm text-zinc-500">
      <Spinner className="h-4 w-4" /> {label}
    </div>
  );
}

export function Empty({ icon, title, children }: { icon: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex h-full min-h-48 flex-col items-center justify-center px-6 text-center">
      <div className="mb-3 rounded-full bg-zinc-100 p-3 text-zinc-400">{icon}</div>
      <p className="text-sm font-medium text-zinc-700">{title}</p>
      {children && <p className="mt-1 max-w-xs text-sm text-zinc-500">{children}</p>}
    </div>
  );
}

export function Card({ title, icon, action, children, className }: {
  title: string;
  icon?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={clsx("rounded-xl border border-zinc-200 bg-white shadow-[0_1px_2px_rgba(0,0,0,0.04)]", className)}>
      <header className="flex items-center justify-between border-b border-zinc-100 px-4 py-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-800">
          {icon}
          {title}
        </h2>
        {action}
      </header>
      {children}
    </section>
  );
}

/** Dropdown to pick (or correct) an email's category. */
export function CategoryPicker({ value, categories, onChange, labeled, disabled }: {
  value: string;
  categories: string[];
  onChange: (c: string) => void;
  labeled: boolean;
  disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);
  const s = categoryStyle(value);
  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        disabled={disabled}
        onClick={() => setOpen((o) => !o)}
        className="inline-flex items-center gap-2 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-sm font-medium text-zinc-700 shadow-sm hover:bg-zinc-50 disabled:opacity-50"
        title={labeled ? "Your label" : "Change the category (saved as your label)"}
      >
        <span className={clsx("h-2 w-2 rounded-full", s.dot)} />
        {categoryLabel(value)}
        {labeled && <Check className="h-3.5 w-3.5 text-emerald-600" />}
        <ChevronDown className="h-3.5 w-3.5 text-zinc-400" />
      </button>
      {open && (
        <div className="absolute right-0 z-20 mt-1 w-48 overflow-hidden rounded-lg border border-zinc-200 bg-white py-1 shadow-lg">
          <p className="px-3 py-1.5 text-[11px] font-medium uppercase tracking-wide text-zinc-400">Move to</p>
          {categories.map((c) => (
            <button
              key={c}
              type="button"
              onClick={() => {
                setOpen(false);
                if (c !== value || !labeled) onChange(c);
              }}
              className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-sm text-zinc-700 hover:bg-zinc-50"
            >
              <span className={clsx("h-2 w-2 rounded-full", categoryStyle(c).dot)} />
              <span className="flex-1">{categoryLabel(c)}</span>
              {c === value && <Check className="h-3.5 w-3.5 text-zinc-500" />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export function Segmented<T extends string | number>({ value, options, onChange }: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex rounded-lg bg-zinc-100 p-0.5 text-xs font-medium">
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          onClick={() => onChange(o.value)}
          className={clsx(
            "rounded-md px-2.5 py-1 transition",
            o.value === value ? "bg-white text-zinc-900 shadow-sm" : "text-zinc-500 hover:text-zinc-800",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
