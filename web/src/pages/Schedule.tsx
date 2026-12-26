import { CalendarDays, MapPin } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { Empty, Loading, Segmented } from "../components/ui";
import { api, type EventItem } from "../lib/api";
import { eventWhen } from "../lib/format";
import { usePredictor } from "../lib/hooks";

function EventRow({ ev }: { ev: EventItem }) {
  const navigate = useNavigate();
  const w = eventWhen(ev.start, ev.end);
  return (
    <button
      type="button"
      onClick={() => navigate(`/inbox/${ev.category}/${ev.email_id}`)}
      className="flex w-full items-center gap-4 rounded-xl border border-zinc-200 bg-white px-4 py-3 text-left shadow-[0_1px_2px_rgba(0,0,0,0.04)] hover:border-zinc-300"
    >
      <div className="w-12 shrink-0 rounded-lg bg-violet-50 py-1.5 text-center leading-none">
        <p className="text-[10px] font-semibold text-violet-600">{w.month}</p>
        <p className="text-lg font-semibold text-violet-900">{w.date}</p>
      </div>
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm font-semibold text-zinc-900">{ev.title}</p>
        <p className="truncate text-xs text-zinc-500">
          {w.day} · {w.time ?? "All day"}
          {ev.location && (
            <>
              {" · "}
              <MapPin className="inline h-3 w-3" /> {ev.location}
            </>
          )}
        </p>
        <p className="mt-0.5 truncate text-xs text-zinc-400">
          From {ev.sender}: {ev.subject}
        </p>
      </div>
    </button>
  );
}

export function Schedule() {
  const predictor = usePredictor();
  const [view, setView] = useState<"upcoming" | "past">("upcoming");
  const { data, isLoading } = useQuery({
    queryKey: ["schedule", predictor],
    queryFn: () => api.schedule(predictor, true),
    enabled: predictor !== null,
  });
  const today = new Date().toISOString().slice(0, 10);
  const events = (data?.events ?? []).filter((e) => (view === "upcoming" ? e.start.slice(0, 10) >= today : e.start.slice(0, 10) < today));
  if (view === "past") events.reverse();
  return (
    <div className="scroll-thin h-full flex-1 overflow-y-auto">
      <div className="mx-auto max-w-3xl px-8 py-8">
        <div className="mb-6 flex items-end justify-between">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight">Schedule</h1>
            <p className="mt-1 text-sm text-zinc-500">Events, reservations and deadlines found in your email.</p>
          </div>
          <Segmented value={view} onChange={setView} options={[{ value: "upcoming", label: "Upcoming" }, { value: "past", label: "Past" }]} />
        </div>
        {isLoading ? (
          <Loading />
        ) : events.length === 0 ? (
          <Empty icon={<CalendarDays className="h-5 w-5" />} title={view === "upcoming" ? "Nothing coming up" : "No past events"} />
        ) : (
          <div className="space-y-2">
            {events.map((ev) => (
              <EventRow key={ev.id} ev={ev} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
