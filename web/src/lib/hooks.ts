import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { api } from "./api";
import { useSettings } from "./settings";

const PAGE = 40;

export const useAuth = () => useQuery({ queryKey: ["auth"], queryFn: api.authStatus, staleTime: 60_000 });

export const useAccounts = () =>
  useQuery({ queryKey: ["accounts"], queryFn: api.accounts, staleTime: 30_000 });

/** Open another account's profile: a fresh page, so no data from the last account lingers. */
export async function switchAccount(email: string) {
  await api.switchAccount(email);
  localStorage.removeItem("triage.predictor"); // model choices belong to one profile
  window.location.assign("/");
}

export const useMeta = () => useQuery({ queryKey: ["meta"], queryFn: api.meta, staleTime: 30_000 });

/** The predictor spec to request: the user's choice, else the server's default. */
export function usePredictor(): string | null {
  const { predictor } = useSettings();
  const meta = useMeta();
  if (predictor && meta.data?.predictors.some((p) => p.spec === predictor)) return predictor;
  return meta.data?.default_predictor ?? null;
}

export function useOverview() {
  const { days } = useSettings();
  const predictor = usePredictor();
  return useQuery({
    queryKey: ["overview", predictor, days],
    queryFn: () => api.overview(predictor, days),
    enabled: predictor !== null,
  });
}

export function useEmailList(category: string | null, q: string) {
  const { days } = useSettings();
  const predictor = usePredictor();
  return useInfiniteQuery({
    queryKey: ["emails", predictor, days, category, q],
    queryFn: ({ pageParam }) =>
      api.emails({ predictor, days, category, q, limit: PAGE, offset: pageParam }),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => {
      const loaded = pages.reduce((n, p) => n + p.items.length, 0);
      return loaded < last.total ? loaded : undefined;
    },
    enabled: predictor !== null,
  });
}

export function useEmail(id: string | undefined) {
  const predictor = usePredictor();
  return useQuery({
    queryKey: ["email", id, predictor],
    queryFn: () => api.email(id!, predictor),
    enabled: !!id && predictor !== null,
  });
}

/** Correct an email's category; refreshes every list and count. */
export function useSetLabel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, category }: { id: string; category: string }) => api.setLabel(id, category),
    onSuccess: () => qc.invalidateQueries(),
  });
}

export function useSetTodo() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, done }: { id: number; done: boolean }) => api.setTodo(id, done),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["overview"] });
      qc.invalidateQueries({ queryKey: ["todos"] });
      qc.invalidateQueries({ queryKey: ["email"] });
    },
  });
}

/** Sync status, polled while a sync runs; refreshes all data when it finishes. */
export function useSync() {
  const qc = useQueryClient();
  const status = useQuery({
    queryKey: ["sync"],
    queryFn: api.syncStatus,
    refetchInterval: (q) => (q.state.data?.running ? 1200 : false),
  });
  const wasRunning = useRef(false);
  useEffect(() => {
    const running = !!status.data?.running;
    if (wasRunning.current && !running) {
      qc.invalidateQueries({ predicate: (q) => q.queryKey[0] !== "sync" });
    }
    wasRunning.current = running;
  }, [status.data?.running, qc]);
  const start = useMutation({
    mutationFn: api.startSync,
    onSuccess: (data) => qc.setQueryData(["sync"], data),
  });
  return { status: status.data, start: () => start.mutate(), starting: start.isPending };
}
