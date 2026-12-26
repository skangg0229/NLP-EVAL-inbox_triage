// Typed client for the local API (src/inbox_triage/api/app.py).

export type Category = { name: string; description: string };

export type Predictor = {
  spec: string;
  label: string;
  source: string;
  count: number;
  last_run: string;
};

export type Meta = {
  categories: Category[];
  important: string[];
  predictors: Predictor[];
  default_predictor: string | null;
  account: string | null;
  labels: Record<string, number>;
  emails: number;
};

export type AuthStatus = {
  signed_in: boolean;
  email: string | null;
  owner: string | null;
  credentials_file: boolean;
};

export type Account = { email: string; active: boolean; signed_in: boolean };

export type EmailRow = {
  id: string;
  thread_id: string;
  sender: string;
  sender_email: string;
  subject: string;
  date: string;
  snippet: string;
  summary: string | null;
  category: string;
  predicted: string;
  labeled: boolean;
  has_event: boolean;
  has_todo: boolean;
  thread_size: number;
};

export type EmailPage = { total: number; items: EmailRow[] };

export type EventItem = {
  id: number;
  email_id: string;
  title: string;
  start: string;
  end: string | null;
  location: string | null;
  subject?: string;
  sender?: string;
  category?: string;
};

export type Todo = {
  id: number;
  email_id: string;
  task: string;
  due_date: string | null;
  done: boolean;
  subject?: string;
  sender?: string;
  category?: string;
};

export type EmailDetail = {
  id: string;
  thread_id: string;
  sender: string;
  sender_email: string;
  sender_full: string;
  to: string[];
  subject: string;
  date: string;
  label: string | null;
  prediction: null | {
    category: string;
    confidence: number | null;
    reason: string | null;
    summary: string | null;
    valid: boolean;
    source: string;
    route: string | null;
    route_note: string;
    events: EventItem[];
    todos: Todo[];
  };
  attachments: { filename: string; mime_type: string; size: number }[];
  has_unsubscribe: boolean;
  gmail_url: string;
  thread: { id: string; sender: string; date: string; mine: boolean; snippet: string }[];
};

export type Overview = {
  counts: Record<string, number>;
  important: EmailPage;
  events: EventItem[];
  todos: Todo[];
  todo_count: number;
  digest: Record<string, { sender: string; count: number }[]>;
};

export type SyncStatus = {
  running: boolean;
  message: string;
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
  triaged: number | null;
  new: number | null;
};

export type NextToLabel = {
  email_id: string | null;
  remaining: number;
  split: string | null;
  labels: Record<string, number>;
};

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

function query(params: Record<string, string | number | boolean | null | undefined | string[]>) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined || v === "") continue;
    if (Array.isArray(v)) v.forEach((x) => q.append(k, x));
    else q.set(k, String(v));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: {
      ...(method === "GET" ? {} : { "X-Inbox-Triage": "1" }),
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

const get = <T>(path: string) => request<T>("GET", path);

export const api = {
  authStatus: () => get<AuthStatus>("/api/auth/status"),
  logout: () => request<{ signed_in: boolean }>("POST", "/api/auth/logout"),
  accounts: () => get<{ accounts: Account[] }>("/api/auth/accounts"),
  switchAccount: (email: string) => request<{ email: string }>("POST", "/api/auth/switch", { email }),
  meta: () => get<Meta>("/api/meta"),
  overview: (predictor: string | null, days: number) =>
    get<Overview>(`/api/overview${query({ predictor, days })}`),
  emails: (p: {
    predictor: string | null;
    days: number;
    category?: string | null;
    q?: string;
    limit?: number;
    offset?: number;
  }) => get<EmailPage>(`/api/emails${query(p)}`),
  email: (id: string, predictor: string | null) =>
    get<EmailDetail>(`/api/emails/${id}${query({ predictor })}`),
  documentUrl: (id: string, images: boolean) =>
    `/api/emails/${id}/document${query({ images: images ? 1 : null })}`,
  setLabel: (id: string, category: string, source = "dashboard", seconds_spent?: number) =>
    request<{ category: string; split: string }>("POST", `/api/emails/${id}/label`, {
      category,
      source,
      seconds_spent,
    }),
  deleteLabel: (id: string) => request<{ deleted: boolean }>("DELETE", `/api/emails/${id}/label`),
  setTodo: (id: number, done: boolean) => request<{ done: boolean }>("POST", `/api/todos/${id}`, { done }),
  schedule: (predictor: string | null, hide_promotions: boolean) =>
    get<{ events: EventItem[] }>(`/api/schedule${query({ predictor, hide_promotions })}`),
  todos: (predictor: string | null) => get<{ todos: Todo[] }>(`/api/todos${query({ predictor })}`),
  nextToLabel: (predictor: string | null, skip: string[]) =>
    get<NextToLabel>(`/api/labeling/next${query({ predictor, skip })}`),
  syncStatus: () => get<SyncStatus>("/api/sync"),
  startSync: () => request<SyncStatus>("POST", "/api/sync"),
};
