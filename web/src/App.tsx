import { Navigate, Route, Routes } from "react-router";
import { Sidebar } from "./components/Sidebar";
import { Loading } from "./components/ui";
import { useAuth, useMeta } from "./lib/hooks";
import { FirstSync } from "./pages/FirstSync";
import { Labeling } from "./pages/Labeling";
import { Login } from "./pages/Login";
import { Mailbox } from "./pages/Mailbox";
import { Overview } from "./pages/Overview";
import { Schedule } from "./pages/Schedule";
import { Todos } from "./pages/Todos";

export default function App() {
  const auth = useAuth();
  const meta = useMeta();
  if (auth.isLoading) return <Loading label="Starting…" />;
  if (auth.isError) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-zinc-600">
        Can't reach the local server. Is <code className="mx-1 rounded bg-zinc-100 px-1">uv run scripts/serve.py</code> running?
      </div>
    );
  }
  if (!auth.data?.signed_in) {
    return (
      <Routes>
        <Route path="*" element={<Login status={auth.data} />} />
      </Routes>
    );
  }
  return (
    <div className="flex h-full overflow-hidden">
      <Sidebar />
      <main className="flex min-w-0 flex-1">
        {meta.data && !meta.data.default_predictor ? (
          <FirstSync />
        ) : (
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/inbox/:category" element={<Mailbox />} />
          <Route path="/inbox/:category/:emailId" element={<Mailbox />} />
          <Route path="/schedule" element={<Schedule />} />
          <Route path="/todos" element={<Todos />} />
          <Route path="/labeling" element={<Labeling />} />
          <Route path="/login" element={<Navigate to="/" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
        )}
      </main>
    </div>
  );
}
