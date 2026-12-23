import { lazy, Suspense, useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation, useNavigate } from "react-router";
import { setUnauthorizedHandler } from "./api";
import { ChatPage } from "./pages/ChatPage";
const LoginPage = lazy(() => import("./pages/LoginPage").then((m) => ({ default: m.LoginPage })));
const AutomationsPage = lazy(() => import("./pages/AutomationsPage").then((m) => ({ default: m.AutomationsPage })));
const TracesPage = lazy(() => import("./pages/TracesPage").then((m) => ({ default: m.TracesPage })));
const CuaPipPage = lazy(() => import("./pages/CuaPipPage").then((m) => ({ default: m.CuaPipPage })));
import { AppLayout } from "./components/AppShell";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { PageFind } from "./components/PageFind";
import { ConfirmDialog, Toast } from "./components/Feedback";
const ShareDialog = lazy(() => import("./components/ShareDialog").then((m) => ({ default: m.ShareDialog })));
import { applyLang } from "./i18n";
import { primeSettings } from "./lib/settingsModal";
import { resolveDesktopShortcut } from "./lib/fontSize";
import { applyFontSizes, applyTheme, getState, stepContentFontSizes } from "./store";

/** Legacy standalone routes (`/assistant`, `/plugins`) open their
 *  matching tab inside the unified Settings modal over the chat workspace. */
function SettingsRoute({ tab }: { tab: string }) {
  useEffect(() => {
    void primeSettings(tab);
  }, [tab]);
  return <Navigate to="/chat" replace />;
}

/** Any 401 means the same thing — the session expired, or the gateway was
 *  restarted without one — and the same answer: the login page, remembering
 *  where the user was. Registered here because `api.ts` must not know about
 *  the router. */
function AuthGate() {
  const nav = useNavigate();
  const loc = useLocation();
  useEffect(() => {
    setUnauthorizedHandler(() => {
      if (loc.pathname === "/login") return;
      nav(`/login?next=${encodeURIComponent(loc.pathname + loc.search)}`, { replace: true });
    });
  }, [nav, loc.pathname, loc.search]);
  return null;
}

export function App() {
  // Both on <html>, so a deep link straight to /traces is themed and tagged too.
  useEffect(() => {
    applyTheme(getState().theme);
    applyLang(getState().lang);
    applyFontSizes();
    const win = window as Window & { __agenticaAdjustFontSize?: (delta: 1 | -1 | 0) => void };
    win.__agenticaAdjustFontSize = (delta) => stepContentFontSizes(delta);
    const inDesktop = typeof navigator !== "undefined" && navigator.userAgent.includes("AgenticaDesktop/");
    const onKeyDown = (e: KeyboardEvent) => {
      const inTerminal = e.target instanceof Element && Boolean(e.target.closest(".xterm"));
      const action = resolveDesktopShortcut({
        key: e.key,
        code: e.code,
        ctrlKey: e.ctrlKey,
        metaKey: e.metaKey,
        altKey: e.altKey,
        shiftKey: e.shiftKey,
        inTerminal,
      });
      if (!action) return;
      if (action.kind === "block-reload") {
        if (inDesktop) e.preventDefault();
        return;
      }
      if (inDesktop || (e.ctrlKey && !e.metaKey)) {
        // In Desktop, scale only conversation content (never sidebar/chrome);
        // on the web, leave Cmd++ / Cmd+- to the browser on macOS while letting
        // Ctrl++ / Ctrl+- adjust content font cleanly.
        e.preventDefault();
        stepContentFontSizes(action.delta);
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      delete win.__agenticaAdjustFontSize;
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, []);
  return (
    <BrowserRouter>
      <AuthGate />
      <ErrorBoundary>
        <Suspense fallback={null}>
          <Routes>
            <Route path="/" element={<Navigate to="/chat" replace />} />
            <Route element={<AppLayout />}>
              <Route path="/chat" element={<ChatPage />} />
              <Route path="/traces" element={<TracesPage />} />
              <Route path="/automations" element={<AutomationsPage />} />
              <Route path="/assistant" element={<SettingsRoute tab="assistant" />} />
              <Route path="/plugins" element={<SettingsRoute tab="plugins" />} />
            </Route>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/cua-pip" element={<CuaPipPage />} />
            <Route path="*" element={<Navigate to="/chat" replace />} />
          </Routes>
        </Suspense>
      </ErrorBoundary>
      <PageFind />
      <Toast />
      <ConfirmDialog />
      <Suspense fallback={null}><ShareDialog /></Suspense>
    </BrowserRouter>
  );
}
