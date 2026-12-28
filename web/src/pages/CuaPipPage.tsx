import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import * as api from "../api";
import { useStrings } from "../i18n";
import { IconClose, IconLaptop } from "../icons";
import { resolveCuaDisplayState } from "../lib/cuaFloat";

function PipAppGlyph({ name }: { name: string }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => { setFailed(false); }, [name]);
  if (!name || failed) return <IconLaptop />;
  return (
    <img
      className="cua-app-icon"
      src={api.cuaAppIconUrl(name)}
      alt=""
      width={15}
      height={15}
      draggable={false}
      onError={() => setFailed(true)}
    />
  );
}

export function CuaPipPage() {
  const [params] = useSearchParams();
  const sessionId = (params.get("session") || "").trim();
  const S = useStrings();
  const [activity, setActivity] = useState<api.CuaActivity | null>(null);
  const [pendingApprovalIds, setPendingApprovalIds] = useState<Set<string>>(() => new Set());
  const [pendingQuestionIds, setPendingQuestionIds] = useState<Set<string>>(() => new Set());
  const lastPulseRef = useRef<number>(-1);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        window.close();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    document.title = activity?.app_name
      ? `${activity.app_name} · ${S.chat.detailsCuaTitle}`
      : S.chat.detailsCuaTitle;
  }, [activity?.app_name, S.chat.detailsCuaTitle]);

  useEffect(() => {
    setPendingApprovalIds(new Set());
    setPendingQuestionIds(new Set());
    if (!sessionId) return;
    let disposed = false;
    let streamAbort: AbortController | null = null;
    let streamActive = false;

    const refreshActivity = async () => {
      const { ok, data } = await api.fetchCuaActivity(sessionId);
      if (!disposed && ok && data) {
        setActivity(data);
      }
    };

    const consumeRunStream = async (runId: string) => {
      if (streamActive || disposed) return;
      streamActive = true;
      streamAbort = new AbortController();
      // Replaying from seq 0 rebuilds pending interaction state from scratch.
      setPendingApprovalIds(new Set());
      setPendingQuestionIds(new Set());
      try {
        const resp = await api.runEvents(runId, 0, streamAbort.signal);
        if (!resp.ok || !resp.body) return;
        const reader = resp.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        while (!disposed) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() ?? "";
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (!payload || payload === "[DONE]") continue;
            try {
              const evt = JSON.parse(payload);
              if (evt.event === "cua_activity" && evt.data && !disposed) {
                setActivity(evt.data as api.CuaActivity);
              } else if (evt.event === "approval_request" && !disposed) {
                const key = String(evt.data?.tool_call_id || evt.data?.id || "__approval__");
                setPendingApprovalIds((prev) => {
                  if (prev.has(key)) return prev;
                  const next = new Set(prev);
                  next.add(key);
                  return next;
                });
              } else if (evt.event === "approval_resolved" && !disposed) {
                const key = String(evt.data?.tool_call_id || evt.data?.id || "");
                setPendingApprovalIds((prev) => {
                  if (!prev.size) return prev;
                  const next = new Set(prev);
                  if (key && next.has(key)) next.delete(key);
                  else next.clear();
                  return next;
                });
              } else if (evt.event === "question_request" && !disposed) {
                const key = String(evt.data?.question_id || evt.data?.id || "__question__");
                setPendingQuestionIds((prev) => {
                  if (prev.has(key)) return prev;
                  const next = new Set(prev);
                  next.add(key);
                  return next;
                });
              } else if (evt.event === "question_resolved" && !disposed) {
                const key = String(evt.data?.question_id || evt.data?.id || "");
                setPendingQuestionIds((prev) => {
                  if (!prev.size) return prev;
                  const next = new Set(prev);
                  if (key && next.has(key)) next.delete(key);
                  else next.clear();
                  return next;
                });
              } else if (evt.event === "done" || evt.event === "aborted" || evt.event === "error") {
                if (!disposed) {
                  setPendingApprovalIds(new Set());
                  setPendingQuestionIds(new Set());
                }
                void refreshActivity();
              }
            } catch {
              /* ignore partial/non-json SSE lines */
            }
          }
        }
      } catch {
        /* ignore abort or transient reconnect */
      } finally {
        streamActive = false;
      }
    };

    const probeActive = async () => {
      if (disposed || streamActive) return;
      const { ok, data } = await api.fetchActiveRun(sessionId);
      if (!disposed && ok && data?.run?.run_id) {
        void consumeRunStream(data.run.run_id);
      }
    };

    void refreshActivity();
    void probeActive();

    const timer = window.setInterval(async () => {
      if (disposed) return;
      const pulse = await api.fetchSessionsPulse();
      if (disposed) return;
      if (pulse.ok && pulse.data && pulse.data.ver !== lastPulseRef.current) {
        lastPulseRef.current = pulse.data.ver;
        void refreshActivity();
        void probeActive();
      } else if (!streamActive) {
        void probeActive();
      }
    }, 1500);

    return () => {
      disposed = true;
      window.clearInterval(timer);
      streamAbort?.abort();
    };
  }, [sessionId]);

  if (!sessionId) {
    return (
      <div className="cua-pip-root">
        <div className="cua-pip-dragbar">
          <div className="cua-pip-title">
            <span className="cua-pip-app-name">{S.chat.detailsCuaTitle}</span>
          </div>
          <div className="cua-pip-controls">
            <button
              type="button"
              className="cua-float-btn"
              title={S.chat.cuaClose}
              aria-label={S.chat.cuaClose}
              onClick={() => window.close()}
            >
              <IconClose />
            </button>
          </div>
        </div>
        <div className="cua-pip-stage">
          <p className="cua-pip-waiting">{S.chat.cuaMissingSession}</p>
        </div>
      </div>
    );
  }

  const displayState = resolveCuaDisplayState({
    cuaStatus: activity?.status || "idle",
    hasPendingApproval: pendingApprovalIds.size > 0,
    hasPendingQuestion: pendingQuestionIds.size > 0,
  });
  const isRunning = displayState === "running";
  const isPaused = displayState === "paused_approval" || displayState === "paused_question";
  const badgeText = displayState === "paused_approval"
    ? S.chat.cuaPausedApproval
    : displayState === "paused_question"
      ? S.chat.cuaPausedQuestion
      : isRunning
        ? S.chat.detailsCuaOperating
        : "";
  const appName = activity?.app_name || S.chat.detailsCuaTitle;
  const step = activity?.step || (isRunning ? S.chat.detailsCuaOperating : S.chat.cuaIdle);
  const captionParts = [appName, step, badgeText].filter(Boolean);

  return (
    <div className={"cua-pip-root" + (isRunning ? " running" : "") + (isPaused ? " paused" : "")}>
      <div className="cua-pip-dragbar">
        <div className="cua-pip-title" title={captionParts.join(" · ")}>
          <span className={"cua-status-dot" + (isPaused ? " paused" : isRunning ? " running" : displayState === "error" ? " error" : "")} />
          <span className="cua-pip-app-icon"><PipAppGlyph name={activity?.app_name || ""} /></span>
          <span className="cua-pip-app-name">{appName}</span>
        </div>
        <div className="cua-pip-controls">
          <button
            type="button"
            className="cua-float-btn"
            title={S.chat.cuaClose}
            aria-label={S.chat.cuaClose}
            onClick={() => window.close()}
          >
            <IconClose />
          </button>
        </div>
      </div>

      <div className="cua-pip-stage">
        {activity?.frame_url ? (
          <img
            className="cua-pip-img"
            src={activity.frame_url}
            alt={captionParts.join(" · ")}
            draggable={false}
          />
        ) : (
          <div className="cua-pip-waiting">
            <PipAppGlyph name={activity?.app_name || ""} />
            <span>{S.chat.cuaWaitingFrame}</span>
          </div>
        )}
      </div>

      <div className="cua-pip-footer" title={captionParts.join(" · ")}>
        <span className="cua-pip-step">{step}</span>
        {badgeText && (
          <span className={"cua-pip-live-badge" + (isPaused ? " paused" : "")}>{badgeText}</span>
        )}
      </div>
    </div>
  );
}
