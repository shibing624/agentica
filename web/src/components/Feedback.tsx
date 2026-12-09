import { useEffect } from "react";
import { useStrings } from "../i18n";
import { closeConfirm, hideToast, useAppState } from "../store";

export function Toast() {
  const s = useAppState();
  if (!s.toast.show) return null;
  const act = s.toast.action;
  return (
    <div className={"toast show" + (act ? " has-action" : "")}>
      <span>{s.toast.msg}</span>
      {act && (
        <button
          type="button"
          className="toast-act"
          onClick={() => {
            const fn = act.onClick;
            hideToast();
            fn();
          }}
        >
          {act.label}
        </button>
      )}
    </div>
  );
}

/** The single confirmation dialog. Everything destructive routes through
 *  `askConfirm` so a delete never depends on the browser's native prompt. */
export function ConfirmDialog() {
  const s = useAppState();
  const S = useStrings();
  useEffect(() => {
    if (!s.confirm.open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopImmediatePropagation();
        closeConfirm();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => document.removeEventListener("keydown", onKey, true);
  }, [s.confirm.open]);
  if (!s.confirm.open) return null;
  const run = () => {
    const fn = s.confirm.onOk;
    closeConfirm();
    fn?.();
  };
  return (
    <div className="confirm-overlay open" onClick={closeConfirm}>
      <div className="confirm-modal" onClick={(e) => e.stopPropagation()}>
        <h3>{s.confirm.title}</h3>
        <p>{s.confirm.msg}</p>
        <div className="confirm-actions">
          <button className="dp-btn" onClick={closeConfirm}>{S.common.cancel}</button>
          <button className="dp-btn danger" onClick={run}>{s.confirm.okLabel || S.common.delete}</button>
        </div>
      </div>
    </div>
  );
}
