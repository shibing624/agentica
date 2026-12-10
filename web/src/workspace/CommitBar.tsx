/**
 * Commit / commit+push a round's edits from the review tab (Codex app style):
 * a split button, then a dialog that lists the round's files (all checked),
 * drafts the message on the side-task model, and shows where a push goes.
 * Only the checked files are committed; anything else dirty stays out.
 */
import { useEffect, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import { Dialog } from "../components/Dialog";
import { IconChevronDown, IconGitCommit, IconGitPr, IconUpload } from "../icons";
import type { FileEdits } from "../lib/fileDiff";
import { showToast } from "../store";

function detail(res: api.ApiResult): string {
  const d = res.data as { detail?: unknown } | null;
  return typeof d?.detail === "string" ? d.detail : `HTTP ${res.status}`;
}

function CommitDialog({
  root, files, push: initialPush, onClose, onCommitted,
}: { root: string; files: FileEdits[]; push: boolean; onClose: () => void; onCommitted?: () => void }) {
  const S = useStrings();
  const G = S.git;
  const [status, setStatus] = useState<api.GitStatus | null>(null);
  const [statusError, setStatusError] = useState("");
  const [picked, setPicked] = useState<Set<string>>(() => new Set(files.map((f) => f.path)));
  const [message, setMessage] = useState("");
  const [drafting, setDrafting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [push, setPush] = useState(initialPush);
  const draftedOnce = useRef(false);
  const all = files.map((f) => f.path);

  useEffect(() => {
    let alive = true;
    void api.gitStatusApi(root, all).then((res) => {
      if (!alive) return;
      if (res.ok && res.data) setStatus(res.data);
      else setStatusError(detail(res));
    });
    return () => { alive = false; };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [root]);

  // Paths from the round are relative to the session dir; git reports them
  // relative to the repo root. Match on the suffix.
  const matches = (list: string[] | undefined, p: string) => (list ?? []).some((c) => c === p || c.endsWith("/" + p));
  const isChanged = (p: string) => !status || matches(status.changed, p);
  const isIgnored = (p: string) => !!status && matches(status.ignored, p);
  const chosen = all.filter((p) => picked.has(p) && isChanged(p));

  const draft = async () => {
    if (!chosen.length) return;
    setDrafting(true);
    const res = await api.gitMessageApi(root, chosen);
    setDrafting(false);
    if (res.ok && res.data?.message) setMessage(res.data.message);
    else showToast(G.draftFailed(detail(res)), 4000);
  };

  // Draft once the status says which files actually have changes.
  useEffect(() => {
    if (!status || draftedOnce.current || !chosen.length) return;
    draftedOnce.current = true;
    void draft();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status]);

  const submit = async () => {
    if (!chosen.length || !message.trim() || busy) return;
    setBusy(true);
    const res = await api.gitCommitApi(root, chosen, message, push);
    setBusy(false);
    if (!res.ok || !res.data) {
      showToast(G.commitFailed(detail(res)), 5000);
      return;
    }
    const { sha, pushed, pushError } = res.data;
    if (push && !pushed) showToast(G.pushFailed(sha, pushError || ""), 6000);
    else showToast(pushed ? G.pushed(sha) : G.committed(sha), 3000);
    onCommitted?.();
    onClose();
  };

  const close = () => { if (!busy) onClose(); };
  return (
    <Dialog
      wide
      title={G.title}
      onClose={close}
      footer={
        <>
          <button type="button" className="dp-btn" onClick={close} disabled={busy}>{S.common.cancel}</button>
          <button type="button" className="dp-btn primary" disabled={busy || !chosen.length || !message.trim()}
                  onClick={() => void submit()}>
            {busy ? G.working : push ? G.commitPush : G.commit}
          </button>
        </>
      }
    >
      <div className="git-dialog" onKeyDown={(e) => {
        if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); void submit(); }
      }}>
        {status && (
          <div className="git-branch" title={status.root}>
            {status.branch || G.detached}
            {status.upstream && <span className="git-upstream"> → {status.upstream}</span>}
          </div>
        )}
        {statusError && <p className="git-error">{statusError}</p>}
        {status && !chosen.length && !statusError && (
          <p className="git-warn">{files.every((f) => isIgnored(f.path)) ? G.allIgnored : G.nothingToCommit}</p>
        )}
        <div className="git-files">
          {files.map((f) => {
            const has = isChanged(f.path);
            return (
              <label key={f.path} className={"git-file" + (has ? "" : " clean")}
                     title={has ? f.path : isIgnored(f.path) ? G.ignored : G.noChanges}>
                <input type="checkbox" checked={has && picked.has(f.path)} disabled={!has}
                       onChange={(e) => setPicked((prev) => {
                         const next = new Set(prev);
                         if (e.target.checked) next.add(f.path); else next.delete(f.path);
                         return next;
                       })} />
                <span className="git-file-path">{f.path}</span>
                {!has && <span className="git-file-tag">{isIgnored(f.path) ? G.ignoredTag : G.cleanTag}</span>}
              </label>
            );
          })}
        </div>
        <div className="git-msg">
          <textarea value={message} onChange={(e) => setMessage(e.target.value)} rows={5}
                    placeholder={drafting ? G.drafting : G.messagePlaceholder} disabled={busy} autoFocus />
          <button type="button" className="git-draft" disabled={drafting || busy || !chosen.length}
                  onClick={() => void draft()}>
            {drafting ? G.drafting : G.draft}
          </button>
        </div>
        <label className="git-push">
          <input type="checkbox" checked={push} onChange={(e) => setPush(e.target.checked)} disabled={busy} />
          <span>{status?.upstream ? G.pushTo(status.upstream, status.ahead) : G.pushNew(status?.branch || "")}</span>
        </label>
        {push && status && status.behind > 0 && <p className="git-warn">{G.behind(status.behind)}</p>}
      </div>
    </Dialog>
  );
}

function CreatePrDialog({
  root, onClose,
}: { root: string; onClose: () => void }) {
  const S = useStrings();
  const G = S.git;
  const [status, setStatus] = useState<api.GitPrStatus | null>(null);
  const [statusError, setStatusError] = useState("");
  const [base, setBase] = useState("");
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [draft, setDraft] = useState(false);
  const [drafting, setDrafting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [createdUrl, setCreatedUrl] = useState("");
  const draftedOnce = useRef(false);

  useEffect(() => {
    let alive = true;
    void api.gitPrStatusApi(root).then((res) => {
      if (!alive) return;
      if (res.ok && res.data) {
        setStatus(res.data);
        setBase(res.data.base || "main");
      } else {
        setStatusError(detail(res));
      }
    });
    return () => { alive = false; };
  }, [root]);

  const onBase = !!status && status.branch === base;
  const noCommits = !!status && !onBase && status.ahead === 0;
  const blocked = !status || !status.ghInstalled || !!status.existingPr || onBase || noCommits;

  const generateDraft = async (targetBase: string) => {
    setDrafting(true);
    const res = await api.gitPrDraftApi(root, targetBase);
    setDrafting(false);
    if (res.ok && res.data) {
      if (res.data.title) setTitle(res.data.title);
      if (res.data.body) setBody(res.data.body);
    } else {
      showToast(G.prDraftFailed(detail(res)), 4000);
    }
  };

  useEffect(() => {
    if (!status || draftedOnce.current || blocked) return;
    draftedOnce.current = true;
    void generateDraft(status.base || "main");
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status]);

  const submit = async () => {
    if (blocked || !title.trim() || busy) return;
    setBusy(true);
    const res = await api.gitPrCreateApi(root, title.trim(), body, base.trim(), draft);
    setBusy(false);
    if (!res.ok || !res.data) {
      showToast(G.prCreateFailed(detail(res)), 5000);
      return;
    }
    setCreatedUrl(res.data.url);
    showToast(G.prCreated, 3000);
  };

  const close = () => { if (!busy) onClose(); };
  return (
    <Dialog
      wide
      title={G.prDialogTitle}
      onClose={close}
      footer={
        createdUrl ? (
          <button type="button" className="dp-btn primary" onClick={close}>{S.common.close}</button>
        ) : (
          <>
            <button type="button" className="dp-btn" onClick={close} disabled={busy}>{S.common.cancel}</button>
            <button type="button" className="dp-btn primary" disabled={busy || blocked || !title.trim()}
                    onClick={() => void submit()}>
              {busy ? G.prCreating : G.prCreateBtn}
            </button>
          </>
        )
      }
    >
      <div className="git-dialog" onKeyDown={(e) => {
        if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !createdUrl) { e.preventDefault(); void submit(); }
      }}>
        {status && (
          <div className="git-branch" title={status.root}>
            {status.branch || G.detached}
            <span className="git-upstream"> → {base || status.base}</span>
            {status.hasTemplate && <span className="git-pr-tpl">{G.prTemplateUsed}</span>}
          </div>
        )}
        {statusError && <p className="git-error">{statusError}</p>}
        {status && !status.ghInstalled && <p className="git-error">{G.prNoGh}</p>}
        {status?.existingPr && (
          <div className="git-pr-banner">
            <span>{G.prAlreadyOpen(status.existingPr.number)}</span>
            <a className="git-pr-link" href={status.existingPr.url} target="_blank" rel="noopener noreferrer">
              {status.existingPr.title || status.existingPr.url}
            </a>
          </div>
        )}
        {status && onBase && <p className="git-warn">{G.prOnBase(base)}</p>}
        {status && noCommits && <p className="git-warn">{G.prNoCommits(base)}</p>}
        {createdUrl ? (
          <div className="git-pr-banner ok">
            <span>{G.prCreated}:</span>
            <a className="git-pr-link" href={createdUrl} target="_blank" rel="noopener noreferrer">
              {createdUrl}
            </a>
          </div>
        ) : (
          <>
            <div className="git-pr-row">
              <label className="git-pr-base">
                <span>{G.prBaseLabel}</span>
                <input type="text" value={base} onChange={(e) => setBase(e.target.value)} disabled={busy} />
              </label>
              <button type="button" className="git-draft" disabled={drafting || busy || blocked}
                      onClick={() => void generateDraft(base)}>
                {drafting ? G.drafting : G.prDraftBtn}
              </button>
            </div>
            <input className="git-pr-title" type="text" value={title} onChange={(e) => setTitle(e.target.value)}
                   placeholder={drafting ? G.drafting : G.prTitlePlaceholder} disabled={busy || blocked} autoFocus />
            <textarea className="git-pr-body" value={body} onChange={(e) => setBody(e.target.value)} rows={8}
                      placeholder={drafting ? G.drafting : G.prBodyPlaceholder} disabled={busy || blocked} />
            <label className="git-push">
              <input type="checkbox" checked={draft} onChange={(e) => setDraft(e.target.checked)} disabled={busy || blocked} />
              <span>{G.prDraftCheckbox}</span>
            </label>
          </>
        )}
      </div>
    </Dialog>
  );
}

/**
 * Full-width T3 Code-style split row for Git actions inside SessionDetailsPopover:
 * primary button defaults to Commit & Push, and the caret expands an inline
 * submenu (Commit & Push / Commit / Create PR) that is never clipped by the
 * popover container.
 */
export function CommitBar({
  root,
  files,
  menuOpen,
  onMenuOpenChange,
  onCommitted,
}: {
  root: string;
  files: FileEdits[];
  menuOpen?: boolean;
  onMenuOpenChange?: (open: boolean) => void;
  onCommitted?: () => void;
}) {
  const S = useStrings();
  const G = S.git;
  const [localMenu, setLocalMenu] = useState(false);
  const menu = menuOpen !== undefined ? menuOpen : localMenu;
  const setMenu = (next: boolean) => {
    if (onMenuOpenChange) onMenuOpenChange(next);
    else setLocalMenu(next);
  };
  const [dialog, setDialog] = useState<null | { kind: "commit"; push: boolean } | { kind: "pr" }>(null);
  const canCommit = files.length > 0;
  return (
    <>
      <div className="sd-split-wrap">
        <div className={"sd-split-row" + (menu ? " open" : "") + (!canCommit ? " disabled" : "")}>
          <button
            type="button"
            className="sd-split-main"
            disabled={!canCommit}
            title={!canCommit ? G.noChangesToCommit : undefined}
            onClick={() => {
              if (!canCommit) return;
              setMenu(false);
              setDialog({ kind: "commit", push: true });
            }}
          >
            <span className="sd-row-icon"><IconGitCommit /></span>
            <span className="sd-row-label">{G.commitPush}</span>
          </button>
          <span className="sd-split-sep" aria-hidden="true" />
          <button
            type="button"
            className={"sd-split-caret" + (menu ? " open" : "")}
            aria-haspopup="menu"
            aria-expanded={menu}
            aria-label={G.more}
            onClick={() => setMenu(!menu)}
          >
            <IconChevronDown />
          </button>
        </div>
        {menu && (
          <div className="sd-sublist" role="menu">
            <button
              type="button"
              role="menuitem"
              className="sd-sub-item"
              disabled={!canCommit}
              onClick={() => { setMenu(false); setDialog({ kind: "commit", push: true }); }}
            >
              <span className="sd-row-icon"><IconUpload /></span>
              <span className="sd-row-label">{G.commitPush}</span>
            </button>
            <button
              type="button"
              role="menuitem"
              className="sd-sub-item"
              disabled={!canCommit}
              onClick={() => { setMenu(false); setDialog({ kind: "commit", push: false }); }}
            >
              <span className="sd-row-icon"><IconGitCommit /></span>
              <span className="sd-row-label">{G.commit}</span>
            </button>
            <button
              type="button"
              role="menuitem"
              className="sd-sub-item"
              onClick={() => { setMenu(false); setDialog({ kind: "pr" }); }}
            >
              <span className="sd-row-icon"><IconGitPr /></span>
              <span className="sd-row-label">{G.createPr}</span>
            </button>
          </div>
        )}
      </div>
      {dialog?.kind === "commit" && (
        <CommitDialog root={root} files={files} push={dialog.push} onCommitted={onCommitted} onClose={() => setDialog(null)} />
      )}
      {dialog?.kind === "pr" && <CreatePrDialog root={root} onClose={() => setDialog(null)} />}
    </>
  );
}
