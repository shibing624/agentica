/**
 * One round's edits, dsh's review tab: a file selector (every file the reply
 * changed, with its +/- counts) over the selected file's diff, drawn like
 * dsh's FileDiff: a hunk header per hunk, old/new line numbers, red/green rows
 * with a marker bar, unified or side-by-side, wrap on or off. Supports
 * line-level inline review comments (click or Shift+click range), file-level
 * Reviewed state keyed by diff fingerprint, and deterministic send-back.
 */
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconCheck, IconChevronDown, IconExternal, IconFileCode, IconFinder,
  IconNowrap, IconPencil, IconPlus, IconSend, IconSplit, IconTrash, IconWrap,
} from "../icons";
import {
  diffFileFingerprint, formatDiffComments, type DiffComment, type DiffCommentSide,
} from "../lib/diffComments";
import {
  diffCounts, hunkHeader, hunkRows, oneSided, renderedEdits, splitRows,
  MAX_RENDERED_LINES, type DiffHunk, type FileEdits,
} from "../lib/fileDiff";
import { expandHomePath } from "../lib/filePath";
import { getState, showToast } from "../store";
import { CommitBar } from "./CommitBar";

const SPLIT_KEY = "ag_diff_split";
const WRAP_KEY = "ag_diff_wrap";

function useStoredFlag(key: string): [boolean, () => void] {
  const [on, setOn] = useState(() => localStorage.getItem(key) === "1");
  const toggle = () => setOn((v) => {
    localStorage.setItem(key, v ? "0" : "1");
    return !v;
  });
  return [on, toggle];
}

function readSessionJson<T>(key: string, fallback: T): T {
  try {
    const raw = sessionStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

type DraftAnchor = {
  path: string;
  editIdx: number;
  hunkIdx: number;
  side: DiffCommentSide;
  startLine: number;
  endLine: number;
  excerpt: string[];
  editingId?: string;
};

function CommentEditor({
  anchor, initial, onSave, onCancel,
}: {
  anchor: DraftAnchor;
  initial: string;
  onSave: (body: string) => void;
  onCancel: () => void;
}) {
  const S = useStrings();
  const D = S.files;
  const [text, setText] = useState(initial);
  const start = Math.min(anchor.startLine, anchor.endLine);
  const end = Math.max(anchor.startLine, anchor.endLine);
  const rangeLabel = start === end
    ? `L${start}${anchor.side === "old" ? " (-)" : ""}`
    : `L${start}-L${end}${anchor.side === "old" ? " (-)" : ""}`;
  const submit = () => {
    if (!text.trim()) return;
    onSave(text);
  };
  return (
    <div className="fd-comment-box" onClick={(e) => e.stopPropagation()}>
      <div className="fd-comment-meta">
        <span className="fd-comment-range">{rangeLabel}</span>
      </div>
      <textarea
        className="fd-comment-ta"
        autoFocus
        rows={3}
        value={text}
        placeholder={D.diffCommentPlaceholder}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") { e.preventDefault(); onCancel(); }
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); submit(); }
        }}
      />
      <div className="fd-comment-actions">
        <button type="button" className="dp-btn" onClick={onCancel}>{S.common.cancel}</button>
        <button type="button" className="dp-btn primary" disabled={!text.trim()} onClick={submit}>
          {D.diffSaveComment}
        </button>
      </div>
    </div>
  );
}

function CommentCard({
  comment, onEdit, onDelete,
}: {
  comment: DiffComment;
  onEdit: (c: DiffComment) => void;
  onDelete: (id: string) => void;
}) {
  const D = useStrings().files;
  const start = Math.min(comment.startLine, comment.endLine);
  const end = Math.max(comment.startLine, comment.endLine);
  const label = start === end
    ? `L${start}${comment.side === "old" ? " (-)" : ""}`
    : `L${start}-L${end}${comment.side === "old" ? " (-)" : ""}`;
  return (
    <div className="fd-comment-card">
      <div className="fd-comment-card-head">
        <span className="fd-comment-range">{label}</span>
        <div className="fd-comment-card-btns">
          <button type="button" className="fd-comment-icon" title={D.diffEditComment} aria-label={D.diffEditComment}
                  onClick={() => onEdit(comment)}>
            <IconPencil />
          </button>
          <button type="button" className="fd-comment-icon danger" title={D.diffDeleteComment} aria-label={D.diffDeleteComment}
                  onClick={() => onDelete(comment.id)}>
            <IconTrash />
          </button>
        </div>
      </div>
      <div className="fd-comment-body">{comment.body}</div>
    </div>
  );
}

function Hunk({
  path, editIdx, hunkIdx, hunk, split, comments, draft, draftText,
  onPickLine, onSaveDraft, onCancelDraft, onEditComment, onDeleteComment,
}: {
  path: string;
  editIdx: number;
  hunkIdx: number;
  hunk: DiffHunk;
  split: boolean;
  comments: DiffComment[];
  draft: DraftAnchor | null;
  draftText: string;
  onPickLine: (
    editIdx: number, hunkIdx: number, side: DiffCommentSide, lineNo: number,
    excerptFn: (start: number, end: number, side: DiffCommentSide) => string[],
    shiftKey: boolean,
  ) => void;
  onSaveDraft: (body: string) => void;
  onCancelDraft: () => void;
  onEditComment: (c: DiffComment, editIdx: number, hunkIdx: number) => void;
  onDeleteComment: (id: string) => void;
}) {
  const D = useStrings().files;
  const uRows = useMemo(() => hunkRows(hunk), [hunk]);
  const sRows = useMemo(() => (split ? splitRows(hunk) : []), [hunk, split]);

  const excerptFor = (start: number, end: number, side: DiffCommentSide): string[] => {
    const lo = Math.min(start, end);
    const hi = Math.max(start, end);
    const out: string[] = [];
    for (const r of uRows) {
      const no = side === "old" ? r.old : r.new;
      if (no != null && no >= lo && no <= hi) out.push(r.text);
    }
    return out;
  };

  const inDraft = (side: DiffCommentSide, no: number | null) => {
    if (!draft || draft.path !== path || draft.editIdx !== editIdx || draft.hunkIdx !== hunkIdx) return false;
    if (draft.side !== side || no == null) return false;
    const lo = Math.min(draft.startLine, draft.endLine);
    const hi = Math.max(draft.startLine, draft.endLine);
    return no >= lo && no <= hi;
  };

  const draftHere = draft
    && draft.path === path
    && draft.editIdx === editIdx
    && draft.hunkIdx === hunkIdx
    ? draft
    : null;
  const draftAnchorLine = draftHere ? Math.max(draftHere.startLine, draftHere.endLine) : null;

  const commentsAt = (side: DiffCommentSide, no: number | null) =>
    no == null
      ? []
      : comments.filter((c) => c.path === path && c.side === side && Math.max(c.startLine, c.endLine) === no);

  return (
    <section className="fd-hunk">
      <div className="fd-hunk-head">{hunkHeader(hunk)}</div>
      {split
        ? sRows.map((row, i) => {
          const leftComments = row.left?.kind === "del" ? commentsAt("old", row.left.no) : [];
          const rightComments = row.right ? commentsAt("new", row.right.no) : [];
          const rowComments = [...leftComments, ...rightComments];
          const showDraft = !!draftHere && (
            (draftHere.side === "old" && row.left?.kind === "del" && row.left.no === draftAnchorLine)
            || (draftHere.side === "new" && row.right?.no === draftAnchorLine)
          );
          return (
            <Fragment key={i}>
              <div className="fd-split">
                {[row.left, row.right].map((cell, sideIdx) => {
                  const side: DiffCommentSide = sideIdx === 0 && cell?.kind === "del" ? "old" : "new";
                  const no = cell?.no ?? null;
                  const clickable = cell != null && no != null;
                  const sel = clickable && inDraft(side, no);
                  return (
                    <span
                      key={sideIdx}
                      className={"fd-cell " + (cell ? "fd-" + cell.kind : "fd-empty")
                        + (clickable ? " clickable" : "") + (sel ? " selected" : "")}
                      title={clickable ? D.diffAddComment : undefined}
                      onClick={clickable ? (e) => onPickLine(editIdx, hunkIdx, side, no, excerptFor, e.shiftKey) : undefined}
                    >
                      <span className="fd-no">{cell?.no ?? ""}</span>
                      <span className="fd-text">{cell?.text ?? ""}</span>
                    </span>
                  );
                })}
              </div>
              {rowComments.map((c) => (
                <CommentCard key={c.id} comment={c}
                             onEdit={(cm) => onEditComment(cm, editIdx, hunkIdx)}
                             onDelete={onDeleteComment} />
              ))}
              {showDraft && draftHere && (
                <CommentEditor anchor={draftHere} initial={draftText} onSave={onSaveDraft} onCancel={onCancelDraft} />
              )}
            </Fragment>
          );
        })
        : uRows.map((row, i) => {
          const side: DiffCommentSide = row.kind === "del" ? "old" : "new";
          const lineNo = (side === "old" ? row.old : row.new) ?? null;
          const clickable = lineNo != null;
          const sel = clickable && inDraft(side, lineNo);
          const rowComments = commentsAt(side, lineNo);
          const showDraft = !!draftHere && draftHere.side === side && draftAnchorLine === lineNo;
          return (
            <Fragment key={i}>
              <div
                className={"fd-line fd-" + row.kind + (clickable ? " clickable" : "") + (sel ? " selected" : "")}
                title={clickable ? D.diffAddComment : undefined}
                onClick={clickable ? (e) => onPickLine(editIdx, hunkIdx, side, lineNo, excerptFor, e.shiftKey) : undefined}
              >
                <span className="fd-no">
                  {clickable && <span className="fd-add-mark" aria-hidden="true"><IconPlus /></span>}
                  {row.old ?? ""}
                </span>
                <span className="fd-no">{row.new ?? ""}</span>
                <span className="fd-sign">{row.kind === "add" ? "+" : row.kind === "del" ? "-" : " "}</span>
                <span className="fd-text">{row.text}</span>
              </div>
              {rowComments.map((c) => (
                <CommentCard key={c.id} comment={c}
                             onEdit={(cm) => onEditComment(cm, editIdx, hunkIdx)}
                             onDelete={onDeleteComment} />
              ))}
              {showDraft && draftHere && (
                <CommentEditor anchor={draftHere} initial={draftText} onSave={onSaveDraft} onCancel={onCancelDraft} />
              )}
            </Fragment>
          );
        })}
    </section>
  );
}

function Counts({ edits }: { edits: DiffHunk[][] }) {
  const { added, removed } = diffCounts(edits);
  return (
    <span className="mfc-diff">
      <span className="add">+{added.toLocaleString()}</span>
      <span className="del">-{removed.toLocaleString()}</span>
    </span>
  );
}

/** dsh's review selector: the selected file's path, a menu of every changed file. */
function FileSelect({
  files, path, reviewedSet, commentCounts, onSelect,
}: {
  files: FileEdits[];
  path: string;
  reviewedSet: Set<string>;
  commentCounts: Record<string, number>;
  onSelect: (path: string) => void;
}) {
  const S = useStrings();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDown); document.removeEventListener("keydown", onKey); };
  }, [open]);
  return (
    <div className="rv-select" ref={ref}>
      <button type="button" className={"rv-select-btn" + (open ? " on" : "")} aria-haspopup="menu" aria-expanded={open}
              title={path} aria-label={S.files.reviewSelectFile} onClick={() => setOpen((v) => !v)}>
        <span className="rv-select-path"><bdi dir="ltr">{path}</bdi></span>
        <IconChevronDown />
      </button>
      {open && (
        <div className="rv-menu" role="menu">
          {files.map((f) => {
            const fp = diffFileFingerprint(f);
            const done = reviewedSet.has(fp);
            const count = commentCounts[f.path] || 0;
            return (
              <button key={f.path} type="button" role="menuitemradio" aria-checked={f.path === path}
                      className={"rv-item" + (f.path === path ? " on" : "")} title={f.path}
                      onClick={() => { onSelect(f.path); setOpen(false); }}>
                <span className="rv-item-path">
                  {done && <span className="rv-done-dot" aria-hidden="true"><IconCheck /></span>}
                  {f.path}
                </span>
                {count > 0 && <span className="rv-comment-badge">{count}</span>}
                <Counts edits={f.edits} />
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function DiffView({
  root, turn, files, path, onSelect, onOpenFile, onInsertReview, onSendReview,
}: {
  root: string;
  turn: number;
  files: FileEdits[];
  path: string;
  onSelect: (path: string) => void;
  onOpenFile: (path: string) => void;
  onInsertReview?: (text: string) => void;
  onSendReview?: (text: string) => boolean;
}) {
  const S = useStrings();
  const D = S.files;
  const canGit = true;
  const [splitPref, toggleSplit] = useStoredFlag(SPLIT_KEY);
  const [wrap, toggleWrap] = useStoredFlag(WRAP_KEY);

  const storageBase = `ag_diff_review:${root}:${turn}`;
  const commentsKey = `${storageBase}:comments`;
  const reviewedKey = `${storageBase}:reviewed`;

  const [comments, setComments] = useState<DiffComment[]>(() => readSessionJson<DiffComment[]>(commentsKey, []));
  const [reviewed, setReviewed] = useState<string[]>(() => readSessionJson<string[]>(reviewedKey, []));
  const [draft, setDraft] = useState<DraftAnchor | null>(null);
  const [draftText, setDraftText] = useState("");

  useEffect(() => {
    setComments(readSessionJson<DiffComment[]>(commentsKey, []));
    setReviewed(readSessionJson<string[]>(reviewedKey, []));
    setDraft(null);
    setDraftText("");
  }, [commentsKey, reviewedKey]);

  useEffect(() => {
    try { sessionStorage.setItem(commentsKey, JSON.stringify(comments)); } catch { /* ignore quota */ }
  }, [commentsKey, comments]);

  useEffect(() => {
    try { sessionStorage.setItem(reviewedKey, JSON.stringify(reviewed)); } catch { /* ignore quota */ }
  }, [reviewedKey, reviewed]);

  const currentFile = files.find((f) => f.path === path) ?? files[0];
  const edits = currentFile?.edits ?? [];
  const currentFp = useMemo(() => (currentFile ? diffFileFingerprint(currentFile) : ""), [currentFile]);
  const reviewedSet = useMemo(() => new Set(reviewed), [reviewed]);
  const isReviewed = !!currentFp && reviewedSet.has(currentFp);

  const commentCounts = useMemo(() => {
    const out: Record<string, number> = {};
    for (const c of comments) out[c.path] = (out[c.path] || 0) + 1;
    return out;
  }, [comments]);

  const toggleReviewed = () => {
    if (!currentFp) return;
    setReviewed((prev) => (prev.includes(currentFp) ? prev.filter((x) => x !== currentFp) : [...prev, currentFp]));
  };

  const handlePickLine = (
    editIdx: number,
    hunkIdx: number,
    side: DiffCommentSide,
    lineNo: number,
    excerptFn: (start: number, end: number, side: DiffCommentSide) => string[],
    shiftKey: boolean,
  ) => {
    if (
      shiftKey
      && draft
      && !draft.editingId
      && draft.path === path
      && draft.editIdx === editIdx
      && draft.hunkIdx === hunkIdx
      && draft.side === side
    ) {
      const start = Math.min(draft.startLine, lineNo);
      const end = Math.max(draft.startLine, lineNo);
      setDraft({ ...draft, startLine: start, endLine: end, excerpt: excerptFn(start, end, side) });
      return;
    }
    setDraft({
      path,
      editIdx,
      hunkIdx,
      side,
      startLine: lineNo,
      endLine: lineNo,
      excerpt: excerptFn(lineNo, lineNo, side),
    });
    setDraftText("");
  };

  const handleSaveDraft = (body: string) => {
    if (!draft) return;
    const trimmed = body.trim();
    if (!trimmed) return;
    if (draft.editingId) {
      setComments((prev) => prev.map((c) => (c.id === draft.editingId ? { ...c, body: trimmed } : c)));
    } else {
      const id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
      const item: DiffComment = {
        id,
        path: draft.path,
        side: draft.side,
        startLine: Math.min(draft.startLine, draft.endLine),
        endLine: Math.max(draft.startLine, draft.endLine),
        excerpt: draft.excerpt,
        body: trimmed,
        createdAt: Date.now(),
      };
      setComments((prev) => [...prev, item]);
    }
    setDraft(null);
    setDraftText("");
  };

  const handleEditComment = (c: DiffComment, editIdx: number, hunkIdx: number) => {
    setDraft({
      path: c.path,
      editIdx,
      hunkIdx,
      side: c.side,
      startLine: c.startLine,
      endLine: c.endLine,
      excerpt: c.excerpt,
      editingId: c.id,
    });
    setDraftText(c.body);
  };

  const handleDeleteComment = (id: string) => {
    setComments((prev) => prev.filter((c) => c.id !== id));
    if (draft?.editingId === id) {
      setDraft(null);
      setDraftText("");
    }
  };

  const handleInsertComments = () => {
    const payload = formatDiffComments(comments);
    if (!payload || !onInsertReview) return;
    onInsertReview(payload);
    setComments([]);
    setDraft(null);
    showToast(D.diffCommentsInserted, 2500);
  };

  const handleSendComments = () => {
    const payload = formatDiffComments(comments);
    if (!payload || !onSendReview) return;
    const sent = onSendReview(payload);
    if (sent) {
      setComments([]);
      setDraft(null);
      showToast(D.diffCommentsSent, 2500);
    }
  };

  // Only additions (a new file) or only deletions: one column, whatever was picked.
  const split = splitPref && !oneSided(edits);
  const shown = useMemo(() => renderedEdits(edits), [edits]);
  const abs = expandHomePath(root.replace(/\/+$/, "") + "/" + path, getState().serverHome);
  const open = (app: "finder" | "reveal") => {
    void (app === "reveal" ? api.revealPathApi(abs) : api.openPathApi(abs, "finder"))
      .then(({ ok }) => { if (!ok) showToast(S.chat.openFailed, 2500); });
  };
  return (
    <div className="ws-browser fd-root">
      <div className="ws-preview-bar">
        {files.length > 1
          ? <FileSelect files={files} path={path} reviewedSet={reviewedSet} commentCounts={commentCounts} onSelect={onSelect} />
          : <span className="ws-preview-name rv-single" title={path}>{path}</span>}
        <span className="rv-counts"><Counts edits={edits} /></span>
        <div className="pv-actions">
          <button
            type="button"
            className={"fd-reviewed-btn" + (isReviewed ? " on" : "")}
            aria-pressed={isReviewed}
            title={D.diffMarkReviewed}
            onClick={toggleReviewed}
          >
            <IconCheck />
            <span>{D.diffReviewed}</span>
          </button>
          {canGit && <CommitBar root={root} files={files} />}
          <button type="button" className={"pv-icon" + (splitPref ? " on" : "")} aria-pressed={splitPref}
                  title={splitPref ? D.diffUnified : D.diffSplit} aria-label={D.diffSplit} onClick={toggleSplit}>
            <IconSplit />
          </button>
          <button type="button" className={"pv-icon" + (wrap ? " on" : "")} aria-pressed={wrap}
                  title={wrap ? D.diffNoWrap : D.diffWrap} aria-label={D.wrapAria} onClick={toggleWrap}>
            {wrap ? <IconNowrap /> : <IconWrap />}
          </button>
          <button type="button" className="pv-icon" title={D.diffOpenFile} aria-label={D.diffOpenFile}
                  onClick={() => onOpenFile(path)}>
            <IconFileCode />
          </button>
          <button type="button" className="pv-icon" title={S.chat.openExternal} aria-label={S.chat.openExternal}
                  onClick={() => open("finder")}>
            <IconExternal />
          </button>
          <button type="button" className="pv-icon" title={S.chat.revealInFolder} aria-label={S.chat.revealInFolder}
                  onClick={() => open("reveal")}>
            <IconFinder />
          </button>
        </div>
      </div>
      {comments.length > 0 && (
        <div className="fd-review-bar">
          <span className="fd-review-count">{D.diffCommentsCount(comments.length)}</span>
          <div className="fd-review-btns">
            {onInsertReview && (
              <button type="button" className="fd-review-btn" onClick={handleInsertComments}>
                {D.diffInsertComments}
              </button>
            )}
            {onSendReview && (
              <button type="button" className="fd-review-btn primary" onClick={handleSendComments}>
                <IconSend />
                <span>{D.diffSendComments}</span>
              </button>
            )}
          </div>
        </div>
      )}
      <div className={"fd-body" + (wrap ? " wrap" : "")} data-view={split ? "split" : "unified"}>
        {shown.truncated && <p className="fd-note">{D.diffTruncated(MAX_RENDERED_LINES)}</p>}
        {shown.edits.map((hunks, e) => (
          <div key={e} className="fd-edit">
            {shown.edits.length > 1 && <div className="fd-edit-head">{D.diffEdit(e + 1, shown.edits.length)}</div>}
            {hunks.map((h, i) => (
              <Hunk
                key={i}
                path={path}
                editIdx={e}
                hunkIdx={i}
                hunk={h}
                split={split}
                comments={comments}
                draft={draft}
                draftText={draftText}
                onPickLine={handlePickLine}
                onSaveDraft={handleSaveDraft}
                onCancelDraft={() => { setDraft(null); setDraftText(""); }}
                onEditComment={handleEditComment}
                onDeleteComment={handleDeleteComment}
              />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
