/**
 * One round's edits, dsh's review tab: a file selector (every file the reply
 * changed, with its +/- counts) over the selected file's diff, drawn like
 * dsh's FileDiff: a hunk header per hunk, old/new line numbers, red/green rows
 * with a marker bar, unified or side-by-side, wrap on or off. Supports
 * line-level inline review comments (click or Shift+click range) with
 * deterministic send-back to the agent.
 */
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconChevronDown, IconChevronUp, IconExternal, IconFileCode, IconFinder,
  IconFoldVertical, IconNowrap, IconPencil, IconPlus, IconSend, IconSplit,
  IconTrash, IconUnfoldVertical, IconWrap,
} from "../icons";
import {
  formatDiffComments, type DiffComment, type DiffCommentSide,
} from "../lib/diffComments";
import {
  computeDiffGaps, diffCounts, expandGapState, hunkHeader, hunkRows, renderedEdits,
  sliceGapRows, splitFileLines, splitRows, verifyFileMatchesHunks,
  EXPAND_STEP, MAX_RENDERED_LINES, type DiffGap, type DiffHunk, type DiffRow,
  type FileEdits, type GapExpansion,
} from "../lib/fileDiff";
import { resolveHostPath, splitExternalTarget } from "../lib/filePath";
import { useRememberScroll } from "../lib/previewScroll";
import { getState, showToast } from "../store";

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

type LineHandlers = {
  path: string;
  editIdx: number;
  hunkIdx: number;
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
};

/** Expanded unchanged context rows (top/bottom of a gap), sharing full inline comment support. */
function ContextRows({ rows, ...ctx }: LineHandlers & { rows: DiffRow[] }) {
  const D = useStrings().files;
  if (!rows.length) return null;
  const {
    path, editIdx, hunkIdx, split, comments, draft, draftText,
    onPickLine, onSaveDraft, onCancelDraft, onEditComment, onDeleteComment,
  } = ctx;

  const excerptFor = (start: number, end: number, side: DiffCommentSide): string[] => {
    const lo = Math.min(start, end);
    const hi = Math.max(start, end);
    const out: string[] = [];
    for (const r of rows) {
      const no = side === "old" ? r.old : r.new;
      if (no != null && no >= lo && no <= hi) out.push(r.text);
    }
    return out;
  };

  const inDraft = (no: number | null) => {
    if (!draft || draft.path !== path || draft.editIdx !== editIdx || draft.hunkIdx !== hunkIdx) return false;
    if (draft.side !== "new" || no == null) return false;
    return no >= Math.min(draft.startLine, draft.endLine) && no <= Math.max(draft.startLine, draft.endLine);
  };

  const draftHere = draft
    && draft.path === path
    && draft.editIdx === editIdx
    && draft.hunkIdx === hunkIdx
    ? draft
    : null;
  const draftAnchorLine = draftHere ? Math.max(draftHere.startLine, draftHere.endLine) : null;

  const commentsAt = (no: number | null) =>
    no == null
      ? []
      : comments.filter((c) => c.path === path && c.side === "new" && Math.max(c.startLine, c.endLine) === no);

  return (
    <>
      {rows.map((row) => {
        const lineNo = row.new ?? null;
        const clickable = lineNo != null;
        const sel = clickable && inDraft(lineNo);
        const rowComments = commentsAt(lineNo);
        const showDraft = !!draftHere && draftHere.side === "new" && draftAnchorLine === lineNo;
        return (
          <Fragment key={lineNo ?? row.old}>
            {split ? (
              <div className="fd-split">
                {[row.old, row.new].map((no, sideIdx) => (
                  <span
                    key={sideIdx}
                    className={"fd-cell fd-context" + (clickable ? " clickable" : "") + (sel ? " selected" : "")}
                    title={clickable ? D.diffAddComment : undefined}
                    onClick={clickable ? (e) => onPickLine(editIdx, hunkIdx, "new", lineNo, excerptFor, e.shiftKey) : undefined}
                  >
                    <span className="fd-no">{no ?? ""}</span>
                    <span className="fd-text">{row.text}</span>
                  </span>
                ))}
              </div>
            ) : (
              <div
                className={"fd-line fd-context" + (clickable ? " clickable" : "") + (sel ? " selected" : "")}
                title={clickable ? D.diffAddComment : undefined}
                onClick={clickable ? (e) => onPickLine(editIdx, hunkIdx, "new", lineNo, excerptFor, e.shiftKey) : undefined}
              >
                <span className="fd-no">
                  {clickable && <span className="fd-add-mark" aria-hidden="true"><IconPlus /></span>}
                  {row.old ?? ""}
                </span>
                <span className="fd-no">{row.new ?? ""}</span>
                <span className="fd-sign">{" "}</span>
                <span className="fd-text">{row.text}</span>
              </div>
            )}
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
    </>
  );
}

/** Quiet t3code-style hunk separator bar to reveal hidden unchanged lines. */
function GapBar({
  gap, remaining, hunkMeta, onExpand,
}: {
  gap: DiffGap;
  remaining: number;
  hunkMeta?: string;
  onExpand: (dir: "down" | "up" | "all") => void;
}) {
  const D = useStrings().files;
  if (remaining <= 0) return null;
  const small = remaining <= EXPAND_STEP;
  return (
    <div className="fd-gap" role="group" aria-label={D.diffUnmodifiedLines(remaining)}>
      <div className="fd-gap-actions">
        {gap.position === "top" && (
          small ? (
            <button type="button" className="fd-gap-btn" onClick={() => onExpand("all")}>
              <IconChevronUp /><span>{D.diffExpandGapAll(remaining)}</span>
            </button>
          ) : (
            <>
              <button type="button" className="fd-gap-btn" onClick={() => onExpand("up")}>
                <IconChevronUp /><span>{D.diffExpandUp(EXPAND_STEP)}</span>
              </button>
              <button type="button" className="fd-gap-btn muted" onClick={() => onExpand("all")}>
                <IconUnfoldVertical /><span>{D.diffExpandGapAll(remaining)}</span>
              </button>
            </>
          )
        )}
        {gap.position === "middle" && (
          small ? (
            <button type="button" className="fd-gap-btn" onClick={() => onExpand("all")}>
              <IconUnfoldVertical /><span>{D.diffExpandGapAll(remaining)}</span>
            </button>
          ) : (
            <>
              <button type="button" className="fd-gap-btn" onClick={() => onExpand("down")}>
                <IconChevronDown /><span>{D.diffExpandDown(EXPAND_STEP)}</span>
              </button>
              <button type="button" className="fd-gap-btn muted" onClick={() => onExpand("all")}>
                <IconUnfoldVertical /><span>{D.diffUnmodifiedLines(remaining)}</span>
              </button>
              <button type="button" className="fd-gap-btn" onClick={() => onExpand("up")}>
                <IconChevronUp /><span>{D.diffExpandUp(EXPAND_STEP)}</span>
              </button>
            </>
          )
        )}
        {gap.position === "bottom" && (
          small ? (
            <button type="button" className="fd-gap-btn" onClick={() => onExpand("all")}>
              <IconChevronDown /><span>{D.diffExpandGapAll(remaining)}</span>
            </button>
          ) : (
            <>
              <button type="button" className="fd-gap-btn" onClick={() => onExpand("down")}>
                <IconChevronDown /><span>{D.diffExpandDown(EXPAND_STEP)}</span>
              </button>
              <button type="button" className="fd-gap-btn muted" onClick={() => onExpand("all")}>
                <IconUnfoldVertical /><span>{D.diffExpandGapAll(remaining)}</span>
              </button>
            </>
          )
        )}
      </div>
      {hunkMeta && <span className="fd-gap-meta">{hunkMeta}</span>}
    </div>
  );
}

function Hunk({
  path, editIdx, hunkIdx, hunk, split, showHeader = true, comments, draft, draftText,
  onPickLine, onSaveDraft, onCancelDraft, onEditComment, onDeleteComment,
}: LineHandlers & {
  hunk: DiffHunk;
  showHeader?: boolean;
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
      {showHeader && <div className="fd-hunk-head">{hunkHeader(hunk)}</div>}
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
  files, path, commentCounts, onSelect,
}: {
  files: FileEdits[];
  path: string;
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
            const count = commentCounts[f.path] || 0;
            return (
              <button key={f.path} type="button" role="menuitemradio" aria-checked={f.path === path}
                      className={"rv-item" + (f.path === path ? " on" : "")} title={f.path}
                      onClick={() => { onSelect(f.path); setOpen(false); }}>
                <span className="rv-item-path">{f.path}</span>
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
  root, scope, turn, files, path, active = true, scrollKey = "", onSelect, onOpenFile, onInsertReview, onSendReview,
}: {
  root: string;
  scope?: api.WorkspaceScope;
  turn: number;
  files: FileEdits[];
  path: string;
  active?: boolean;
  scrollKey?: string;
  onSelect: (path: string) => void;
  onOpenFile: (path: string) => void;
  onInsertReview?: (text: string) => void;
  onSendReview?: (text: string) => boolean;
}) {
  const S = useStrings();
  const D = S.files;
  const [split, toggleSplit] = useStoredFlag(SPLIT_KEY);
  const [wrap, toggleWrap] = useStoredFlag(WRAP_KEY);
  const bodyRef = useRef<HTMLDivElement>(null);

  const storageBase = `ag_diff_review:${root}:${turn}`;
  const commentsKey = `${storageBase}:comments`;

  const [comments, setComments] = useState<DiffComment[]>(() => readSessionJson<DiffComment[]>(commentsKey, []));
  const [draft, setDraft] = useState<DraftAnchor | null>(null);
  const [draftText, setDraftText] = useState("");
  const [fileLines, setFileLines] = useState<string[] | null>(null);
  const [expansions, setExpansions] = useState<Record<string, GapExpansion>>({});

  useEffect(() => {
    setComments(readSessionJson<DiffComment[]>(commentsKey, []));
    setDraft(null);
    setDraftText("");
  }, [commentsKey]);

  useEffect(() => {
    try { sessionStorage.setItem(commentsKey, JSON.stringify(comments)); } catch { /* ignore quota */ }
  }, [commentsKey, comments]);

  const currentFile = files.find((f) => f.path === path) ?? files[0];
  const targetPath = currentFile?.path ?? path;
  const edits = currentFile?.edits ?? [];

  useRememberScroll(bodyRef, {
    scrollKey,
    active,
    ready: edits.length > 0,
    contentToken: `${targetPath}:${split}:${wrap}:${fileLines?.length ?? 0}`,
  });

  // Load current file lines once per selected file to support expanding unchanged lines.
  useEffect(() => {
    let cancelled = false;
    setFileLines(null);
    setExpansions({});
    if (!targetPath || !root) return;
    const { targetRoot, targetRel, isExternal } = splitExternalTarget(targetPath, root);
    const target: api.WorkspaceTarget = !isExternal && scope ? scope : targetRoot;
    void (async () => {
      let resp = await api.fetchWorkspacePreview(target, targetRel);
      if (cancelled) return;
      if (!resp.ok && resp.status === 404 && !isExternal) {
        const res = await api.resolveWorkspacePath(target, targetRel);
        if (cancelled) return;
        if (res.ok && res.data?.resolved) {
          resp = await api.fetchWorkspacePreview(target, res.data.resolved);
          if (cancelled) return;
        }
      }
      if (resp.ok && resp.data && typeof resp.data.content === "string") {
        setFileLines(splitFileLines(resp.data.content));
      }
    })();
    return () => { cancelled = true; };
  }, [root, scope, targetPath]);

  const commentCounts = useMemo(() => {
    const out: Record<string, number> = {};
    for (const c of comments) out[c.path] = (out[c.path] || 0) + 1;
    return out;
  }, [comments]);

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

  const shown = useMemo(() => renderedEdits(edits), [edits]);

  const editGaps = useMemo(() => {
    if (!fileLines || fileLines.length === 0) return shown.edits.map(() => null as Map<number, DiffGap> | null);
    return shown.edits.map((hunks) => {
      if (!verifyFileMatchesHunks(hunks, fileLines)) return null;
      const map = new Map<number, DiffGap>();
      for (const g of computeDiffGaps(hunks, fileLines.length)) map.set(g.index, g);
      return map;
    });
  }, [shown.edits, fileLines]);

  const { hasExpandableGaps, anyRemainingHidden } = useMemo(() => {
    let hasAny = false;
    let remainingAny = false;
    editGaps.forEach((gapMap, eIdx) => {
      if (!gapMap) return;
      gapMap.forEach((gap, gIdx) => {
        hasAny = true;
        const exp = expansions[`${eIdx}:${gIdx}`];
        const total = gap.newEnd - gap.newStart + 1;
        const shownCount = (exp?.fromTop ?? 0) + (exp?.fromBottom ?? 0);
        if (shownCount < total) remainingAny = true;
      });
    });
    return { hasExpandableGaps: hasAny, anyRemainingHidden: remainingAny };
  }, [editGaps, expansions]);

  const expandGap = (eIdx: number, gap: DiffGap, dir: "down" | "up" | "all") => {
    const key = `${eIdx}:${gap.index}`;
    setExpansions((prev) => ({ ...prev, [key]: expandGapState(gap, prev[key], dir) }));
  };

  const toggleAllUnchanged = () => {
    if (!anyRemainingHidden) {
      setExpansions({});
      return;
    }
    const next: Record<string, GapExpansion> = {};
    editGaps.forEach((gapMap, eIdx) => {
      if (!gapMap) return;
      gapMap.forEach((gap, gIdx) => {
        next[`${eIdx}:${gIdx}`] = expandGapState(gap, undefined, "all");
      });
    });
    setExpansions(next);
  };

  const abs = resolveHostPath(targetPath, root, getState().serverHome);
  const open = (app: "editor" | "reveal") => {
    const launch = (hostPath: string) =>
      app === "reveal" ? api.revealPathApi(hostPath) : api.openPathApi(hostPath, "editor");
    void launch(abs).then(async ({ ok, status, data }) => {
      if (ok) return;
      if (status === 404) {
        const res = await api.resolveWorkspacePath(scope ?? root, targetPath);
        if (res.ok && res.data?.resolved) {
          const resolvedAbs = resolveHostPath(res.data.resolved, root, getState().serverHome);
          const retry = await launch(resolvedAbs);
          if (retry.ok) return;
          showToast((retry.data as any)?.detail || S.chat.openFailed, 2500);
          return;
        }
      }
      showToast((data as any)?.detail || S.chat.openFailed, 2500);
    });
  };
  return (
    <div className="ws-browser fd-root">
      <div className="ws-preview-bar">
        {files.length > 1
          ? <FileSelect files={files} path={targetPath} commentCounts={commentCounts} onSelect={onSelect} />
          : <span className="ws-preview-name rv-single" title={targetPath}>{targetPath}</span>}
        <span className="rv-counts"><Counts edits={edits} /></span>
        <div className="pv-actions">
          {hasExpandableGaps && (
            <button
              type="button"
              className={"pv-icon" + (!anyRemainingHidden ? " on" : "")}
              aria-pressed={!anyRemainingHidden}
              title={anyRemainingHidden ? D.diffExpandAll : D.diffCollapseAll}
              aria-label={anyRemainingHidden ? D.diffExpandAll : D.diffCollapseAll}
              onClick={toggleAllUnchanged}
            >
              {anyRemainingHidden ? <IconUnfoldVertical /> : <IconFoldVertical />}
            </button>
          )}
          <button type="button" className={"pv-icon" + (split ? " on" : "")} aria-pressed={split}
                  title={split ? D.diffUnified : D.diffSplit} aria-label={D.diffSplit} onClick={toggleSplit}>
            <IconSplit />
          </button>
          <button type="button" className={"pv-icon" + (wrap ? " on" : "")} aria-pressed={wrap}
                  title={wrap ? D.diffNoWrap : D.diffWrap} aria-label={D.wrapAria} onClick={toggleWrap}>
            {wrap ? <IconNowrap /> : <IconWrap />}
          </button>
          <button type="button" className="pv-icon" title={D.diffOpenFile} aria-label={D.diffOpenFile}
                  onClick={() => onOpenFile(targetPath)}>
            <IconFileCode />
          </button>
          <button type="button" className="pv-icon" title={D.openInEditor} aria-label={D.openInEditor}
                  onClick={() => open("editor")}>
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
      <div ref={bodyRef} className={"fd-body" + (wrap ? " wrap" : "")} data-view={split ? "split" : "unified"}>
        {shown.truncated && <p className="fd-note">{D.diffTruncated(MAX_RENDERED_LINES)}</p>}
        {shown.edits.map((hunks, e) => {
          const gapMap = editGaps[e];
          const expandable = gapMap !== null && fileLines !== null;
          const renderGap = (gIdx: number, meta?: string) => {
            if (!expandable || !gapMap) return null;
            const gap = gapMap.get(gIdx);
            if (!gap) return null;
            const { topRows, remaining, bottomRows } = sliceGapRows(gap, expansions[`${e}:${gIdx}`], fileLines);
            const shared = {
              path: targetPath,
              editIdx: e,
              hunkIdx: -(gIdx + 1),
              split,
              comments,
              draft,
              draftText,
              onPickLine: handlePickLine,
              onSaveDraft: handleSaveDraft,
              onCancelDraft: () => { setDraft(null); setDraftText(""); },
              onEditComment: handleEditComment,
              onDeleteComment: handleDeleteComment,
            };
            return (
              <Fragment key={`gap-${gIdx}`}>
                <ContextRows {...shared} rows={topRows} />
                <GapBar gap={gap} remaining={remaining} hunkMeta={meta} onExpand={(dir) => expandGap(e, gap, dir)} />
                <ContextRows {...shared} rows={bottomRows} />
              </Fragment>
            );
          };
          return (
            <div key={e} className="fd-edit">
              {shown.edits.length > 1 && <div className="fd-edit-head">{D.diffEdit(e + 1, shown.edits.length)}</div>}
              {hunks.map((h, i) => (
                <Fragment key={i}>
                  {expandable && renderGap(i, hunkHeader(h))}
                  <Hunk
                    path={targetPath}
                    editIdx={e}
                    hunkIdx={i}
                    hunk={h}
                    split={split}
                    showHeader={!expandable}
                    comments={comments}
                    draft={draft}
                    draftText={draftText}
                    onPickLine={handlePickLine}
                    onSaveDraft={handleSaveDraft}
                    onCancelDraft={() => { setDraft(null); setDraftText(""); }}
                    onEditComment={handleEditComment}
                    onDeleteComment={handleDeleteComment}
                  />
                </Fragment>
              ))}
              {expandable && renderGap(hunks.length)}
            </div>
          );
        })}
      </div>
    </div>
  );
}
