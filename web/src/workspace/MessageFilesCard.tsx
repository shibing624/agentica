import { useMemo, useState } from "react";
import { useStrings } from "../i18n";
import { FileTypeIcon, IconChevronDown } from "../icons";
import type { FileEdit } from "../lib/fileEdits";
import { diffCounts, fileDiffsOf, type FileEdits } from "../lib/fileDiff";
import { isAbsOrHomePath } from "../lib/filePath";
import { messageEdits } from "../lib/messageFiles";
import { baseName } from "../lib/panelTabs";

/** Edited rows shown before the fold (dsh's turn-changes card). */
const MAX_VISIBLE_EDITED = 4;

function Counts({ added, removed }: { added: number; removed: number }) {
  return <><span className="add">+{added.toLocaleString()}</span><span className="del">-{removed.toLocaleString()}</span></>;
}

function absPath(workspace: string, rel: string) {
  if (isAbsOrHomePath(rel)) return rel;
  return workspace.replace(/\/+$/, "") + "/" + rel;
}

/**
 * Recorded edits belong to the turn, even if a file isn't there anymore.
 * Only edited/changed files render a turn-tail card (dsh `ChangedFiles`);
 * read/mentioned files link inline in prose instead of adding a card.
 */
export function MessageFilesCard({
  steps, workspace, onOpenFile, onOpenDiff, live,
}: {
  steps?: Array<Record<string, any>>;
  workspace: string | null;
  onOpenFile: (path: string) => void;
  /** Open this round's review tab on `path`; `files` is every file the round changed. */
  onOpenDiff: (files: FileEdits[], path: string) => void;
  live?: boolean;
}) {
  const S = useStrings();
  const edits = useMemo(() => live ? [] : messageEdits(steps, workspace), [live, steps, workspace]);
  const diffs = useMemo(() => edits.length ? fileDiffsOf(steps, workspace) : new Map<string, FileEdits>(), [edits, steps, workspace]);

  const [expanded, setExpanded] = useState(false);
  if (live || !workspace || !edits.length) return null;

  const edited = edits.map((edit) => {
    const diff = diffs.get(edit.path);
    return diff ? { ...edit, ...diffCounts(diff.edits) } : edit;
  });
  const reviewFiles = edited.flatMap(({ path }) => {
    const diff = diffs.get(path);
    return diff ? [diff] : [];
  });
  const pick = (path: string) => diffs.has(path) ? onOpenDiff(reviewFiles, path) : onOpenFile(path);

  const row = (edit: FileEdit) => {
    const rel = edit.path;
    const diff = diffs.get(rel);
    return <li key={rel} className="mfc-row">
      <button type="button" className="mfc-path" title={absPath(workspace, rel)}
              aria-label={`${diff ? S.chat.openDiff : S.chat.openPreview}: ${rel}`}
              onClick={() => diff ? onOpenDiff(reviewFiles, rel) : onOpenFile(rel)}>
        <span className="files-path">{rel}</span>
        <span className="mfc-diff"><Counts added={edit.added} removed={edit.removed} /></span>
      </button>
    </li>;
  };

  const single = edited.length === 1 ? edited[0] : undefined;
  const added = edited.reduce((n, e) => n + e.added, 0);
  const removed = edited.reduce((n, e) => n + e.removed, 0);
  return <div className="msg-files-card mfc-edits">
    <button type="button" className="mfc-head mfc-head-btn"
            title={single ? absPath(workspace, single.path) : S.chat.openRoundReview}
            onClick={() => pick(single?.path ?? reviewFiles[0]?.path ?? edited[0].path)}>
      <span className="mfc-icon"><FileTypeIcon path={single?.path} kind={single ? undefined : "code"} size={20} /></span>
      <span className="mfc-head-text">
        <span className="mfc-title">{single ? S.chat.fileEdited(baseName(single.path)) : S.chat.filesEdited(edited.length)}</span>
        <span className="mfc-sub">
          <span className="mfc-total"><Counts added={added} removed={removed} /></span>
          <span className="mfc-hint">{S.chat.filesPreviewHint}</span>
        </span>
      </span>
    </button>
    {!single && <ul className="mfc-body">{(expanded ? edited : edited.slice(0, MAX_VISIBLE_EDITED)).map((e) => row(e))}</ul>}
    {!single && edited.length > MAX_VISIBLE_EDITED && (
      <button type="button" className={`msg-files-more${expanded ? " open" : ""}`} aria-expanded={expanded} onClick={() => setExpanded((v) => !v)}>
        <span>{expanded ? S.chat.showLess : S.chat.allFiles(edited.length)}</span><IconChevronDown />
      </button>
    )}
  </div>;
}
