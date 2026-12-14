import { useState } from "react";
import { IconCopy } from "../icons";
import { CARD_MAX_ROWS, type ToolResultCard } from "../lib/toolResultCards";

export type ToolResultCardLabels = {
  showAll: (n: number) => string;
  showHidden?: (hidden: number, total: number) => string;
  collapse?: string;
  noMatches: string;
  truncated: (n: number) => string;
  questionsTitle: string;
  savedTo: (path: string) => string;
  copy?: string;
  copied?: string;
};

type Row =
  | { kind: "file"; path: string; count: number }
  | { kind: "line"; number: number; text: string }
  | { kind: "path"; path: string }
  | { kind: "url"; url: string }
  | { kind: "text"; text: string }
  | { kind: "section"; label: string }
  | { kind: "hit"; stamp: string; type: string; auto: boolean; snippet: string };

function cardRows(card: ToolResultCard, labels: ToolResultCardLabels): Row[] {
  if (card.kind === "read") return card.lines.map((line) => ({ kind: "line", number: line.number, text: line.text }));
  if (card.kind === "glob") return card.paths.map((path) => ({ kind: "path", path }));
  if (card.kind === "fetch") {
    return [
      ...(card.url ? [{ kind: "url", url: card.url } as Row] : []),
      ...card.lines.map((text) => ({ kind: "text", text } as Row)),
    ];
  }
  if (card.kind === "sessionSearch") {
    const hit = (entry: { stamp: string; type: string; auto: boolean; snippet: string }): Row =>
      ({ kind: "hit", stamp: entry.stamp, type: entry.type, auto: entry.auto, snippet: entry.snippet });
    return [
      ...card.hits.map(hit),
      ...(card.notes ? [{ kind: "text", text: card.notes } as Row] : []),
      ...(card.questions.length
        ? [{ kind: "section", label: labels.questionsTitle } as Row, ...card.questions.map(hit)]
        : []),
    ];
  }
  return card.files.flatMap((file) => [
    { kind: "file", path: file.path, count: file.matches.length } as Row,
    ...file.matches.map((match) => ({ kind: "line", number: match.lineNumber, text: match.line } as Row)),
  ]);
}

function renderRows(rows: Row[], keyPrefix: string, onOpenFile?: (path: string) => void) {
  return rows.map((row, index) => row.kind === "file" ? (
    <div className="trc-file" key={`${keyPrefix}f${index}`}>
      <span className="trc-path">{row.path}</span>
      <span className="trc-count">{row.count}</span>
    </div>
  ) : row.kind === "section" ? (
    <div className="trc-file" key={`${keyPrefix}s${index}`}><span className="trc-path">{row.label}</span></div>
  ) : row.kind === "path" ? (
    <div className="trc-row" key={`${keyPrefix}p${index}`}>
      {onOpenFile ? (
        <button type="button" className="trc-link" onClick={() => onOpenFile(row.path)}>{row.path}</button>
      ) : <span className="trc-text">{row.path}</span>}
    </div>
  ) : row.kind === "url" ? (
    <div className="trc-row" key={`${keyPrefix}u${index}`}>
      <a className="trc-link" href={row.url} target="_blank" rel="noreferrer">{row.url}</a>
    </div>
  ) : row.kind === "text" ? (
    <div className="trc-row" key={`${keyPrefix}t${index}`}><span className="trc-text">{row.text}</span></div>
  ) : row.kind === "hit" ? (
    <div className="trc-row" key={`${keyPrefix}h${index}`}>
      {row.stamp && <span className="trc-num">{row.stamp}</span>}
      {row.type && <span className="trc-tag">{row.auto ? `auto ${row.type}` : row.type}</span>}
      <span className="trc-text">{row.snippet}</span>
    </div>
  ) : (
    <div className="trc-row" key={`${keyPrefix}l${index}`}>
      <span className="trc-num">{row.number}</span>
      <span className="trc-text">{row.text}</span>
    </div>
  ));
}

/** What a read / grep / glob / fetch / search call actually returned, in place of the raw dump. */
export function ToolResultCardView({ card, labels, rawText, onOpenFile }: {
  card: ToolResultCard;
  labels: ToolResultCardLabels;
  rawText?: string;
  onOpenFile?: (path: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const copyBtn = rawText && labels.copy ? (
    <button
      type="button"
      className="tool-copy-btn"
      aria-label={labels.copy}
      onClick={() => {
        if (!navigator.clipboard?.writeText) return;
        void navigator.clipboard.writeText(rawText).then(() => {
          setCopied(true);
          window.setTimeout(() => setCopied(false), 1500);
        });
      }}
    >
      <IconCopy />
      <span>{copied ? (labels.copied || labels.copy) : labels.copy}</span>
    </button>
  ) : null;
  const all = cardRows(card, labels);
  // File reads follow dsh's ReadBlock: show the first few lines and last few
  // lines with the middle collapsed so both top imports and tail are visible.
  const splitMiddle = card.kind === "read" && all.length > CARD_MAX_ROWS;
  const headCount = Math.ceil(CARD_MAX_ROWS / 2);
  const tailCount = CARD_MAX_ROWS - headCount;
  const middleHidden = splitMiddle ? all.length - CARD_MAX_ROWS : 0;
  if (splitMiddle) {
    return (
      <div className="trc-wrap">
        {copyBtn && <div className="tool-res-head">{copyBtn}</div>}
      <div className="trc">
        {expanded
          ? renderRows(all, "a", onOpenFile)
          : renderRows(all.slice(0, headCount), "h", onOpenFile)}
        <button type="button" className="trc-more trc-fold" aria-expanded={expanded}
                onClick={() => setExpanded((v) => !v)}>
          {expanded
            ? (labels.collapse ?? labels.showAll(all.length))
            : (labels.showHidden ? labels.showHidden(middleHidden, all.length) : labels.showAll(all.length))}
        </button>
        {!expanded && renderRows(all.slice(all.length - tailCount), "t", onOpenFile)}
        {card.note && <div className="trc-note">{card.note}</div>}
      </div>
      </div>
    );
  }
  const shown = expanded ? all : all.slice(0, CARD_MAX_ROWS);
  const hidden = all.length - shown.length;
  return (
    <div className="trc-wrap">
      {copyBtn && <div className="tool-res-head">{copyBtn}</div>}
    <div className="trc">
      {card.kind === "grep" && card.total === 0 && <div className="trc-note">{labels.noMatches}</div>}
      {renderRows(shown, "r", onOpenFile)}
      {hidden > 0 && (
        <button type="button" className="trc-more" onClick={() => setExpanded(true)}>{labels.showAll(all.length)}</button>
      )}
      {card.kind === "read" && card.note && <div className="trc-note">{card.note}</div>}
      {card.kind === "grep" && card.truncated > 0 && <div className="trc-note">{labels.truncated(card.truncated)}</div>}
      {card.kind === "fetch" && card.savePath && <div className="trc-note">{labels.savedTo(card.savePath)}</div>}
    </div>
    </div>
  );
}
