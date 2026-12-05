import { useState } from "react";
import { CARD_MAX_ROWS, type ToolResultCard } from "../lib/toolResultCards";

export type ToolResultCardLabels = {
  showAll: (n: number) => string;
  noMatches: string;
  truncated: (n: number) => string;
};

type Row =
  | { kind: "file"; path: string; count: number }
  | { kind: "line"; number: number; text: string }
  | { kind: "path"; path: string };

function cardRows(card: ToolResultCard): Row[] {
  if (card.kind === "read") return card.lines.map((line) => ({ kind: "line", number: line.number, text: line.text }));
  if (card.kind === "glob") return card.paths.map((path) => ({ kind: "path", path }));
  return card.files.flatMap((file) => [
    { kind: "file", path: file.path, count: file.matches.length } as Row,
    ...file.matches.map((match) => ({ kind: "line", number: match.lineNumber, text: match.line } as Row)),
  ]);
}

/** What a read / grep / glob call actually returned, in place of the raw dump. */
export function ToolResultCardView({ card, labels, onOpenFile }: {
  card: ToolResultCard;
  labels: ToolResultCardLabels;
  onOpenFile?: (path: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const all = cardRows(card);
  const shown = expanded ? all : all.slice(0, CARD_MAX_ROWS);
  const hidden = all.length - shown.length;
  return (
    <div className="trc">
      {card.kind === "grep" && card.total === 0 && <div className="trc-note">{labels.noMatches}</div>}
      {shown.map((row, index) => row.kind === "file" ? (
        <div className="trc-file" key={`f${index}`}>
          <span className="trc-path">{row.path}</span>
          <span className="trc-count">{row.count}</span>
        </div>
      ) : row.kind === "path" ? (
        <div className="trc-row" key={`p${index}`}>
          {onOpenFile ? (
            <button type="button" className="trc-link" onClick={() => onOpenFile(row.path)}>{row.path}</button>
          ) : <span className="trc-text">{row.path}</span>}
        </div>
      ) : (
        <div className="trc-row" key={`l${index}`}>
          <span className="trc-num">{row.number}</span>
          <span className="trc-text">{row.text}</span>
        </div>
      ))}
      {hidden > 0 && (
        <button type="button" className="trc-more" onClick={() => setExpanded(true)}>{labels.showAll(all.length)}</button>
      )}
      {card.kind === "read" && card.note && <div className="trc-note">{card.note}</div>}
      {card.kind === "grep" && card.truncated > 0 && <div className="trc-note">{labels.truncated(card.truncated)}</div>}
    </div>
  );
}