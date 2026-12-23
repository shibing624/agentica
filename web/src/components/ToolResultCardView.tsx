import { memo, useState, type ReactNode } from "react";
import { CopyIconButton } from "./CopyButton";
import { useStrings } from "../i18n";
import { hunkRows, MAX_RENDERED_LINES, parseFileDiffs, renderedEdits } from "../lib/fileDiff";
import { normalizeMentionedPath } from "../lib/filePath";
import { formatToolDisplay, parseToolArgs, synthesizeToolDiff } from "../lib/toolDisplay";
import { CARD_MAX_ROWS, parseToolResultCard, type ToolResultCard } from "../lib/toolResultCards";
import { parseShellOutput, toolResultTone } from "../lib/workActivity";

export function CopyResultButton({ text }: { text: string }) {
  return (
    <CopyIconButton
      className="tool-copy-btn"
      text={text}
      onClick={(e) => {
        e.preventDefault(); // Copying inside a summary must not toggle its disclosure.
        e.stopPropagation();
      }}
    />
  );
}

export function ToolResultBox({ text, children }: { text: string; children: ReactNode }) {
  return (
    <div className="tool-res-box">
      <CopyResultButton text={text} />
      {children}
    </div>
  );
}

export const ToolDiff = memo(function ToolDiff({ diff }: { diff: string }) {
  const S = useStrings();
  const files = parseFileDiffs(diff);
  if (!files.length) return <pre className="step-pre out">{diff}</pre>;
  const { edits, truncated } = renderedEdits(files.map(f => f.hunks));
  const clip = /\n(\.\.\. \(\d+ more chars\))$/.exec(diff);
  return (
    <div className="work-tool-diff fd-root fd-body wrap">
      {edits.map((hunks, i) => (
        <div className="fd-edit" key={i}>
          {files.length > 1 && <div className="trc-file">{files[i].path}</div>}
          {hunks.map((hunk, j) => (
            <div className="fd-hunk" key={j}>
              {hunkRows(hunk).map((row, k) => (
                <div className={`fd-line fd-${row.kind}`} key={k}>
                  <span className="fd-no">{row.old}</span>
                  <span className="fd-no">{row.new}</span>
                  <span className="fd-sign">{row.kind === "add" ? "+" : row.kind === "del" ? "-" : " "}</span>
                  <span className="fd-text">{row.text}</span>
                </div>
              ))}
            </div>
          ))}
        </div>
      ))}
      {truncated && <div className="trc-note">{S.files.diffTruncated(MAX_RENDERED_LINES)}</div>}
      {clip && <div className="trc-note">{clip[1]}</div>}
    </div>
  );
});

export type ToolResultCardLabels = {
  showAll: (n: number) => string;
  showHidden?: (hidden: number, total: number) => string;
  collapse?: string;
  noMatches: string;
  truncated: (n: number) => string;
  questionsTitle: string;
  savedTo: (path: string) => string;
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
export function ToolResultCardView({ card, labels, onOpenFile }: {
  card: ToolResultCard;
  labels: ToolResultCardLabels;
  onOpenFile?: (path: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const all = cardRows(card, labels);
  // File reads follow dsh's ReadBlock: show the first few lines and last few
  // lines with the middle collapsed so both top imports and tail are visible.
  const splitMiddle = card.kind === "read" && all.length > CARD_MAX_ROWS;
  const headCount = Math.ceil(CARD_MAX_ROWS / 2);
  const tailCount = CARD_MAX_ROWS - headCount;
  const middleHidden = splitMiddle ? all.length - CARD_MAX_ROWS : 0;
  if (splitMiddle) {
    return (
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
    );
  }
  const shown = expanded ? all : all.slice(0, CARD_MAX_ROWS);
  const hidden = all.length - shown.length;
  return (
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
  );
}

function promptCwdLabel(cwd: string): string {
  const trimmed = cwd.replace(/[/\\]+$/, "");
  const seg = trimmed.split(/[/\\]/).pop();
  return seg || "$";
}

/** deepseek-harness `TerminalBlock` style card for `execute` / `bash` tool calls. */
export function TerminalCard({
  command, workDir, resultText, running, isError, recordedExitCode, bgLogPath, onOpenFile,
}: {
  command: string;
  workDir: string;
  resultText: string;
  running: boolean;
  isError: boolean;
  recordedExitCode?: number | null;
  bgLogPath?: string;
  onOpenFile?: (path: string) => void;
}) {
  const S = useStrings();
  const { output, exitCode } = parseShellOutput(resultText, isError, recordedExitCode);
  const tone = toolResultTone(isError, exitCode);
  const hasNonZeroExit = exitCode !== null && exitCode !== 0;
  const dotState = running ? "running" : isError ? "error" : hasNonZeroExit ? "neutral" : "done";
  const stateLabel = S.chat.taskStatus(running ? "running" : isError ? "error" : "completed");
  const cwdLabel = promptCwdLabel(workDir);
  const cmdBody = command.endsWith("\n") ? command.slice(0, -1) : command;
  const cmdLines = (cmdBody || "").split("\n");
  const empty = !output.trim();
  const showBody = !running || !empty;
  const openableBgLog = bgLogPath && onOpenFile
    ? normalizeMentionedPath(bgLogPath, workDir || null)
    : null;
  return (
    <div className={"term-card" + (running ? " running" : "") + (tone !== "neutral" ? ` ${tone}` : "") + (showBody ? " has-body" : "")}>
      <div className="term-card-head">
        <div className="term-prompt">
          <span className="term-sr-state">{stateLabel}</span>
          {cmdLines.map((line, i) => (
            <div key={i} className="term-prompt-line">
              {i === 0 && (
                <span className={"term-state-dot " + dotState} aria-hidden />
              )}
              <span className="term-cwd">{i === 0 ? cwdLabel : "$"}</span>
              <span className="term-cmd">{line}</span>
            </div>
          ))}
        </div>
        {!running && hasNonZeroExit && (
          <span className="term-exit" data-tone={tone}>
            {tone === "error" && <span className="wr-exit-dot" aria-hidden />}
            {S.chat.bgExitCode(exitCode)}
          </span>
        )}
        {openableBgLog && onOpenFile && (
          <button type="button" className="term-copy" title={S.chat.bgOpenLogTip} onClick={() => onOpenFile(openableBgLog)}>
            {S.chat.bgOpenLog}
          </button>
        )}
        {empty && command && <CopyResultButton text={command} />}
      </div>
      {showBody && (
        empty ? (
          <div className="term-empty">(no output)</div>
        ) : (
          <ToolResultBox text={output}>
            <pre className={"term-output" + (isError ? " err" : "")}>{output}</pre>
          </ToolResultBox>
        )
      )}
    </div>
  );
}

/** Rich tool call detail renderer for subagent steps (mirrors outer WorkGroup styling). */
export function SubagentToolDetailView({
  name,
  argsStr,
  result,
  diff,
  isError = false,
  running = false,
  exitCode,
  headerSummary = "",
}: {
  name: string;
  argsStr: string;
  result: string | null;
  diff?: string | null;
  isError?: boolean;
  running?: boolean;
  exitCode?: number | null;
  headerSummary?: string;
}) {
  const S = useStrings();
  const args = parseToolArgs(argsStr);
  const resultText = result ?? "";

  if (name === "execute" || name === "bash" || name === "shell") {
    return (
      <TerminalCard
        command={String(args.command ?? argsStr)}
        workDir={String(args.work_dir ?? "")}
        resultText={resultText}
        running={running}
        isError={isError}
        recordedExitCode={exitCode}
      />
    );
  }

  const card = !running && !isError && resultText ? parseToolResultCard(name, resultText) : null;
  if (card) {
    const query = formatToolDisplay(name, args);
    return (
      <div className="sa-tool-rich">
        {query && query !== headerSummary && <div className="sa-tool-meta"><code>{query}</code></div>}
        <ToolResultBox text={resultText}>
          <ToolResultCardView
            card={card}
            labels={{
              showAll: S.chat.cardShowAll,
              showHidden: S.chat.cardShowHidden,
              collapse: S.chat.cardCollapse,
              noMatches: S.chat.cardNoMatches,
              truncated: S.chat.cardTruncated,
              questionsTitle: S.chat.cardQuestionsTitle,
              savedTo: S.chat.cardSavedTo,
            }}
          />
        </ToolResultBox>
      </div>
    );
  }

  if (name === "edit_file" || name === "apply_patch") {
    const resolvedDiff = (!isError && (diff || synthesizeToolDiff(name, args))) || "";
    const targetLabel = formatToolDisplay(name, args);
    return (
      <div className="sa-tool-rich">
        {targetLabel && targetLabel !== headerSummary && <div className="sa-tool-meta"><code>{targetLabel}</code></div>}
        {resolvedDiff ? (
          <ToolResultBox text={resolvedDiff}>
            <ToolDiff diff={resolvedDiff} />
          </ToolResultBox>
        ) : argsStr ? (
          <div className="task-step-block">
            <div className="task-step-block-head">
              <span>{S.chat.taskStepArgs}</span>
              <CopyResultButton text={argsStr} />
            </div>
            <pre className="task-step-pre">{argsStr}</pre>
          </div>
        ) : null}
        {resultText && (isError || !resolvedDiff) && (
          <ToolResultBox text={resultText}>
            <pre className={"step-pre out" + (isError ? " err" : "")}>{resultText}</pre>
          </ToolResultBox>
        )}
      </div>
    );
  }

  if (name === "write_file") {
    const filePath = typeof args.file_path === "string" ? args.file_path : "";
    const content = typeof args.content === "string" ? args.content : "";
    const resolvedDiff = !isError && diff ? diff : "";
    return (
      <div className="sa-tool-rich">
        {filePath && filePath !== headerSummary && <div className="sa-tool-meta"><code>{filePath}</code></div>}
        {resolvedDiff ? (
          <ToolResultBox text={resolvedDiff}>
            <ToolDiff diff={resolvedDiff} />
          </ToolResultBox>
        ) : content ? (
          <ToolResultBox text={content}>
            <pre className="task-step-pre">{content}</pre>
          </ToolResultBox>
        ) : null}
        {resultText && (
          <div className={"sa-tool-note" + (isError ? " err" : "")}>{resultText}</div>
        )}
      </div>
    );
  }

  return (
    <>
      {argsStr && (
        <div className="task-step-block">
          <div className="task-step-block-head">
            <span>{S.chat.taskStepArgs}</span>
            <CopyResultButton text={argsStr} />
          </div>
          <pre className="task-step-pre">{argsStr}</pre>
        </div>
      )}
      {result !== null && (
        <div className="task-step-block">
          <div className="task-step-block-head">
            <span>{S.chat.taskStepOutput}</span>
            <CopyResultButton text={result} />
          </div>
          <pre className={"task-step-pre" + (isError ? " is-error" : "")}>{result}</pre>
        </div>
      )}
    </>
  );
}
