/**
 * Unified-diff row and marker decorations for read-only `.diff` and `.patch` previews.
 * Tracks each hunk's remaining line budget so content lines starting with `--- ` or `+++ `
 * inside an active hunk are not misclassified as file headers.
 */
import { type Extension, type Range, StateField, type Text } from "@codemirror/state";
import { Decoration, type DecorationSet, EditorView } from "@codemirror/view";

const added = Decoration.line({ attributes: { "data-diff-line": "add" } });
const deleted = Decoration.line({ attributes: { "data-diff-line": "del" } });
const metadata = Decoration.line({ attributes: { "data-diff-line": "meta" } });
const hunk = Decoration.line({ attributes: { "data-diff-line": "hunk" } });
const marker = Decoration.mark({ attributes: { "data-diff-marker": "" } });

const DIFF_HEADERS = [
  "--- ", "+++ ", "index ", "old mode ", "new mode ", "new file mode ", "deleted file mode ",
  "similarity index ", "dissimilarity index ", "rename from ", "rename to ", "copy from ", "copy to ",
  "Binary files ", "GIT binary patch",
];

interface DiffDecorationState {
  readonly remaining: number;
  readonly ranges: DecorationSet;
}

function decorateDiff(doc: Text, first = 1, remaining = 0, ranges = Decoration.none): DiffDecorationState {
  const add: Range<Decoration>[] = [];
  let from = doc.line(first).from;
  for (const line of doc.iterLines(first)) {
    if (line.startsWith("@@")) {
      const counts = /^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@/u.exec(line);
      remaining = counts === null ? 0 : Number(counts[1] ?? 1) + Number(counts[2] ?? 1);
      add.push(hunk.range(from));
    } else if (line.startsWith("diff --git ")) {
      remaining = 0;
      add.push(metadata.range(from));
    } else if (line.startsWith("\\ No newline") || (remaining <= 0 && DIFF_HEADERS.some((p) => line.startsWith(p)))) {
      add.push(metadata.range(from));
    } else if (line[0] === "+" || line[0] === "-") {
      add.push((line[0] === "+" ? added : deleted).range(from), marker.range(from, from + 1));
      remaining -= 1;
    } else if (remaining > 0) {
      if (line[0] === " ") add.push(marker.range(from, from + 1));
      remaining -= 2;
    }
    from += line.length + 1;
  }
  return { remaining, ranges: ranges.update({ add }) };
}

export const diffExtensions: Extension = StateField.define<DiffDecorationState>({
  create: (state) => decorateDiff(state.doc),
  update(value, transaction) {
    if (!transaction.docChanged) return value;
    const previous = transaction.startState.doc;
    const doc = transaction.newDoc;
    if (
      previous.length > 0
      && !transaction.changes.touchesRange(0, previous.length - 1)
      && doc.sliceString(previous.length, previous.length + 1) === "\n"
    ) {
      return decorateDiff(doc, previous.lines + 1, value.remaining, value.ranges);
    }
    return decorateDiff(doc);
  },
  provide: (field) => EditorView.decorations.from(field, (value) => value.ranges),
});
