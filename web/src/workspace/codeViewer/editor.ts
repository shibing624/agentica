/**
 * CodeMirror 6 editor wrapper for the right-sidebar file preview (editable or read-only).
 * Uses GitHub Light/Dark Default syntax highlight palettes, virtualized line
 * numbers, docked find bar, line/range reveal with 2s fade, and scroll restore.
 */
import { Annotation, Compartment, EditorState, type Extension, StateEffect, StateField, Transaction } from "@codemirror/state";
import { Decoration, EditorView, drawSelection, keymap, lineNumbers } from "@codemirror/view";
import type { DecorationSet } from "@codemirror/view";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { closeSearchPanel, openSearchPanel, search, searchPanelOpen } from "@codemirror/search";
import { tags } from "@lezer/highlight";
import { grammarForFilename } from "./grammar";
import { findPanel, findViewerNext, findViewerPrevious } from "./searchPanel";

const MARK_FADE_MS = 2000;
const externalSync = Annotation.define<boolean>();

interface GithubPalette {
  readonly foreground: string;
  readonly keyword: string;
  readonly entity: string;
  readonly constant: string;
  readonly string: string;
  readonly variable: string;
  readonly tag: string;
  readonly comment: string;
  readonly invalid: string;
}

function defineGithubHighlightStyle(palette: GithubPalette): HighlightStyle {
  return HighlightStyle.define([
    { tag: [tags.keyword, tags.operator, tags.operatorKeyword, tags.modifier], color: palette.keyword },
    {
      tag: [
        tags.function(tags.variableName), tags.function(tags.definition(tags.variableName)),
        tags.function(tags.propertyName), tags.function(tags.definition(tags.propertyName)), tags.labelName,
      ],
      color: palette.entity,
    },
    {
      tag: [
        tags.number, tags.bool, tags.atom, tags.null, tags.self, tags.propertyName, tags.definition(tags.propertyName),
        tags.color, tags.constant(tags.name), tags.constant(tags.definition(tags.variableName)),
        tags.standard(tags.name), tags.special(tags.variableName),
      ],
      color: palette.constant,
    },
    { tag: tags.heading, fontWeight: "bold", color: palette.constant },
    { tag: [tags.string, tags.regexp, tags.special(tags.string), tags.processingInstruction, tags.url], color: palette.string },
    { tag: tags.link, color: palette.string, textDecoration: "underline" },
    {
      tag: [
        tags.typeName, tags.className, tags.namespace, tags.macroName, tags.annotation,
        tags.definition(tags.variableName), tags.definition(tags.typeName), tags.changed,
      ],
      color: palette.variable,
    },
    { tag: [tags.tagName, tags.escape, tags.quote, tags.inserted], color: palette.tag },
    { tag: [tags.comment, tags.meta], color: palette.comment },
    { tag: [tags.invalid, tags.deleted], color: palette.invalid },
    { tag: [tags.variableName, tags.name, tags.character, tags.separator], color: palette.foreground },
    { tag: tags.strong, fontWeight: "bold" },
    { tag: tags.emphasis, fontStyle: "italic" },
    { tag: tags.strikethrough, textDecoration: "line-through" },
  ]);
}

const githubLightHighlightStyle = defineGithubHighlightStyle({
  foreground: "#1f2328",
  keyword: "#cf222e",
  entity: "#8250df",
  constant: "#0550ae",
  string: "#0a3069",
  variable: "#953800",
  tag: "#116329",
  comment: "#6e7781",
  invalid: "#82071e",
});

const githubDarkHighlightStyle = defineGithubHighlightStyle({
  foreground: "#e6edf3",
  keyword: "#ff7b72",
  entity: "#d2a8ff",
  constant: "#79c0ff",
  string: "#a5d6ff",
  variable: "#ffa657",
  tag: "#7ee787",
  comment: "#8b949e",
  invalid: "#ffa198",
});

function highlightTheme(dark: boolean): Extension {
  return [
    EditorView.darkTheme.of(dark),
    syntaxHighlighting(dark ? githubDarkHighlightStyle : githubLightHighlightStyle),
  ];
}

const editorTheme = EditorView.theme({
  "&.cm-editor": {
    height: "100%",
    color: "var(--fg)",
    background: "transparent",
    fontFamily: "var(--mono)",
    fontSize: "12.5px",
    lineHeight: "1.55",
  },
  "&.cm-editor.cm-focused": {
    outline: "none",
  },
  "&.cm-editor .cm-cursor": {
    borderLeftColor: "var(--fg)",
  },
  "&.cm-editor .cm-scroller": {
    flex: "1 1 auto",
    minHeight: "0",
    overflow: "auto",
    fontFamily: "inherit",
    fontSize: "inherit",
    lineHeight: "inherit",
  },
  "&.cm-editor .cm-content": {
    padding: "10px 0",
  },
  "&.cm-editor .cm-line": {
    padding: "0 14px 0 8px",
  },
  "&.cm-editor [data-diff-line='meta']": {
    color: "var(--fg3)",
  },
  "&.cm-editor [data-diff-line='hunk']": {
    color: "var(--fg2)",
  },
  "&.cm-editor [data-diff-line='add']": {
    background: "rgba(34, 197, 94, 0.13)",
    boxShadow: "inset 3px 0 0 #22c55e",
  },
  "&.cm-editor [data-diff-line='del']": {
    background: "rgba(239, 68, 68, 0.13)",
    boxShadow: "inset 3px 0 0 #ef4444",
  },
  "&.cm-editor [data-diff-marker]": {
    marginInlineEnd: "1ch",
  },
  "&.cm-editor [data-diff-line='add'] [data-diff-marker]": {
    color: "#16a34a",
  },
  "&.cm-editor [data-diff-line='del'] [data-diff-marker]": {
    color: "#dc2626",
  },
  "&.cm-editor .cm-gutters": {
    border: "0",
    borderRight: "var(--hair, 1px) solid var(--border)",
    background: "var(--bg)",
    color: "var(--fg3)",
    userSelect: "none",
  },
  "&.cm-editor .cm-lineNumbers .cm-gutterElement": {
    padding: "0 10px 0 12px",
    minWidth: "36px",
  },
  "&.cm-editor .cm-selectionBackground, &.cm-editor.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground": {
    background: "color-mix(in srgb, var(--accent) 22%, transparent)",
  },
  "&.cm-editor .cm-searchMatch": {
    background: "rgba(250, 204, 21, 0.3)",
    borderRadius: "2px",
  },
  "&.cm-editor .cm-searchMatch-selected": {
    background: "rgba(245, 158, 11, 0.45)",
    outline: "1px solid var(--accent)",
    borderRadius: "2px",
  },
  "&.cm-editor .cm-panels, &.cm-editor .cm-panels-top": {
    color: "var(--fg)",
    background: "var(--bg2)",
    borderBottom: "var(--hair, 1px) solid var(--border)",
  },
  "&.cm-editor .cm-panel.cm-search": {
    display: "flex",
    alignItems: "center",
    flexWrap: "wrap",
    gap: "4px",
    padding: "6px 10px",
    fontFamily: "var(--sans)",
    fontSize: "12px",
  },
  "&.cm-editor .cm-panel.cm-search :is(input, button)": {
    margin: "0",
    font: "inherit",
  },
  "&.cm-editor .cm-panel.cm-search [data-search-field]": {
    display: "flex",
    flex: "1 1 140px",
    maxWidth: "320px",
    alignItems: "center",
    gap: "2px",
    minWidth: "0",
    padding: "1px 2px",
    background: "var(--bg)",
    border: "var(--hair, 1px) solid var(--border)",
    borderRadius: "6px",
  },
  "&.cm-editor .cm-panel.cm-search input[name='search']": {
    flex: "1 1 0",
    width: "0",
    minWidth: "0",
    padding: "3px 6px",
    color: "var(--fg)",
    background: "transparent",
    border: "0",
    outline: "0",
  },
  "&.cm-editor .cm-panel.cm-search [data-search-count]": {
    flex: "none",
    minWidth: "56px",
    marginRight: "auto",
    padding: "0 4px",
    color: "var(--fg3)",
    fontFamily: "var(--mono)",
    fontSize: "11px",
    whiteSpace: "nowrap",
  },
  "&.cm-editor .cm-panel.cm-search button": {
    display: "inline-flex",
    flex: "none",
    alignItems: "center",
    justifyContent: "center",
    width: "24px",
    height: "24px",
    padding: "0",
    color: "var(--fg2)",
    background: "transparent",
    border: "0",
    borderRadius: "5px",
    cursor: "pointer",
  },
  "&.cm-editor .cm-panel.cm-search button:hover:not(:disabled):not([aria-pressed='true'])": {
    background: "var(--hover)",
    color: "var(--fg)",
  },
  "&.cm-editor .cm-panel.cm-search button:disabled": {
    opacity: "0.35",
    cursor: "default",
  },
  "&.cm-editor .cm-panel.cm-search [data-search-field] button": {
    width: "22px",
    height: "22px",
    fontSize: "11px",
    fontWeight: "600",
    fontFamily: "var(--mono)",
  },
  "&.cm-editor .cm-panel.cm-search button[name='word']": {
    textDecoration: "underline",
    textUnderlineOffset: "2px",
  },
  "&.cm-editor .cm-panel.cm-search button[aria-pressed='true']": {
    color: "var(--accent)",
    background: "color-mix(in srgb, var(--accent) 16%, transparent)",
  },
  "&.cm-editor [data-code-viewer-mark]": {
    animation: "cm-code-viewer-reveal 2s ease-in forwards",
  },
  "@keyframes cm-code-viewer-reveal": {
    "0%, 30%": { background: "color-mix(in srgb, var(--accent) 22%, transparent)" },
    to: { background: "transparent" },
  },
});

function normalizeLineEndings(text: string): string {
  return text.replace(/\r(?=\n|$)/gu, "");
}

const markLines = StateEffect.define<number[] | null>();
const lineMark = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(marks, transaction) {
    marks = marks.map(transaction.changes);
    for (const effect of transaction.effects) {
      if (effect.is(markLines)) {
        if (!effect.value || effect.value.length === 0) {
          marks = Decoration.none;
        } else {
          const decos = effect.value.map((pos) =>
            Decoration.line({
              attributes: { "data-code-viewer-mark": String(transaction.state.doc.lineAt(pos).number) },
            }).range(pos),
          );
          marks = Decoration.set(decos, true);
        }
      }
    }
    return marks;
  },
  provide: (field) => EditorView.decorations.from(field),
});

export interface PreviewEditorOptions {
  readonly text: string;
  readonly wrap: boolean;
  readonly dark: boolean;
  readonly phrases: Record<string, string>;
  readonly label: string;
  readonly filename?: string;
  readonly editable?: boolean;
  readonly onChange?: (text: string, composing: boolean) => void;
  readonly onSave?: () => void;
  readonly onBlur?: () => void;
  readonly onHighlightFailure?: () => void;
  readonly onSearchOpenChange?: (open: boolean) => void;
}

export class PreviewEditor {
  readonly view: EditorView;
  private readonly editability = new Compartment();
  private readonly wrapping = new Compartment();
  private readonly locale = new Compartment();
  private readonly language = new Compartment();
  private readonly highlighting = new Compartment();
  private readonly onHighlightFailure?: () => void;
  private onChange?: (text: string, composing: boolean) => void;
  private onSave?: () => void;
  private onBlur?: () => void;
  private destroyed = false;
  private dark: boolean;
  private text: string;
  private wrap: boolean;
  private editable: boolean;
  private phrases: Record<string, string>;
  private label: string;
  private filename: string;
  private languageGeneration = 0;
  private markTimer: ReturnType<typeof setTimeout> | undefined;
  private cancelScrollRestore: (() => void) | undefined;
  private readonly cancelOnInput = (): void => { this.cancelScrollRestore?.(); };
  private readonly inputEvents = ["wheel", "touchstart", "pointerdown", "keydown"] as const;

  constructor(parent: HTMLElement, options: PreviewEditorOptions) {
    const initial = normalizeLineEndings(options.text);
    this.text = initial;
    this.wrap = options.wrap;
    this.dark = options.dark;
    this.editable = Boolean(options.editable);
    this.phrases = options.phrases;
    this.label = options.label;
    this.onChange = options.onChange;
    this.onSave = options.onSave;
    this.onBlur = options.onBlur;
    this.onHighlightFailure = options.onHighlightFailure;
    this.filename = options.filename ?? "";
    const onSearchOpenChange = options.onSearchOpenChange;

    this.view = new EditorView({
      parent,
      state: EditorState.create({
        doc: initial,
        extensions: [
          EditorState.allowMultipleSelections.of(true),
          EditorState.lineSeparator.of("\n"),
          lineNumbers({
            domEventHandlers: {
              mousedown(view, _line, event) {
                event.preventDefault();
                view.contentDOM.focus();
                return true;
              },
            },
          }),
          drawSelection(),
          lineMark,
          editorTheme,
          this.highlighting.of(highlightTheme(options.dark)),
          search({ createPanel: findPanel }),
          // Search keymap sits ahead of editability/defaultKeymap so Escape closes
          // an open Find panel before falling through to simplifySelection.
          keymap.of([
            { key: "Mod-f", run: (v) => { this.openSearch(); return !!v; } },
            { key: "F3", run: findViewerNext },
            { key: "Shift-F3", run: findViewerPrevious },
            { key: "Mod-g", run: findViewerNext },
            { key: "Mod-Shift-g", run: findViewerPrevious },
            { key: "Escape", run: closeSearchPanel },
          ]),
          this.editability.of(this.editableExtension(this.editable)),
          EditorView.updateListener.of((update) => {
            const open = searchPanelOpen(update.state);
            if (open !== searchPanelOpen(update.startState)) onSearchOpenChange?.(open);
            if (update.docChanged && !update.transactions.some((tr) => tr.annotation(externalSync))) {
              const next = update.state.doc.toString();
              this.text = next;
              this.onChange?.(next, update.view.composing);
            }
          }),
          this.wrapping.of(options.wrap ? EditorView.lineWrapping : []),
          this.locale.of(this.localized(options.phrases, options.label, this.editable)),
          this.language.of([]),
        ],
      }),
    });

    for (const ev of this.inputEvents) {
      this.view.dom.addEventListener(ev, this.cancelOnInput, { capture: true, passive: true });
    }
    this.loadGrammar(this.filename, options.onHighlightFailure);
  }

  private editableExtension(editable: boolean): Extension {
    if (!editable) {
      return [
        EditorState.readOnly.of(true),
        EditorView.editable.of(false),
      ];
    }
    return [
      EditorState.readOnly.of(false),
      EditorView.editable.of(true),
      history(),
      keymap.of([
        { key: "Mod-s", run: () => { this.onSave?.(); return true; } },
        indentWithTab,
        ...historyKeymap,
        ...defaultKeymap,
      ]),
      EditorView.domEventHandlers({
        blur: () => {
          this.onBlur?.();
          return false;
        },
        compositionend: (_event, view) => {
          const next = view.state.doc.toString();
          this.text = next;
          this.onChange?.(next, false);
          return false;
        },
      }),
    ];
  }

  private localized(phrases: Record<string, string>, label: string, editable: boolean): Extension {
    return [
      EditorState.phrases.of(phrases),
      EditorView.contentAttributes.of({
        tabindex: "0",
        role: "textbox",
        "aria-readonly": editable ? "false" : "true",
        "aria-label": label,
      }),
    ];
  }

  private loadGrammar(filename: string, onHighlightFailure?: () => void): void {
    const generation = ++this.languageGeneration;
    const loader = grammarForFilename(filename);
    if (!loader) return;
    void loader().then(
      (ext) => {
        if (!this.destroyed && this.languageGeneration === generation) {
          this.view.dispatch({ effects: this.language.reconfigure(ext) });
        }
      },
      () => {
        if (!this.destroyed && this.languageGeneration === generation) {
          onHighlightFailure?.();
        }
      },
    );
  }

  update(options: Pick<PreviewEditorOptions, "text" | "wrap" | "phrases" | "label" | "dark" | "filename" | "editable" | "onChange" | "onSave" | "onBlur" | "onHighlightFailure">): void {
    const { state } = this.view;
    const currentDoc = state.doc.toString();
    const effects: StateEffect<unknown>[] = [];

    this.onChange = options.onChange;
    this.onSave = options.onSave;
    this.onBlur = options.onBlur;

    const nextEditable = Boolean(options.editable);
    const editableChanged = nextEditable !== this.editable;
    if (editableChanged) {
      this.editable = nextEditable;
      effects.push(this.editability.reconfigure(this.editableExtension(nextEditable)));
    }
    if (this.wrap !== options.wrap) {
      effects.push(this.wrapping.reconfigure(options.wrap ? EditorView.lineWrapping : []), markLines.of(null));
    }
    if (options.dark !== this.dark) {
      this.dark = options.dark;
      effects.push(this.highlighting.reconfigure(highlightTheme(options.dark)));
    }
    const localeChanged =
      editableChanged
      || options.label !== this.label
      || Object.entries(options.phrases).some(([k, v]) => this.phrases[k] !== v);
    if (localeChanged) {
      effects.push(this.locale.reconfigure(this.localized(options.phrases, options.label, nextEditable)));
    }
    const nextFilename = options.filename ?? "";
    const languageChanged = nextFilename !== this.filename;
    if (languageChanged) {
      effects.push(this.language.reconfigure([]));
    }

    const next = normalizeLineEndings(options.text);
    const docDiffers = currentDoc !== next;
    const appended = !this.editable && !languageChanged && currentDoc.length > 0 && next.startsWith(currentDoc);
    if (docDiffers) {
      // An external reload must never enter undo history (or let Undo revert back
      // to stale pre-reload text and autosave over external edits).
      const syncEffects = appended ? effects : [...effects, markLines.of(null)];
      if (this.editable && !editableChanged) {
        syncEffects.push(this.editability.reconfigure(this.editableExtension(true)));
      }
      this.view.dispatch({
        changes: appended
          ? { from: state.doc.length, insert: next.slice(currentDoc.length) }
          : { from: 0, to: state.doc.length, insert: next },
        effects: syncEffects,
        annotations: [externalSync.of(true), Transaction.addToHistory.of(false)],
      });
    } else if (effects.length > 0) {
      this.view.dispatch({ effects });
    }

    this.text = next;
    this.wrap = options.wrap;
    this.phrases = options.phrases;
    this.label = options.label;
    if (languageChanged) {
      this.filename = nextFilename;
      this.loadGrammar(nextFilename, options.onHighlightFailure ?? this.onHighlightFailure);
    }
  }

  openSearch(): void {
    if (searchPanelOpen(this.view.state)) {
      const field = this.view.dom.querySelector<HTMLInputElement>(".cm-search [main-field]");
      if (field) {
        field.focus({ preventScroll: true });
        field.select();
      }
      return;
    }
    openSearchPanel(this.view);
  }

  toggleSearch(): void {
    if (searchPanelOpen(this.view.state)) {
      closeSearchPanel(this.view);
    } else {
      openSearchPanel(this.view);
    }
  }

  revealLine(startLine: number, endLine?: number): void {
    const doc = this.view.state.doc;
    if (startLine < 1 || startLine > doc.lines) return;
    this.cancelScrollRestore?.();
    const last = endLine && endLine >= startLine ? Math.min(endLine, doc.lines) : startLine;
    const positions: number[] = [];
    for (let ln = startLine; ln <= last; ln += 1) {
      positions.push(doc.line(ln).from);
    }
    const anchor = positions[0]!;
    this.view.dispatch({
      effects: [markLines.of(positions), EditorView.scrollIntoView(anchor, { y: "center" })],
    });
    clearTimeout(this.markTimer);
    this.markTimer = setTimeout(() => {
      if (!this.destroyed) {
        this.view.dispatch({ effects: markLines.of(null) });
      }
    }, MARK_FADE_MS);
  }

  restoreScroll(top: number): void {
    this.cancelScrollRestore?.();
    let cancelled = false;
    this.cancelScrollRestore = () => { cancelled = true; };
    const request = {
      key: this,
      read: (view: EditorView) => ({
        top: Math.max(0, Math.min(top, Math.max(0, view.scrollDOM.scrollHeight - view.scrollDOM.clientHeight))),
        current: view.scrollDOM.scrollTop,
      }),
      write: (position: { top: number; current: number }, view: EditorView) => {
        if (cancelled) return;
        if (Math.abs(position.current - position.top) > 1) {
          view.scrollDOM.scrollTop = position.top;
          if (view.scrollDOM.scrollTop !== position.current) {
            view.requestMeasure(request);
          }
        }
      },
    };
    this.view.requestMeasure(request);
  }

  destroy(): void {
    this.destroyed = true;
    this.cancelScrollRestore?.();
    clearTimeout(this.markTimer);
    for (const ev of this.inputEvents) {
      this.view.dom.removeEventListener(ev, this.cancelOnInput, true);
    }
    this.view.destroy();
  }
}
