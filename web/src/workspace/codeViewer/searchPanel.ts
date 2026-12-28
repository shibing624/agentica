/**
 * Docked top find panel for the CodeMirror 6 workspace code viewer.
 * Counts up to 10,000 non-empty matches (`10000+` when exceeded), supports
 * case-sensitive (Aa), whole-word (ab), and regexp (.*) toggles, and steps
 * through matches with wrapping.
 */
import { EditorSelection, type EditorState, type StateEffect } from "@codemirror/state";
import { EditorView, type Command, type Panel, type ViewUpdate } from "@codemirror/view";
import {
  SearchQuery, closeSearchPanel, findNext, findPrevious, getSearchQuery, searchPanelOpen, setSearchQuery,
} from "@codemirror/search";

export const COUNT_LIMIT = 10_000;
const ANNOUNCE_MARGIN = 30;
const SVG_NS = "http://www.w3.org/2000/svg";

const OPTIONS = [
  { name: "case", phrase: "match case", glyph: "Aa" },
  { name: "word", phrase: "by word", glyph: "ab" },
  { name: "re", phrase: "regexp", glyph: ".*" },
] as const;

type OptionName = typeof OPTIONS[number]["name"];

interface MatchRange {
  readonly from: number;
  readonly to: number;
}

const openPanels = new WeakMap<EditorView, FindPanel>();
const redrawFocus = new WeakMap<EditorView, string>();

function makeSvgIcon(pathD: string): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("width", "13");
  svg.setAttribute("height", "13");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", pathD);
  svg.append(path);
  return svg;
}

function makeButton(
  name: string,
  label: string,
  content: string | SVGSVGElement,
  onClick: () => void,
): HTMLButtonElement {
  const control = document.createElement("button");
  control.type = "button";
  control.name = name;
  control.title = label;
  control.setAttribute("aria-label", label);
  control.append(content);
  control.addEventListener("click", onClick);
  return control;
}

function wordChars(query: SearchQuery, state: EditorState): string {
  return query.wholeWord ? state.languageDataAt<string>("wordChars", state.selection.main.head).join("\n") : "";
}

function announceMatch(state: EditorState, { from, to }: MatchRange): StateEffect<string> {
  const line = state.doc.lineAt(from);
  const lineEnd = state.doc.lineAt(to).to;
  const text = state.sliceDoc(Math.max(line.from, from - ANNOUNCE_MARGIN), Math.min(lineEnd, to + ANNOUNCE_MARGIN));
  return EditorView.announce.of(`${state.phrase("current match")}. ${text} ${state.phrase("on line")} ${line.number}.`);
}

class FindPanel implements Panel {
  readonly dom = document.createElement("div");
  readonly top = true;
  private readonly field = document.createElement("input");
  private readonly count = document.createElement("span");
  private readonly prevButton: HTMLButtonElement;
  private readonly nextButton: HTMLButtonElement;
  private readonly options: Record<OptionName, HTMLButtonElement>;
  private query: SearchQuery;
  private words: string;
  private matches: MatchRange[] = [];
  private more = false;

  constructor(private readonly view: EditorView) {
    openPanels.set(view, this);
    const phrase = (key: string): string => view.state.phrase(key);
    this.query = getSearchQuery(view.state);
    this.words = wordChars(this.query, view.state);

    this.field.name = "search";
    this.field.placeholder = phrase("Find");
    this.field.setAttribute("aria-label", phrase("Find"));
    this.field.setAttribute("main-field", "true");
    this.field.addEventListener("input", this.commit);
    this.field.addEventListener("keydown", this.onFieldKeyDown);

    const makeOption = ({ name, phrase: label, glyph }: typeof OPTIONS[number]): HTMLButtonElement => {
      const control = makeButton(name, phrase(label), glyph, () => {
        control.setAttribute("aria-pressed", String(control.getAttribute("aria-pressed") !== "true"));
        this.commit();
      });
      return control;
    };
    this.options = {
      case: makeOption(OPTIONS[0]),
      word: makeOption(OPTIONS[1]),
      re: makeOption(OPTIONS[2]),
    };

    const fieldWrap = document.createElement("div");
    fieldWrap.setAttribute("data-search-field", "");
    fieldWrap.append(this.field, ...Object.values(this.options));

    this.count.setAttribute("data-search-count", "");
    this.prevButton = makeButton("prev", phrase("previous"), makeSvgIcon("m18 15-6-6-6 6"), () => { this.step(-1); });
    this.nextButton = makeButton("next", phrase("next"), makeSvgIcon("m6 9 6 6 6-6"), () => { this.step(1); });
    const closeButton = makeButton("close", phrase("close"), makeSvgIcon("M18 6 6 18M6 6l12 12"), () => {
      closeSearchPanel(view);
      view.contentDOM.focus({ preventScroll: true });
    });

    this.dom.className = "cm-search";
    this.dom.append(fieldWrap, this.count, this.prevButton, this.nextButton, closeButton);
    this.scan();
    this.show();
  }

  private readonly onFieldKeyDown = (e: KeyboardEvent): void => {
    if (e.isComposing) return;
    if (e.key === "Enter") {
      e.preventDefault();
      e.stopPropagation();
      this.step(e.shiftKey ? -1 : 1);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      closeSearchPanel(this.view);
      this.view.contentDOM.focus({ preventScroll: true });
    }
  };

  private readonly commit = (): void => {
    const pressed = (name: OptionName): boolean => this.options[name].getAttribute("aria-pressed") === "true";
    const query = new SearchQuery({
      search: this.field.value,
      caseSensitive: pressed("case"),
      wholeWord: pressed("word"),
      regexp: pressed("re"),
    });
    if (!query.eq(this.query)) {
      this.view.dispatch({ effects: setSearchQuery.of(query) });
    }
  };

  private scan(): void {
    const { query, view: { state } } = this;
    this.matches = [];
    this.more = false;
    if (!query.valid) return;
    const cursor = query.getCursor(state);
    for (;;) {
      const match = cursor.next();
      if (match.done) return;
      const { from, to } = match.value;
      if (from === to) continue;
      if (this.matches.length === COUNT_LIMIT) {
        this.more = true;
        return;
      }
      this.matches.push({ from, to });
    }
  }

  private show(): void {
    const { query, matches, view: { state } } = this;
    if (this.field.value !== query.search) this.field.value = query.search;
    this.options.case.setAttribute("aria-pressed", String(query.caseSensitive));
    this.options.word.setAttribute("aria-pressed", String(query.wholeWord));
    this.options.re.setAttribute("aria-pressed", String(query.regexp));
    const empty = matches.length === 0;
    this.prevButton.disabled = empty;
    this.nextButton.disabled = empty;
    if (!query.search) {
      this.count.textContent = "";
      return;
    }
    if (empty) {
      this.count.textContent = state.phrase("no results");
      return;
    }
    const { from, to } = state.selection.main;
    const current = matches.findIndex((m) => m.from === from && m.to === to) + 1;
    const total = this.more ? `${COUNT_LIMIT}+` : String(matches.length);
    this.count.textContent = state.phrase("match count", current === 0 ? "?" : String(current), total);
  }

  step(direction: 1 | -1): boolean {
    const { matches, more, view } = this;
    const [first] = matches;
    if (!first) return false;
    const { state } = view;
    const { from, to } = state.selection.main;
    let target: MatchRange | undefined;
    if (direction === 1) {
      target = matches.find((m) => m.from >= to) ?? (more ? undefined : first);
    } else {
      let tail = first;
      let before: MatchRange | undefined;
      for (const candidate of matches) {
        tail = candidate;
        if (candidate.to <= from) before = candidate;
      }
      if (!more || from <= tail.to) target = before ?? (more ? undefined : tail);
    }
    if (!target) return direction === 1 ? findNext(view) : findPrevious(view);
    const selection = EditorSelection.single(target.from, target.to);
    view.dispatch({
      selection,
      effects: [announceMatch(state, target), EditorView.scrollIntoView(selection.main, { y: "center" })],
      userEvent: "select.search",
    });
    return true;
  }

  update(update: ViewUpdate): void {
    const query = getSearchQuery(update.state);
    const words = wordChars(query, update.state);
    const changed = !query.eq(this.query) || words !== this.words;
    this.query = query;
    this.words = words;
    if (changed || update.docChanged) this.scan();
    if (changed || update.docChanged || update.selectionSet) this.show();
  }

  mount(): void {
    const restored = redrawFocus.get(this.view);
    if (restored === undefined) {
      this.field.focus({ preventScroll: true });
      this.field.select();
      return;
    }
    redrawFocus.delete(this.view);
    if (restored !== "") {
      const target = this.dom.querySelector<HTMLElement>(`[name="${restored}"]`);
      target?.focus({ preventScroll: true });
    }
  }

  destroy(): void {
    if (searchPanelOpen(this.view.state)) {
      const active = this.view.root.activeElement;
      redrawFocus.set(
        this.view,
        active && this.dom.contains(active) ? (active as HTMLInputElement | HTMLButtonElement).name : "",
      );
    }
    openPanels.delete(this.view);
  }
}

export const findViewerNext: Command = (view) => openPanels.get(view)?.step(1) ?? false;
export const findViewerPrevious: Command = (view) => openPanels.get(view)?.step(-1) ?? false;

export function findPanel(view: EditorView): Panel {
  return new FindPanel(view);
}
