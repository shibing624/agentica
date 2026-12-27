import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconCheck, IconClose, IconExternal, IconShare, IconShareHtml, IconShareImageCopy, IconShareImageDownload,
  IconShareMarkdown, IconShareOnline, IconSpinner, Logo,
} from "../icons";
import { eventsToChatMsgs } from "../lib/hydrateMessages";
import { hasMathDelimiters } from "../lib/markdownMath";
import {
  AGENTICA_REPO_QR_PATH,
  AGENTICA_REPO_QR_VIEWBOX,
  AGENTICA_REPO_SHORT,
  AGENTICA_REPO_URL,
  applyShareSanitization,
  extractShareTurns,
  primaryShareModel,
  renderShareHtml,
  renderShareMarkdown,
  resolvePngPixelRatio,
  sanitizeShareText,
  shareFilename,
  shareTurnKey,
  type ShareLabels,
  type ShareTurn,
} from "../lib/shareExport";
import {
  askConfirm, closeConfirm, closeShareDialog, closeShareSelect, getState, resolvedTheme, setShareSelection,
  showToast, useAppState, type ChatMsg,
} from "../store";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

let katexCssInFlight: Promise<string> | null = null;

/** KaTeX ships its CSS with ~60 relative font URLs, so the cloned markup is
 *  unstyled in an offline page. Inline the stylesheet and embed each woff2 face
 *  as a data URI (the woff/ttf fallbacks are dropped: every browser that can
 *  open the share supports woff2). Cached: the fonts are fetched once. */
function inlineKatexCss(): Promise<string> {
  if (!katexCssInFlight) {
    katexCssInFlight = (async () => {
      try {
        const mod = await import("katex/dist/katex.min.css?inline");
        let css: string = mod.default || "";
        const faces = css.match(/@font-face\s*\{[^}]*\}/g) ?? [];
        for (const face of faces) {
          const hit = /url\(\s*["']?([^"')]+\.woff2)["']?\s*\)\s*format\(\s*["']woff2["']\s*\)/.exec(face);
          if (!hit) continue;
          const res = await fetch(hit[1]);
          if (!res.ok) continue;
          const bytes = new Uint8Array(await res.arrayBuffer());
          let binary = "";
          for (let i = 0; i < bytes.length; i += 0x8000) {
            binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
          }
          const dataUri = `data:font/woff2;base64,${btoa(binary)}`;
          // `src` is the last declaration in the minified sheet, so there is
          // no trailing semicolon to anchor on.
          css = css.replace(face, face.replace(/src:[^;}]*/, `src:url(${dataUri}) format("woff2")`));
        }
        return css;
      } catch {
        return "";
      }
    })();
  }
  return katexCssInFlight;
}

/** Sharing is deliberately opinionated: privacy redaction on, no process steps,
 *  brand badge + repo QR always shown, current app theme, width by device. */
const SHARE_SANITIZE = true;
const SHARE_INCLUDE_PROCESS = false;
const SHARE_SHOW_BRAND = true;
const MOBILE_BREAKPOINT = 700;

async function fetchFullSessionMessages(sessionId: string): Promise<ChatMsg[] | null> {
  const allEvents: any[] = [];
  let before: number | undefined;
  for (let page = 0; page < 6; page++) {
    const { ok, data } = await api.fetchTraceTurnPage(sessionId, 200, before);
    if (!ok || !data?.events) return page === 0 ? null : eventsToChatMsgs(allEvents);
    allEvents.unshift(...data.events);
    if (!data.has_more || data.next_before == null) break;
    before = data.next_before;
  }
  return eventsToChatMsgs(allEvents);
}

function formatCardDate(ts: number): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function ShareDialog() {
  const s = useAppState();
  if (s.shareTarget) {
    const t = s.shareTarget;
    return <ShareDock key={`${t.sessionId}:${t.msgKey}`} mode="turn" />;
  }
  if (s.shareSelect) {
    return <ShareDock key={`select:${s.shareSelect.sessionId}`} mode="selection" />;
  }
  return null;
}

function ShareDock({ mode }: { mode: "turn" | "selection" }) {
  const s = useAppState();
  const S = useStrings();
  const target = s.shareTarget;
  const sel = s.shareSelect;
  const sessionId = mode === "turn" ? target?.sessionId : sel?.sessionId;
  const sess = sessionId ? s.sessions[sessionId] : undefined;
  const overrideMsgs = mode === "turn" ? target?.msgs : undefined;

  const [fullMsgs, setFullMsgs] = useState<ChatMsg[] | null>(null);
  const [loadingFull, setLoadingFull] = useState(false);
  const [loadFailed, setLoadFailed] = useState(false);
  const [retryNonce, setRetryNonce] = useState(0);
  const [busy, setBusy] = useState<string | null>(null);
  const [cardHeight, setCardHeight] = useState(0);
  const [onlineCap, setOnlineCap] = useState<api.ShareCapabilities | null>(null);
  const [published, setPublished] = useState<api.SharePublishResult | null>(null);
  const [generatedAt] = useState(() => Date.now());
  const [isMobile, setIsMobile] = useState(() => window.innerWidth <= MOBILE_BREAKPOINT);

  const cardRef = useRef<HTMLDivElement>(null);
  const confirmOwned = useRef(false);

  useEffect(() => {
    const onResize = () => setIsMobile(window.innerWidth <= MOBILE_BREAKPOINT);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  useEffect(() => {
    let active = true;
    void api.fetchShareCapabilities().then(({ ok, data }) => {
      if (active && ok && data) setOnlineCap(data);
    });
    return () => { active = false; };
  }, []);

  const close = useCallback(() => (mode === "turn" ? closeShareDialog() : closeShareSelect()), [mode]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // A confirm raised from this dock owns Escape: closing the dock under it
      // would strand the dialog with a callback whose card is already gone.
      if (getState().confirm.open) return;
      e.stopImmediatePropagation();
      close();
    };
    document.addEventListener("keydown", onKey, true);
    return () => document.removeEventListener("keydown", onKey, true);
  }, [close]);

  useEffect(() => () => {
    if (confirmOwned.current && getState().confirm.open) closeConfirm();
  }, []);

  useEffect(() => {
    document.body.classList.add("share-dock-open");
    return () => document.body.classList.remove("share-dock-open");
  }, []);

  const workspaceDir = sess?.dir || s.serverDir || "";
  const rawTitle = target?.title || sess?.title || "Agentica";

  const loadedTurns = useMemo(
    () => extractShareTurns(overrideMsgs ?? sess?.msgs ?? [], workspaceDir),
    [overrideMsgs, sess?.msgs, workspaceDir],
  );

  const msgs = overrideMsgs ?? sess?.msgs;
  const keyAt = useCallback((i?: number) => (i == null ? "" : shareTurnKey(msgs?.[i])), [msgs]);

  // Identity, not index: older pages are prepended to `msgs` while the dock is
  // open, which would make an index name a different turn.
  const loadedTurn = mode === "turn"
    ? loadedTurns.find((t) => t.assistantMsgIdx != null && keyAt(t.assistantMsgIdx) === target?.msgKey)
    : undefined;
  const needsFullTranscript = mode === "turn" && !loadedTurn && !overrideMsgs;

  useEffect(() => {
    if (!needsFullTranscript || fullMsgs !== null || !sessionId) return;
    let active = true;
    setLoadingFull(true);
    void fetchFullSessionMessages(sessionId).then((msgs) => {
      if (!active) return;
      setLoadingFull(false);
      if (msgs) {
        setFullMsgs(msgs);
        setLoadFailed(false);
      } else {
        setLoadFailed(true);
      }
    });
    return () => { active = false; };
  }, [needsFullTranscript, fullMsgs, sessionId, retryNonce]);

  const chosenTurns = useMemo<ShareTurn[]>(() => {
    if (mode === "selection") {
      if (!sel || sel.selected === null) return [];
      const selected = new Set(sel.selected);
      // Only turns a person can tick: an assistant turn with no shareable user
      // message has no checkbox, so exporting it would ignore the selection.
      return loadedTurns.filter((t) => t.userMsgIdx != null && selected.has(keyAt(t.userMsgIdx)));
    }
    if (!target) return [];
    if (loadedTurn) return [loadedTurn];
    if (!fullMsgs) return [];
    const full = extractShareTurns(fullMsgs, workspaceDir);
    const hit = full.find(
      (t) => t.assistantMsgIdx != null && shareTurnKey(fullMsgs[t.assistantMsgIdx]) === target.msgKey,
    );
    return hit ? [hit] : [];
  }, [mode, sel, loadedTurns, target, loadedTurn, fullMsgs, workspaceDir, keyAt]);

  const displayTurns = useMemo(
    () => applyShareSanitization(chosenTurns, SHARE_SANITIZE, workspaceDir),
    [chosenTurns, workspaceDir],
  );

  const displayTitle = useMemo(
    () => sanitizeShareText(rawTitle, workspaceDir),
    [rawTitle, workspaceDir],
  );

  const modelName = useMemo(() => {
    const fallback = (s.sessionModel && s.sessionModel.id === sessionId ? s.sessionModel.model : "") || s.serverModel || "";
    return primaryShareModel(chosenTurns, fallback);
  }, [chosenTurns, s.sessionModel, s.serverModel, sessionId]);

  const effectiveTheme: "light" | "dark" = resolvedTheme(s.theme) as "light" | "dark";
  const widthPreset = isMobile ? "mobile" : "desktop";

  const labels: ShareLabels = useMemo(() => ({
    user: S.chat.shareUserLabel,
    assistant: S.chat.shareAssistantLabel,
    processTitle: S.chat.shareProcessSummary,
    thinkingLabel: S.chat.shareThinkingLabel,
    brandTagline: S.chat.shareBrandTagline,
    scanRepo: S.chat.shareScanRepo,
    copyCode: S.common.copy,
    copiedCode: S.common.copied,
  }), [S]);

  const shareDoc = useMemo(() => ({
    title: rawTitle,
    turns: chosenTurns,
    model: modelName,
    generatedAt,
  }), [rawTitle, chosenTurns, modelName, generatedAt]);

  const shareOpts = useMemo(() => ({
    includeProcess: SHARE_INCLUDE_PROCESS,
    sanitize: SHARE_SANITIZE,
    showBrand: SHARE_SHOW_BRAND,
    theme: effectiveTheme,
    workspaceDir,
    lang: s.lang,
  }), [effectiveTheme, workspaceDir, s.lang]);

  const markdownText = useMemo(
    () => renderShareMarkdown(shareDoc, shareOpts, labels),
    [shareDoc, shareOpts, labels],
  );

  useEffect(() => { setPublished(null); }, [chosenTurns]);

  useEffect(() => {
    const el = cardRef.current;
    if (!el) return;
    const measure = () => setCardHeight(el.scrollHeight);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [displayTurns, widthPreset]);

  const pngSizing = resolvePngPixelRatio(cardHeight);

  const collectRenderedTurnHtml = useCallback((): Map<string, string> | undefined => {
    const root = cardRef.current;
    if (!root) return undefined;
    // The lazy markdown chunk (or KaTeX) has not painted yet: the fallback
    // renderer is better than shipping raw markdown source.
    if (root.querySelector(".markdown-fallback")) return undefined;
    const map = new Map<string, string>();
    root.querySelectorAll<HTMLElement>("[data-share-turn-id]").forEach((node) => {
      const id = node.dataset.shareTurnId;
      if (!id) return;
      const clone = node.cloneNode(true) as HTMLElement;
      // React's copy button and the custom scrollbars have no stylesheet here.
      clone.querySelectorAll(".code-frame-copy, .sb").forEach((btn) => btn.remove());
      map.set(id, clone.innerHTML);
    });
    return map.size ? map : undefined;
  }, []);

  /** Markdown and KaTeX load lazily, so the card can hold a Suspense fallback
   *  or unrendered math for a moment after the tiles turn enabled. */
  const waitForCardRendered = useCallback(async () => {
    const needsMath = displayTurns.some((t) => hasMathDelimiters(t.assistantText));
    const deadline = Date.now() + 2500;
    for (;;) {
      const root = cardRef.current;
      if (!root) return;
      const mdPending = !!root.querySelector(".markdown-fallback");
      const mathPending = needsMath && !root.querySelector(".katex");
      if ((!mdPending && !mathPending) || Date.now() >= deadline) return;
      await new Promise((resolve) => setTimeout(resolve, 60));
    }
  }, [displayTurns]);

  const buildHtmlDocument = useCallback(
    async () => {
      await waitForCardRendered();
      const needsMath = displayTurns.some((t) => hasMathDelimiters(t.assistantText));
      const extraCss = needsMath ? await inlineKatexCss() : "";
      return renderShareHtml(shareDoc, shareOpts, labels, collectRenderedTurnHtml(), extraCss);
    },
    [shareDoc, shareOpts, labels, collectRenderedTurnHtml, waitForCardRendered, displayTurns],
  );

  const renderCardToPngBlob = useCallback(async (): Promise<Blob> => {
    const el = cardRef.current;
    if (!el) throw new Error("Preview not ready");
    await waitForCardRendered();
    const { domToBlob } = await import("modern-screenshot");
    const { ratio } = resolvePngPixelRatio(el.scrollHeight);
    const blob = await domToBlob(el, {
      scale: ratio,
      type: "image/png",
      backgroundColor: effectiveTheme === "dark" ? "#161b22" : "#ffffff",
    });
    if (!blob) throw new Error("Failed to render image");
    return blob;
  }, [effectiveTheme, waitForCardRendered]);

  const saveBlob = useCallback(async (blob: Blob, filename: string) => {
    const { ok, data } = await api.saveDownloadApi(blob, filename);
    if (ok && data?.path) {
      showToast(S.chat.shareSavedLocal(data.path), 6000, {
        label: S.chat.shareRevealInFinder,
        onClick: () => {
          void api.revealPathApi(data.path).then(({ ok: revealed }) => {
            if (!revealed) showToast(S.chat.shareExportFailed("reveal failed"), 2500);
          });
        },
      });
      return;
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast(S.chat.shareSavedLocal(filename), 5000);
  }, [S]);

  const guardLargePng = (run: () => Promise<void>) => {
    // One question at a time: a second tile would overwrite the pending
    // confirm and orphan its callback.
    if (getState().confirm.open) return;
    if (!pngSizing.tooTall) {
      void run();
      return;
    }
    confirmOwned.current = true;
    askConfirm({
      title: S.chat.shareLargePngTitle,
      msg: S.chat.shareLargePngConfirm(displayTurns.length, Math.round(cardHeight)),
      okLabel: S.chat.shareLargePngContinue,
      onOk: () => {
        confirmOwned.current = false;
        if (!cardRef.current) return;
        void run();
      },
    });
  };

  const handleCopyPng = async () => {
    if (!displayTurns.length || busy) return;
    const run = async () => {
    setBusy("copy-png");
    try {
      const blob = await renderCardToPngBlob();
      const ClipboardItemCtor = (window as unknown as { ClipboardItem?: typeof ClipboardItem }).ClipboardItem;
      if (navigator.clipboard?.write && ClipboardItemCtor) {
        try {
          await navigator.clipboard.write([new ClipboardItemCtor({ "image/png": blob })]);
          showToast(S.chat.shareImageCopied);
          return;
        } catch {
          // Fall through to local save when browser/context blocks image clipboard.
        }
      }
      await saveBlob(blob, shareFilename(displayTitle, "png"));
    } catch (err: any) {
      showToast(S.chat.shareExportFailed(String(err?.message || err)), 3500);
    } finally {
      setBusy(null);
    }
    };
    guardLargePng(() => run());
  };

  const handleDownloadPng = async () => {
    if (!displayTurns.length || busy) return;
    const run = async () => {
    setBusy("download-png");
    try {
      const blob = await renderCardToPngBlob();
      await saveBlob(blob, shareFilename(displayTitle, "png"));
    } catch (err: any) {
      showToast(S.chat.shareExportFailed(String(err?.message || err)), 3500);
    } finally {
      setBusy(null);
    }
    };
    guardLargePng(() => run());
  };

  const handleDownloadHtml = async () => {
    if (!displayTurns.length || busy) return;
    setBusy("download-html");
    try {
      const blob = new Blob([await buildHtmlDocument()], { type: "text/html;charset=utf-8" });
      await saveBlob(blob, shareFilename(displayTitle, "html"));
    } catch (err: any) {
      showToast(S.chat.shareExportFailed(String(err?.message || err)), 3500);
    } finally {
      setBusy(null);
    }
  };

  const handleDownloadMd = async () => {
    if (!displayTurns.length || busy) return;
    setBusy("download-md");
    try {
      const blob = new Blob([markdownText], { type: "text/markdown;charset=utf-8" });
      await saveBlob(blob, shareFilename(displayTitle, "md"));
    } catch (err: any) {
      showToast(S.chat.shareExportFailed(String(err?.message || err)), 3500);
    } finally {
      setBusy(null);
    }
  };

  const handlePublishOnline = async () => {
    if (!displayTurns.length || busy) return;
    setBusy("publish");
    try {
      const { ok, data, error } = await api.publishShareHtml(await buildHtmlDocument(), displayTitle);
      if (!ok || !data?.url) {
        const msg = (data as any)?.detail || String(error || "unknown error");
        showToast(S.chat.sharePublishFailed(msg), 4000);
        return;
      }
      setPublished(data);
      try {
        await navigator.clipboard.writeText(data.url);
        showToast(S.chat.shareLinkCopied);
      } catch {
        // The result row still offers copy / open.
      }
    } finally {
      setBusy(null);
    }
  };

  const selectionPending = mode === "selection" && !!sel && sel.selected === null;
  const ready = displayTurns.length > 0 && !loadingFull && !selectionPending;
  const empty = !loadingFull && !selectionPending && !displayTurns.length;
  const longCard = ready && (displayTurns.length >= 20 || cardHeight >= 9000 || pngSizing.tooTall);
  const stampText = formatCardDate(generatedAt);
  const allTurnStarts = useMemo(
    () => [...new Set(loadedTurns.map((t) => keyAt(t.userMsgIdx)).filter((k) => !!k))],
    [loadedTurns, keyAt],
  );
  const selectedSet = new Set(sel?.selected ?? []);
  const allChecked = allTurnStarts.length > 0 && allTurnStarts.every((i) => selectedSet.has(i));
  const selectedCount = sel?.selected ? allTurnStarts.filter((i) => selectedSet.has(i)).length : 0;

  return (
    <>
      <div
        className="share-dock"
        role="dialog"
        aria-label={S.chat.shareTitle}
        style={{ "--share-sidebar": `${s.sidebarCollapsed ? 0 : s.sidebarWidth}px` } as CSSProperties}
      >
        {published && (
          <div className="share-dock-link">
            <span className="share-dock-link-label">{S.chat.shareOnlineLink}</span>
            <input
              type="text"
              readOnly
              value={published.url}
              className="share-cos-url"
              onFocus={(e) => e.currentTarget.select()}
            />
            <button type="button" className="dp-btn" onClick={() => {
              void navigator.clipboard.writeText(published.url).then(() => showToast(S.chat.shareLinkCopied));
            }}>
              <IconCheck /><span>{S.chat.shareCopyLink}</span>
            </button>
            <a className="dp-btn" href={published.url} target="_blank" rel="noopener noreferrer">
              <IconExternal /><span>{S.chat.shareOpenLink}</span>
            </a>
          </div>
        )}
        {published && !published.pages_open_in_browser && (
          <div className="share-cos-hint">{S.chat.shareCosDownloadHint}</div>
        )}
        {longCard && (
          <div className="share-dock-warn">
            {pngSizing.tooTall
              ? S.chat.shareTooTallWarn(displayTurns.length, Math.round(cardHeight))
              : S.chat.shareLongContentWarn(displayTurns.length, Math.round(cardHeight))}
          </div>
        )}
        {empty && (
          <div className="share-dock-empty">
            <span>{loadFailed ? S.chat.shareLoadFailed : S.chat.shareEmpty}</span>
            {loadFailed && (
              <button type="button" className="dp-btn" onClick={() => {
                setFullMsgs(null);
                setLoadFailed(false);
                setRetryNonce((n) => n + 1);
              }}>{S.common.refresh}</button>
            )}
          </div>
        )}

        <div className="share-dock-row">
          {mode === "selection" ? (
            <label className="share-dock-all">
              <input
                type="checkbox"
                checked={allChecked}
                disabled={!allTurnStarts.length}
                onChange={() => {
                  if (!sel) return;
                  setShareSelection(sel.sessionId, allChecked ? [] : [...allTurnStarts]);
                }}
              />
              <span>{S.chat.shareSelectAll}</span>
              <span className="share-dock-count">{S.chat.shareSelectedCount(selectedCount, allTurnStarts.length)}</span>
            </label>
          ) : (
            <div className="share-dock-title">
              <IconShare />
              <span>{S.chat.shareTurn}</span>
            </div>
          )}

          <div className="share-dock-actions">
            {loadingFull && (
              <span className="share-dock-loading"><IconSpinner /><span>{S.chat.shareLoadingSession}</span></span>
            )}
            <button type="button" className="share-tile" disabled={!ready || !!busy}
                    onClick={() => void handleCopyPng()}>
              <span className="share-tile-ico">
                {busy === "copy-png" ? <IconSpinner /> : <IconShareImageCopy />}
              </span>
              <span className="share-tile-label">{S.chat.shareCopyImage}</span>
            </button>
            <button type="button" className="share-tile" disabled={!ready || !!busy}
                    onClick={() => void handleDownloadPng()}>
              <span className="share-tile-ico">
                {busy === "download-png" ? <IconSpinner /> : <IconShareImageDownload />}
              </span>
              <span className="share-tile-label">{S.chat.shareDownloadPng}</span>
            </button>
            <button type="button" className="share-tile" disabled={!ready || !!busy}
                    onClick={() => void handleDownloadHtml()}>
              <span className="share-tile-ico">
                {busy === "download-html" ? <IconSpinner /> : <IconShareHtml />}
              </span>
              <span className="share-tile-label">{S.chat.shareDownloadHtml}</span>
            </button>
            {onlineCap?.cos_enabled && (
              <button type="button" className="share-tile" disabled={!ready || !!busy}
                      onClick={() => void handlePublishOnline()}>
                <span className="share-tile-ico">
                  {busy === "publish" ? <IconSpinner /> : <IconShareOnline />}
                </span>
                <span className="share-tile-label">
                  {busy === "publish" ? S.chat.sharePublishing : S.chat.shareOnlineLink}
                </span>
              </button>
            )}
            <button type="button" className="share-tile" disabled={!ready || !!busy}
                    onClick={() => void handleDownloadMd()}>
              <span className="share-tile-ico">
                {busy === "download-md" ? <IconSpinner /> : <IconShareMarkdown />}
              </span>
              <span className="share-tile-label">{S.chat.shareDownloadMd}</span>
            </button>
          </div>

          <button type="button" className="share-dock-close" onClick={close} aria-label={S.common.close}>
            <IconClose />
          </button>
        </div>
      </div>

      {displayTurns.length > 0 && (
        <div className="share-offscreen" aria-hidden="true">
          <div
            ref={cardRef}
            className={"share-card w-" + widthPreset}
            data-share-theme={effectiveTheme}
            data-theme={effectiveTheme}
          >
            <header className="share-card-head">
              <div className="share-card-title">{displayTitle}</div>
              <div className="share-card-meta">
                {modelName && <span className="share-card-pill">{modelName}</span>}
                {stampText && <span>{stampText}</span>}
              </div>
            </header>

            <div className="share-card-body">
              {displayTurns.map((turn) => (
                <section className="share-turn" key={turn.id}>
                  {turn.userText && <div className="share-user-bubble">{turn.userText}</div>}
                  {turn.assistantText && (
                    <div className="share-asst-block">
                      <div className="share-asst-head">
                        <span className="share-asst-label">{S.chat.shareAssistantLabel}</span>
                        {turn.model && turn.model !== modelName && (
                          <span className="share-card-pill">{turn.model}</span>
                        )}
                      </div>
                      <div className="share-md md" data-share-turn-id={turn.id}>
                        <Suspense fallback={<pre className="markdown-fallback">{turn.assistantText}</pre>}>
                          <ChatMarkdown text={turn.assistantText} streaming={false} />
                        </Suspense>
                      </div>
                    </div>
                  )}
                </section>
              ))}
            </div>

            {SHARE_SHOW_BRAND && (
              <footer className="share-card-foot">
                <div className="share-brand-left">
                  <Logo className="share-brand-logo" />
                  <div className="share-brand-meta">
                    <span className="share-brand-name">Agentica</span>
                    <span className="share-brand-sub">{S.chat.shareBrandTagline}</span>
                    <span className="share-brand-repo">{AGENTICA_REPO_SHORT}</span>
                  </div>
                </div>
                <div className="share-qr-wrap">
                  <span className="share-qr-cap">{S.chat.shareScanRepo}</span>
                  <span className="share-qr-box" title={AGENTICA_REPO_URL}>
                    <svg
                      viewBox={`0 0 ${AGENTICA_REPO_QR_VIEWBOX} ${AGENTICA_REPO_QR_VIEWBOX}`}
                      shapeRendering="crispEdges"
                      role="img"
                      aria-label={AGENTICA_REPO_URL}
                    >
                      <rect width={AGENTICA_REPO_QR_VIEWBOX} height={AGENTICA_REPO_QR_VIEWBOX} fill="#ffffff" />
                      <path d={AGENTICA_REPO_QR_PATH} fill="#111827" />
                    </svg>
                  </span>
                </div>
              </footer>
            )}
          </div>
        </div>
      )}
    </>
  );
}
