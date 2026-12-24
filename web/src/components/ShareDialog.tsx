import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconCheck, IconClose, IconCopyOutline, IconDownload, IconExternal, IconLink, IconShare, IconSpinner, Logo,
} from "../icons";
import { eventsToChatMsgs } from "../lib/hydrateMessages";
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
  type ShareFormat,
  type ShareLabels,
  type ShareTurn,
} from "../lib/shareExport";
import { closeShareDialog, resolvedTheme, showToast, useAppState, type ChatMsg } from "../store";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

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

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function formatCardDate(ts: number): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function ShareDialog() {
  const s = useAppState();
  const target = s.shareTarget;
  if (!target) return null;
  return <ShareDialogInner key={`${target.sessionId}:${target.mode}:${target.msgIdx ?? ""}`} />;
}

function ShareDialogInner() {
  const s = useAppState();
  const S = useStrings();
  const target = s.shareTarget!;
  const sess = s.sessions[target.sessionId];

  const [format, setFormat] = useState<ShareFormat>("png");
  const [fullMsgs, setFullMsgs] = useState<ChatMsg[] | null>(null);
  const [loadingFull, setLoadingFull] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [cardHeight, setCardHeight] = useState(0);
  const [onlineCap, setOnlineCap] = useState<api.ShareCapabilities | null>(null);
  const [published, setPublished] = useState<api.SharePublishResult | null>(null);
  const [generatedAt] = useState(() => Date.now());
  const [isMobile, setIsMobile] = useState(() => window.innerWidth <= MOBILE_BREAKPOINT);

  const cardRef = useRef<HTMLDivElement>(null);
  const downOnBackdrop = useRef(false);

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

  const workspaceDir = sess?.dir || s.serverDir || "";
  const rawTitle = sess?.title || "Agentica";

  const loadedTurns = useMemo(
    () => extractShareTurns(sess?.msgs ?? [], workspaceDir),
    [sess?.msgs, workspaceDir],
  );

  const anchorUuid = target.msgIdx != null ? sess?.msgs[target.msgIdx]?.uuid : undefined;
  const loadedTurn = target.mode === "turn"
    ? loadedTurns.find((t) => t.assistantMsgIdx === target.msgIdx)
    : undefined;
  const needsFullTranscript = !target.turns && (target.mode === "selection" || !loadedTurn);

  useEffect(() => {
    if (!needsFullTranscript || fullMsgs !== null) return;
    let active = true;
    setLoadingFull(true);
    void fetchFullSessionMessages(target.sessionId).then((msgs) => {
      if (!active) return;
      setLoadingFull(false);
      if (msgs) setFullMsgs(msgs);
    });
    return () => { active = false; };
  }, [needsFullTranscript, fullMsgs, target.sessionId]);

  const chosenTurns = useMemo<ShareTurn[]>(() => {
    if (target.turns) return target.turns;
    if (target.mode === "turn") {
      if (loadedTurn) return [loadedTurn];
      const full = extractShareTurns(fullMsgs ?? [], workspaceDir);
      const byUuid = anchorUuid
        ? full.find((t) => t.assistantMsgIdx != null && fullMsgs?.[t.assistantMsgIdx]?.uuid === anchorUuid)
        : undefined;
      if (byUuid) return [byUuid];
      const anchorText = target.msgIdx != null ? sess?.msgs[target.msgIdx]?.content : undefined;
      const byText = anchorText ? full.find((t) => t.assistantText === anchorText) : undefined;
      return byText ? [byText] : [];
    }
    return extractShareTurns(fullMsgs ?? [], workspaceDir);
  }, [target, loadedTurn, fullMsgs, workspaceDir, anchorUuid, sess]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopImmediatePropagation();
        closeShareDialog();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => document.removeEventListener("keydown", onKey, true);
  }, []);

  const displayTurns = useMemo(
    () => applyShareSanitization(chosenTurns, SHARE_SANITIZE, workspaceDir),
    [chosenTurns, workspaceDir],
  );

  const displayTitle = useMemo(
    () => sanitizeShareText(rawTitle, workspaceDir),
    [rawTitle, workspaceDir],
  );

  const modelName = useMemo(() => {
    const fallback = (s.sessionModel?.id === target.sessionId ? s.sessionModel.model : "") || s.serverModel || "";
    return primaryShareModel(chosenTurns, fallback);
  }, [chosenTurns, s.sessionModel, s.serverModel, target.sessionId]);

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
  }), [effectiveTheme, workspaceDir]);

  const markdownText = useMemo(
    () => renderShareMarkdown(shareDoc, shareOpts, labels),
    [shareDoc, shareOpts, labels],
  );

  // A published link must never outlive the content it points at.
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
  }, [displayTurns, format, widthPreset]);

  const pngSizing = resolvePngPixelRatio(cardHeight);

  const collectRenderedTurnHtml = useCallback((): Map<string, string> | undefined => {
    const root = cardRef.current;
    if (!root) return undefined;
    const map = new Map<string, string>();
    root.querySelectorAll<HTMLElement>("[data-share-turn-id]").forEach((node) => {
      const id = node.dataset.shareTurnId;
      if (!id) return;
      const clone = node.cloneNode(true) as HTMLElement;
      clone.querySelectorAll(".code-frame-copy").forEach((btn) => btn.remove());
      map.set(id, clone.innerHTML);
    });
    return map.size ? map : undefined;
  }, []);

  const buildHtmlDocument = useCallback(
    () => renderShareHtml(shareDoc, shareOpts, labels, collectRenderedTurnHtml()),
    [shareDoc, shareOpts, labels, collectRenderedTurnHtml],
  );

  const renderCardToPngBlob = useCallback(async (): Promise<Blob> => {
    const el = cardRef.current;
    if (!el) throw new Error("Preview not ready");
    const { domToBlob } = await import("modern-screenshot");
    const { ratio } = resolvePngPixelRatio(el.scrollHeight);
    const blob = await domToBlob(el, {
      scale: ratio,
      type: "image/png",
      backgroundColor: effectiveTheme === "dark" ? "#161b22" : "#ffffff",
    });
    if (!blob) throw new Error("Failed to render image");
    return blob;
  }, [effectiveTheme]);

  const handleCopyPng = async () => {
    if (!displayTurns.length || busy) return;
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
          // Fall through to PNG download when browser/context blocks image clipboard.
        }
      }
      triggerDownload(blob, shareFilename(displayTitle, "png"));
      showToast(S.chat.shareImageCopyFallback, 3000);
    } catch (err: any) {
      showToast(S.chat.shareExportFailed(String(err?.message || err)), 3500);
    } finally {
      setBusy(null);
    }
  };

  const handleDownloadPng = async () => {
    if (!displayTurns.length || busy) return;
    setBusy("download-png");
    try {
      const blob = await renderCardToPngBlob();
      triggerDownload(blob, shareFilename(displayTitle, "png"));
      showToast(S.chat.sharePngDownloaded);
    } catch (err: any) {
      showToast(S.chat.shareExportFailed(String(err?.message || err)), 3500);
    } finally {
      setBusy(null);
    }
  };

  const handleDownloadHtml = () => {
    if (!displayTurns.length || busy) return;
    const blob = new Blob([buildHtmlDocument()], { type: "text/html;charset=utf-8" });
    triggerDownload(blob, shareFilename(displayTitle, "html"));
    showToast(S.chat.shareHtmlDownloaded);
  };

  const handleCopyMd = async () => {
    if (!displayTurns.length || busy) return;
    try {
      await navigator.clipboard.writeText(markdownText);
      showToast(S.chat.shareMdCopied);
    } catch (err: any) {
      showToast(S.chat.shareExportFailed(String(err?.message || err)), 3500);
    }
  };

  const handleDownloadMd = () => {
    if (!displayTurns.length || busy) return;
    const blob = new Blob([markdownText], { type: "text/markdown;charset=utf-8" });
    triggerDownload(blob, shareFilename(displayTitle, "md"));
    showToast(S.chat.shareMdDownloaded);
  };

  const handlePublishOnline = async () => {
    if (!displayTurns.length || busy) return;
    setBusy("publish");
    try {
      const { ok, data, error } = await api.publishShareHtml(buildHtmlDocument(), displayTitle);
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

  const ready = displayTurns.length > 0 && !loadingFull;
  const stampText = formatCardDate(generatedAt);

  return (
    <div
      className="dlg-overlay open share-overlay"
      onMouseDown={(e) => { downOnBackdrop.current = e.target === e.currentTarget; }}
      onClick={(e) => { if (downOnBackdrop.current && e.target === e.currentTarget) closeShareDialog(); }}
    >
      <div className="dlg share-dlg" role="dialog" aria-label={S.chat.shareTitle} onClick={(e) => e.stopPropagation()}>
        <div className="dlg-head">
          <h3 className="share-dlg-title"><IconShare /><span>{S.chat.shareTitle}</span></h3>
          <button type="button" className="ib" onClick={closeShareDialog} aria-label={S.common.close}><IconClose /></button>
        </div>

        <div className="share-layout">
          <div className="share-preview-pane">
            {loadingFull ? (
              <div className="share-empty-state"><IconSpinner /><span>{S.chat.shareLoadingSession}</span></div>
            ) : !displayTurns.length ? (
              <div className="share-empty-state"><span>{S.chat.shareEmpty}</span></div>
            ) : (
              <>
                {format === "markdown" && <pre className="share-md-pre">{markdownText}</pre>}
                <div className={"share-stage" + (format === "markdown" ? " share-stage-hidden" : "")}>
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
              </>
            )}
          </div>

          <aside className="share-controls">
            <div className="share-tabs" role="tablist">
              {(["png", "html", "markdown"] as ShareFormat[]).map((f) => (
                <button
                  key={f}
                  type="button"
                  role="tab"
                  aria-selected={format === f}
                  className={"share-tab" + (format === f ? " on" : "")}
                  onClick={() => setFormat(f)}
                >
                  {f === "png" ? S.chat.shareFormatPng : f === "html" ? S.chat.shareFormatHtml : S.chat.shareFormatMd}
                </button>
              ))}
            </div>

            {format === "png" && pngSizing.tooTall && (
              <div className="share-warn">{S.chat.shareTooTallWarn}</div>
            )}

            <div className="share-actions">
              {format === "png" && (
                <>
                  <button type="button" className="dp-btn primary share-act-btn" disabled={!ready || !!busy}
                          onClick={() => void handleCopyPng()}>
                    {busy === "copy-png" ? <IconSpinner /> : <IconCopyOutline />}
                    <span>{S.chat.shareCopyImage}</span>
                  </button>
                  <button type="button" className="dp-btn share-act-btn" disabled={!ready || !!busy}
                          onClick={() => void handleDownloadPng()}>
                    {busy === "download-png" ? <IconSpinner /> : <IconDownload />}
                    <span>{S.chat.shareDownloadPng}</span>
                  </button>
                </>
              )}
              {format === "html" && (
                <>
                  <button type="button" className="dp-btn primary share-act-btn" disabled={!ready || !!busy}
                          onClick={handleDownloadHtml}>
                    <IconDownload />
                    <span>{S.chat.shareDownloadHtml}</span>
                  </button>
                  {onlineCap?.cos_enabled && (
                    <button type="button" className="dp-btn share-act-btn" disabled={!ready || !!busy}
                            onClick={() => void handlePublishOnline()}>
                      {busy === "publish" ? <IconSpinner /> : <IconLink />}
                      <span>{busy === "publish" ? S.chat.sharePublishing : S.chat.shareOnlineLink}</span>
                    </button>
                  )}
                  {published && (
                    <div className="share-cos-result">
                      <input type="text" readOnly value={published.url} className="share-cos-url"
                             onFocus={(e) => e.currentTarget.select()} />
                      <div className="share-cos-btns">
                        <button type="button" className="dp-btn" onClick={() => {
                          void navigator.clipboard.writeText(published.url).then(() => showToast(S.chat.shareLinkCopied));
                        }}>
                          <IconCheck /><span>{S.chat.shareCopyLink}</span>
                        </button>
                        <a className="dp-btn" href={published.url} target="_blank" rel="noopener noreferrer">
                          <IconExternal /><span>{S.chat.shareOpenLink}</span>
                        </a>
                      </div>
                      {!published.pages_open_in_browser && (
                        <div className="share-cos-hint">{S.chat.shareCosDownloadHint}</div>
                      )}
                    </div>
                  )}
                </>
              )}
              {format === "markdown" && (
                <>
                  <button type="button" className="dp-btn primary share-act-btn" disabled={!ready || !!busy}
                          onClick={() => void handleCopyMd()}>
                    <IconCopyOutline />
                    <span>{S.chat.shareCopyMd}</span>
                  </button>
                  <button type="button" className="dp-btn share-act-btn" disabled={!ready || !!busy}
                          onClick={handleDownloadMd}>
                    <IconDownload />
                    <span>{S.chat.shareDownloadMd}</span>
                  </button>
                </>
              )}
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
