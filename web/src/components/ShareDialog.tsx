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
  selectShareTurns,
  shareFilename,
  type ShareFormat,
  type ShareLabels,
  type ShareScope,
  type ShareTheme,
  type ShareWidthPreset,
} from "../lib/shareExport";
import { firstLine } from "../lib/workActivity";
import { closeShareDialog, resolvedTheme, showToast, useAppState, type ChatMsg } from "../store";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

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
  return <ShareDialogInner key={`${target.sessionId}:${target.scope}:${target.msgIdx ?? ""}`} />;
}

function ShareDialogInner() {
  const s = useAppState();
  const S = useStrings();
  const target = s.shareTarget!;
  const sess = s.sessions[target.sessionId];

  const [format, setFormat] = useState<ShareFormat>("png");
  const [scope, setScope] = useState<ShareScope>(target.scope === "turn" ? "turn" : "session");
  const [sanitize, setSanitize] = useState(true);
  const [includeProcess, setIncludeProcess] = useState(false);
  const [showBrand, setShowBrand] = useState(true);
  const [widthPreset, setWidthPreset] = useState<ShareWidthPreset>("mobile");
  const [themeChoice, setThemeChoice] = useState<ShareTheme>("auto");
  const [fullMsgs, setFullMsgs] = useState<ChatMsg[] | null>(null);
  const [loadingFull, setLoadingFull] = useState(false);
  const [selectedIds, setSelectedIds] = useState<Set<string> | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [cardHeight, setCardHeight] = useState(0);
  const [cosCap, setCosCap] = useState<api.ShareCapabilities | null>(null);
  const [published, setPublished] = useState<api.SharePublishResult | null>(null);
  const [generatedAt] = useState(() => Date.now());

  const cardRef = useRef<HTMLDivElement>(null);
  const downOnBackdrop = useRef(false);

  const needsFullTranscript = useMemo(() => {
    if (!sess) return true;
    const partial = !sess.msgs.length || Boolean(sess.hasOlder) || Boolean(sess.hasNewer);
    if (scope === "session" || scope === "up_to_turn") return partial;
    return !sess.msgs.length;
  }, [sess, scope]);

  useEffect(() => {
    let active = true;
    void api.fetchShareCapabilities().then(({ ok, data }) => {
      if (active && ok && data) setCosCap(data);
    });
    return () => { active = false; };
  }, []);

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

  const sourceMsgs = fullMsgs ?? sess?.msgs ?? [];
  const workspaceDir = sess?.dir || s.serverDir || "";
  const rawTitle = sess?.title || "Agentica";

  const allTurns = useMemo(
    () => extractShareTurns(sourceMsgs, workspaceDir),
    [sourceMsgs, workspaceDir],
  );

  useEffect(() => {
    if (allTurns.length && selectedIds === null) {
      setSelectedIds(new Set(allTurns.map((t) => t.id)));
    }
  }, [allTurns, selectedIds]);

  const effectiveAnchorIdx = useMemo(() => {
    if (target.msgIdx == null) return undefined;
    if (!fullMsgs || !sess) return target.msgIdx;
    const orig = sess.msgs[target.msgIdx];
    if (!orig) return target.msgIdx;
    if (orig.uuid) {
      const hit = fullMsgs.findIndex((m) => m.uuid === orig.uuid);
      if (hit >= 0) return hit;
    }
    const offset = Math.max(0, fullMsgs.length - sess.msgs.length);
    return target.msgIdx + offset;
  }, [target.msgIdx, fullMsgs, sess]);

  const chosenTurns = useMemo(
    () => selectShareTurns(allTurns, scope, effectiveAnchorIdx, scope === "session" ? (selectedIds ?? undefined) : undefined),
    [allTurns, scope, effectiveAnchorIdx, selectedIds],
  );

  const displayTurns = useMemo(
    () => applyShareSanitization(chosenTurns, sanitize, workspaceDir),
    [chosenTurns, sanitize, workspaceDir],
  );

  const displayTitle = useMemo(
    () => (sanitize ? sanitizeShareText(rawTitle, workspaceDir) : rawTitle),
    [rawTitle, sanitize, workspaceDir],
  );

  const modelName = useMemo(() => {
    const fallback = (s.sessionModel?.id === target.sessionId ? s.sessionModel.model : "") || s.serverModel || "";
    return primaryShareModel(chosenTurns, fallback);
  }, [chosenTurns, s.sessionModel, s.serverModel, target.sessionId]);

  const effectiveTheme: "light" | "dark" = themeChoice === "auto"
    ? (resolvedTheme(s.theme) as "light" | "dark")
    : themeChoice;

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
    includeProcess,
    sanitize,
    showBrand,
    theme: themeChoice,
    workspaceDir,
  }), [includeProcess, sanitize, showBrand, themeChoice, workspaceDir]);

  const markdownText = useMemo(
    () => renderShareMarkdown(shareDoc, shareOpts, labels),
    [shareDoc, shareOpts, labels],
  );

  // Reset published link whenever content/options change so users never copy a stale URL.
  useEffect(() => {
    setPublished(null);
  }, [scope, sanitize, includeProcess, showBrand, themeChoice, selectedIds]);

  useEffect(() => {
    const el = cardRef.current;
    if (!el) return;
    const measure = () => setCardHeight(el.scrollHeight);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [displayTurns, format, widthPreset, includeProcess, showBrand]);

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

  const buildHtmlDocument = useCallback(() => {
    return renderShareHtml(shareDoc, shareOpts, labels, collectRenderedTurnHtml());
  }, [shareDoc, shareOpts, labels, collectRenderedTurnHtml]);

  const renderCardToPngBlob = useCallback(async (): Promise<Blob> => {
    const el = cardRef.current;
    if (!el) throw new Error("Preview not ready");
    const { domToBlob } = await import("modern-screenshot");
    const { ratio } = resolvePngPixelRatio(el.scrollHeight);
    const bg = effectiveTheme === "dark" ? "#161b22" : "#ffffff";
    const blob = await domToBlob(el, {
      scale: ratio,
      type: "image/png",
      backgroundColor: bg,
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
    const html = buildHtmlDocument();
    const blob = new Blob([html], { type: "text/html;charset=utf-8" });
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

  const handlePublishCos = async () => {
    if (!displayTurns.length || busy) return;
    setBusy("publish");
    try {
      const html = buildHtmlDocument();
      const { ok, data, error } = await api.publishShareHtml(html, displayTitle);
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
        // User can still copy via the button below.
      }
    } finally {
      setBusy(null);
    }
  };

  const toggleTurnId = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev ?? allTurns.map((t) => t.id));
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const selectedCount = selectedIds ? allTurns.filter((t) => selectedIds.has(t.id)).length : allTurns.length;
  const fromTurnEntry = target.scope === "turn" && target.msgIdx != null;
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
                {format === "markdown" && (
                  <pre className="share-md-pre">{markdownText}</pre>
                )}
                <div className={"share-stage" + (format === "markdown" ? " share-stage-hidden" : "")}>
                  <div
                    ref={cardRef}
                    className={"share-card " + (format === "html" ? "w-desktop" : `w-${widthPreset}`)}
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
                          {turn.userText && (
                            <div className="share-user-bubble">{turn.userText}</div>
                          )}
                          {(turn.assistantText || (includeProcess && (turn.thinking || turn.tools.length > 0))) && (
                            <div className="share-asst-block">
                              <div className="share-asst-head">
                                <span className="share-asst-label">{S.chat.shareAssistantLabel}</span>
                                {turn.model && turn.model !== modelName && (
                                  <span className="share-card-pill">{turn.model}</span>
                                )}
                              </div>
                              {includeProcess && (turn.thinking || turn.tools.length > 0) && (
                                <div className="share-proc-box">
                                  <div className="share-proc-title">
                                    {S.chat.shareProcessSummary(turn.tools.length, Boolean(turn.thinking))}
                                  </div>
                                  {turn.thinking && (
                                    <div className="share-proc-think">{firstLine(turn.thinking)}</div>
                                  )}
                                  {turn.tools.length > 0 && (
                                    <ul className="share-proc-tools">
                                      {turn.tools.slice(0, 12).map((step, i) => (
                                        <li key={i}>
                                          <span className="share-proc-name">{step.name}</span>
                                          {step.summary && <span className="share-proc-sum">{step.summary}</span>}
                                          {step.isError && <span className="share-proc-err">error</span>}
                                        </li>
                                      ))}
                                      {turn.tools.length > 12 && (
                                        <li className="share-proc-more">+{turn.tools.length - 12}</li>
                                      )}
                                    </ul>
                                  )}
                                </div>
                              )}
                              {turn.assistantText && (
                                <div className="share-md md" data-share-turn-id={turn.id}>
                                  <Suspense fallback={<pre className="markdown-fallback">{turn.assistantText}</pre>}>
                                    <ChatMarkdown text={turn.assistantText} streaming={false} />
                                  </Suspense>
                                </div>
                              )}
                            </div>
                          )}
                        </section>
                      ))}
                    </div>

                    {showBrand && (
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
            <div className="share-sec">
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
            </div>

            {fromTurnEntry && (
              <div className="share-sec">
                <div className="share-sec-label">{S.chat.shareScopeLabel}</div>
                <div className="share-pills">
                  {([
                    ["turn", S.chat.shareScopeTurn],
                    ["answer_only", S.chat.shareScopeAnswerOnly],
                    ["up_to_turn", S.chat.shareScopeUpToTurn],
                    ["session", S.chat.shareScopeSession],
                  ] as const).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      className={"share-pill" + (scope === val ? " on" : "")}
                      onClick={() => setScope(val)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {scope === "session" && allTurns.length > 1 && (
              <div className="share-sec">
                <div className="share-sec-head">
                  <span className="share-sec-label">{S.chat.shareSelectTurns}</span>
                  <span className="share-turn-actions">
                    <button type="button" className="share-mini-link" onClick={() => setSelectedIds(new Set(allTurns.map((t) => t.id)))}>
                      {S.chat.shareSelectAll}
                    </button>
                    <button type="button" className="share-mini-link" onClick={() => setSelectedIds(new Set())}>
                      {S.chat.shareSelectNone}
                    </button>
                  </span>
                </div>
                <div className="share-turn-list">
                  {allTurns.map((t) => {
                    const checked = selectedIds ? selectedIds.has(t.id) : true;
                    const rawLabel = firstLine(t.userText || t.assistantText || "") || `#${t.index}`;
                    const label = sanitize ? sanitizeShareText(rawLabel, workspaceDir) : rawLabel;
                    return (
                      <label key={t.id} className="share-turn-pick">
                        <input type="checkbox" checked={checked} onChange={() => toggleTurnId(t.id)} />
                        <span className="share-turn-num">#{t.index}</span>
                        <span className="share-turn-preview">{label}</span>
                      </label>
                    );
                  })}
                </div>
                <div className="share-sec-meta">{S.chat.shareSelectedCount(selectedCount, allTurns.length)}</div>
              </div>
            )}

            <div className="share-sec">
              <div className="share-sec-label">{S.chat.shareOptionsLabel}</div>
              <label className="share-check">
                <input type="checkbox" checked={sanitize} onChange={(e) => setSanitize(e.target.checked)} />
                <span>{S.chat.shareSanitize}</span>
              </label>
              <label className="share-check">
                <input type="checkbox" checked={includeProcess} onChange={(e) => setIncludeProcess(e.target.checked)} />
                <span>{S.chat.shareIncludeProcess}</span>
              </label>
              <label className="share-check">
                <input type="checkbox" checked={showBrand} onChange={(e) => setShowBrand(e.target.checked)} />
                <span>{S.chat.shareShowBrand}</span>
              </label>
            </div>

            {format === "png" && (
              <div className="share-sec">
                <div className="share-sec-label">{S.chat.shareWidthLabel}</div>
                <div className="share-pills">
                  <button type="button" className={"share-pill" + (widthPreset === "mobile" ? " on" : "")}
                          onClick={() => setWidthPreset("mobile")}>
                    {S.chat.shareWidthMobile}
                  </button>
                  <button type="button" className={"share-pill" + (widthPreset === "desktop" ? " on" : "")}
                          onClick={() => setWidthPreset("desktop")}>
                    {S.chat.shareWidthDesktop}
                  </button>
                </div>
              </div>
            )}

            {format !== "markdown" && (
              <div className="share-sec">
                <div className="share-sec-label">{S.chat.shareThemeLabel}</div>
                <div className="share-pills">
                  {([
                    ["auto", S.chat.shareThemeAuto],
                    ["light", S.chat.shareThemeLight],
                    ["dark", S.chat.shareThemeDark],
                  ] as const).map(([val, label]) => (
                    <button key={val} type="button" className={"share-pill" + (themeChoice === val ? " on" : "")}
                            onClick={() => setThemeChoice(val)}>
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {format === "png" && pngSizing.tooTall && (
              <div className="share-warn">{S.chat.shareTooTallWarn}</div>
            )}

            <div className="share-actions">
              {format === "png" && (
                <>
                  <button type="button" className="dp-btn primary share-act-btn" disabled={!displayTurns.length || !!busy || loadingFull}
                          onClick={() => void handleCopyPng()}>
                    {busy === "copy-png" ? <IconSpinner /> : <IconCopyOutline />}
                    <span>{S.chat.shareCopyImage}</span>
                  </button>
                  <button type="button" className="dp-btn share-act-btn" disabled={!displayTurns.length || !!busy || loadingFull}
                          onClick={() => void handleDownloadPng()}>
                    {busy === "download-png" ? <IconSpinner /> : <IconDownload />}
                    <span>{S.chat.shareDownloadPng}</span>
                  </button>
                </>
              )}
              {format === "html" && (
                <button type="button" className="dp-btn primary share-act-btn" disabled={!displayTurns.length || !!busy || loadingFull}
                        onClick={handleDownloadHtml}>
                  <IconDownload />
                  <span>{S.chat.shareDownloadHtml}</span>
                </button>
              )}
              {format === "markdown" && (
                <>
                  <button type="button" className="dp-btn primary share-act-btn" disabled={!displayTurns.length || !!busy || loadingFull}
                          onClick={() => void handleCopyMd()}>
                    <IconCopyOutline />
                    <span>{S.chat.shareCopyMd}</span>
                  </button>
                  <button type="button" className="dp-btn share-act-btn" disabled={!displayTurns.length || !!busy || loadingFull}
                          onClick={handleDownloadMd}>
                    <IconDownload />
                    <span>{S.chat.shareDownloadMd}</span>
                  </button>
                </>
              )}

              {cosCap?.cos_enabled && (
                <div className="share-cos-sec">
                  <button type="button" className="dp-btn share-act-btn" disabled={!displayTurns.length || !!busy || loadingFull}
                          onClick={() => void handlePublishCos()}>
                    {busy === "publish" ? <IconSpinner /> : <IconLink />}
                    <span>{busy === "publish" ? S.chat.sharePublishing : S.chat.sharePublishLink}</span>
                  </button>
                  {published && (
                    <div className="share-cos-result">
                      <input type="text" readOnly value={published.url} className="share-cos-url" onFocus={(e) => e.currentTarget.select()} />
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
                </div>
              )}
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
