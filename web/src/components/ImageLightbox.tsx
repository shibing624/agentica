import * as ContextMenu from "@radix-ui/react-context-menu";
import { useCallback, useEffect, useRef, useState, type ImgHTMLAttributes } from "react";
import { createPortal } from "react-dom";
import * as api from "../api";
import { useStrings } from "../i18n";
import { IconClose, IconCopy, IconDownload, IconFolder } from "../icons";
import { getState, showToast } from "../store";

const EXT_BY_MIME: Record<string, string> = {
  "image/png": "png",
  "image/jpeg": "jpg",
  "image/webp": "webp",
  "image/gif": "gif",
  "image/svg+xml": "svg",
  "image/bmp": "bmp",
  "image/avif": "avif",
};

function isLocalHost(): boolean {
  const host = window.location.hostname;
  return host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]";
}

function suggestImageFilename(src: string, alt: string, mimeType: string): string {
  const ext = EXT_BY_MIME[(mimeType || "").split(";")[0].trim().toLowerCase()] || "png";
  let base = "";
  try {
    const u = new URL(src, window.location.href);
    const pathParam = u.searchParams.get("path");
    const raw = (pathParam || u.pathname).split("/").filter(Boolean).pop() || "";
    if (raw && !raw.startsWith("data:") && raw.length <= 120) base = decodeURIComponent(raw);
  } catch {
    /* ignore malformed URL */
  }
  if (!base && alt) {
    const cleaned = alt.trim().replace(/[\\/:*?"<>|]+/g, "_").slice(0, 60);
    if (cleaned) base = cleaned;
  }
  if (!base) base = `image-${Date.now()}`;
  if (!/\.[a-z0-9]{2,5}$/i.test(base)) base = `${base}.${ext}`;
  return base;
}

async function fetchImageBlob(src: string): Promise<Blob> {
  const resp = await fetch(src, { credentials: "same-origin" });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.blob();
}

async function blobToPng(blob: Blob): Promise<Blob> {
  if (blob.type === "image/png") return blob;
  const objectUrl = URL.createObjectURL(blob);
  const img = new Image();
  img.src = objectUrl;
  try {
    await img.decode();
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas unavailable");
    ctx.drawImage(img, 0, 0);
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((out) => (out ? resolve(out) : reject(new Error("PNG conversion failed"))), "image/png");
    });
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

function triggerBrowserDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

type SavePickerWindow = Window & {
  showSaveFilePicker?: (opts?: {
    suggestedName?: string;
    types?: Array<{ description?: string; accept: Record<string, string[]> }>;
  }) => Promise<{
    name?: string;
    createWritable: () => Promise<{ write: (data: Blob) => Promise<void>; close: () => Promise<void> }>;
  }>;
};

/**
 * Document-level original-image preview opened by clicking a thumbnail (dsh
 * `ImageLightbox`). Closes on Escape, backdrop press, or the close control,
 * and restores focus to the opener. Supports right-click & toolbar actions
 * for Copy Image, Download (with Finder reveal toast on local gateway), and
 * Save As.
 */
export function ImageLightbox({ src, alt, onClose, container }: { src: string; alt: string; onClose: () => void; container: HTMLElement }) {
  const S = useStrings();
  const closeRef = useRef<HTMLButtonElement | null>(null);
  const menuOpenRef = useRef(false);

  const revealLabel = (() => {
    const platform = getState().serverPlatform;
    return platform === "darwin" ? S.files.revealInFinder
      : platform === "win32" ? S.files.revealInExplorer : S.files.revealInFolder;
  })();

  const handleCopyImage = useCallback(async () => {
    try {
      if (!navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
        throw new Error("Clipboard image API unavailable");
      }
      const pngPromise = fetchImageBlob(src).then(blobToPng);
      await navigator.clipboard.write([new ClipboardItem({ "image/png": pngPromise })]);
      showToast(S.common.imageCopied);
    } catch {
      showToast(S.common.copyImageFailed, 2500);
    }
  }, [src, S]);

  const handleDownload = useCallback(async () => {
    try {
      const blob = await fetchImageBlob(src);
      const filename = suggestImageFilename(src, alt, blob.type);
      if (isLocalHost()) {
        const saved = await api.saveDownloadApi(blob, filename);
        if (saved.ok && saved.data?.path) {
          const savedPath = saved.data.path;
          showToast(S.common.imageDownloaded(saved.data.filename || filename), 5000, {
            label: revealLabel,
            onClick: () => {
              void api.revealPathApi(savedPath).then(({ ok }) => {
                if (!ok) showToast(S.chat.openFailed, 2500);
              });
            },
          });
          return;
        }
      }
      triggerBrowserDownload(blob, filename);
      showToast(S.common.imageDownloadStarted);
    } catch {
      showToast(S.common.downloadFailed, 2500);
    }
  }, [src, alt, revealLabel, S]);

  const handleSaveAs = useCallback(async () => {
    try {
      const blob = await fetchImageBlob(src);
      const filename = suggestImageFilename(src, alt, blob.type);
      const picker = (window as SavePickerWindow).showSaveFilePicker;
      if (typeof picker === "function") {
        const mime = (blob.type || "image/png").split(";")[0].trim();
        const ext = "." + (EXT_BY_MIME[mime] || "png");
        const handle = await picker({
          suggestedName: filename,
          types: [{ description: "Image", accept: { [mime]: [ext] } }],
        });
        const writable = await handle.createWritable();
        await writable.write(blob);
        await writable.close();
        showToast(S.common.imageSaved(handle.name || filename));
        return;
      }
      triggerBrowserDownload(blob, filename);
      showToast(S.common.imageDownloadStarted);
    } catch (err: unknown) {
      if (err && typeof err === "object" && "name" in err && (err as { name: string }).name === "AbortError") {
        return;
      }
      showToast(S.common.downloadFailed, 2500);
    }
  }, [src, alt, S]);

  useEffect(() => {
    const restore = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (menuOpenRef.current) return;
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
      if (e.key === "Tab") { e.preventDefault(); closeRef.current?.focus(); }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      restore?.focus();
    };
  }, [onClose]);

  return createPortal(
    <div className="img-lightbox" role="dialog" aria-modal="true" aria-label={S.common.imagePreview}>
      <div className="img-lightbox-mask" aria-hidden="true" onMouseDown={onClose} />
      <ContextMenu.Root onOpenChange={(open) => { menuOpenRef.current = open; }}>
        <ContextMenu.Trigger asChild>
          <img className="img-lightbox-image" src={src} alt={alt} />
        </ContextMenu.Trigger>
        <ContextMenu.Portal container={container}>
          <ContextMenu.Content className="pt-menu chat-file-menu img-lightbox-menu" onKeyDown={(e) => e.stopPropagation()}>
            <ContextMenu.Item className="pt-menu-item" onSelect={() => void handleCopyImage()}>
              <IconCopy />{S.common.copyImage}
            </ContextMenu.Item>
            <ContextMenu.Item className="pt-menu-item" onSelect={() => void handleDownload()}>
              <IconDownload />{S.common.download}
            </ContextMenu.Item>
            <ContextMenu.Item className="pt-menu-item" onSelect={() => void handleSaveAs()}>
              <IconFolder />{S.common.saveAs}
            </ContextMenu.Item>
          </ContextMenu.Content>
        </ContextMenu.Portal>
      </ContextMenu.Root>
      <div className="img-lightbox-bar">
        <button type="button" className="img-lightbox-act" title={S.common.copyImage} aria-label={S.common.copyImage} onClick={() => void handleCopyImage()}>
          <IconCopy />
        </button>
        <button type="button" className="img-lightbox-act" title={S.common.download} aria-label={S.common.download} onClick={() => void handleDownload()}>
          <IconDownload />
        </button>
        <button type="button" className="img-lightbox-act" title={S.common.saveAs} aria-label={S.common.saveAs} onClick={() => void handleSaveAs()}>
          <IconFolder />
        </button>
        <button ref={closeRef} type="button" className="img-lightbox-close" title={S.common.close} aria-label={S.common.close} onClick={onClose}>
          <IconClose />
        </button>
      </div>
    </div>,
    container,
  );
}

/** An `<img>` thumbnail that opens the full image in the lightbox on click. */
export function PreviewableImage({
  src, fallbackSrc, alt = "", className, onError, ...rest
}: ImgHTMLAttributes<HTMLImageElement> & { src?: string; fallbackSrc?: string }) {
  const S = useStrings();
  const [container, setContainer] = useState<HTMLElement | null>(null);
  const [useFallback, setUseFallback] = useState(false);
  const [broken, setBroken] = useState(false);
  useEffect(() => {
    setUseFallback(false);
    setBroken(false);
  }, [src, fallbackSrc]);
  const close = useCallback(() => setContainer(null), []);
  const activeSrc = useFallback && fallbackSrc ? fallbackSrc : (src || fallbackSrc);
  if (!activeSrc || broken) return null;
  return (
    <>
      <button type="button" className={"img-open" + (className ? " " + className : "")}
              aria-label={alt ? `${S.common.imagePreview}: ${alt}` : S.common.imagePreview}
              onClick={(e) => { e.stopPropagation(); setContainer(e.currentTarget.closest<HTMLDialogElement>("dialog[open]") ?? document.body); }}>
        <img
          src={activeSrc}
          alt={alt}
          {...rest}
          onError={(e) => {
            if (!useFallback && src && fallbackSrc && fallbackSrc !== src) {
              setUseFallback(true);
              return;
            }
            setBroken(true);
            setContainer(null);
            onError?.(e);
          }}
        />
      </button>
      {container && <ImageLightbox src={activeSrc} alt={alt} onClose={close} container={container} />}
    </>
  );
}
