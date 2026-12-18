import { useCallback, useEffect, useRef, useState, type MouseEvent } from "react";
import { IconCopy, IconTick } from "../icons";
import { useStrings } from "../i18n";

/** How long the tick stays before the copy icon comes back. */
export const COPY_FEEDBACK_MS = 1600;

/**
 * Copy feedback that lives on the button itself: the icon turns into a tick for
 * a moment and then reverts. A toast at the top of the window is easy to miss
 * (and gone before the eye travels), so icon buttons confirm in place instead.
 */
export function useCopyFeedback(resetMs = COPY_FEEDBACK_MS) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<number | null>(null);

  useEffect(() => () => {
    if (timer.current !== null) window.clearTimeout(timer.current);
  }, []);

  const mark = useCallback(() => {
    setCopied(true);
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      timer.current = null;
      setCopied(false);
    }, resetMs);
  }, [resetMs]);

  const copy = useCallback(async (text: string) => {
    if (!text) return false;
    try {
      await navigator.clipboard.writeText(text);
      mark();
      return true;
    } catch {
      return false;
    }
  }, [mark]);

  return { copied, copy };
}

/** The copy/tick pair, for callers that own the button markup. */
export function CopyGlyph({ copied }: { copied: boolean }) {
  return copied ? <IconTick /> : <IconCopy />;
}

/**
 * An icon-only copy button: `IconCopy` → `IconTick` (green, with a pop) for
 * {@link COPY_FEEDBACK_MS}, then back. `text` may be a getter so a caller can
 * compute it at click time and skip empty values.
 */
export function CopyIconButton({
  text,
  className = "",
  title,
  ariaLabel,
  onCopied,
  onError,
  onClick,
}: {
  text: string | (() => string);
  className?: string;
  title?: string;
  ariaLabel?: string;
  onCopied?: () => void;
  onError?: () => void;
  onClick?: (e: MouseEvent<HTMLButtonElement>) => void;
}) {
  const S = useStrings();
  const { copied, copy } = useCopyFeedback();
  const label = copied ? S.common.copied : (title ?? S.common.copy);
  return (
    <button
      type="button"
      className={`copy-btn${className ? ` ${className}` : ""}${copied ? " copied" : ""}`}
      title={label}
      aria-label={copied ? S.common.copied : (ariaLabel ?? title ?? S.common.copy)}
      onClick={(e) => {
        onClick?.(e);
        void copy(typeof text === "function" ? text() : text)
          .then((ok) => (ok ? onCopied?.() : onError?.()));
      }}
    >
      <CopyGlyph copied={copied} />
    </button>
  );
}
