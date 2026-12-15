import type { ReactNode } from "react";
import { useStrings } from "../i18n";
import { IconArrowRight, IconChevronDown, IconFork } from "../icons";
import { formatModelSwitchEndpoint } from "../lib/projectBadge";
import type { ModelSwitchEndpoint } from "../store";

/** Centered hairline divider with a quiet pill in the chat stream (t3code TimelineSystemDivider style). */
export function TimelineSystemDivider({
  label,
  detail,
  icon,
  tone = "neutral",
  actionLabel,
  onAction,
  expanded,
  children,
}: {
  label?: string;
  detail?: ReactNode;
  icon?: ReactNode;
  tone?: "neutral" | "danger";
  actionLabel?: string;
  onAction?: () => void;
  expanded?: boolean;
  children?: ReactNode;
}) {
  const pillContent = children ?? (
    <>
      {label && (
        <span className="tl-divider-label">
          {icon && <span className="tl-divider-icon" aria-hidden="true">{icon}</span>}
          <span>{label}</span>
        </span>
      )}
      {detail != null && detail !== "" && (
        <span className="tl-divider-detail">
          {label ? "·\u00a0" : ""}
          {detail}
        </span>
      )}
    </>
  );
  const toggleChevron = onAction && expanded !== undefined ? (
    <span className="tl-divider-chev" aria-hidden="true">
      <IconChevronDown />
    </span>
  ) : null;

  return (
    <div className={"tl-divider" + (tone === "danger" ? " danger" : "")}>
      <span className="tl-divider-line" aria-hidden="true" />
      {onAction ? (
        <button
          type="button"
          className={"tl-divider-pill action" + (expanded ? " open" : "")}
          title={actionLabel}
          aria-label={actionLabel || label}
          aria-expanded={expanded}
          onClick={onAction}
        >
          {pillContent}
          {toggleChevron}
        </button>
      ) : (
        <span className="tl-divider-pill">{pillContent}</span>
      )}
      <span className="tl-divider-line" aria-hidden="true" />
    </div>
  );
}

/** Centered divider shown in a forked conversation, linking back to the source thread when present. */
export function ForkTimelineDivider({
  sourceTitle,
  onOpenSource,
}: {
  sourceTitle?: string;
  onOpenSource?: () => void;
}) {
  const S = useStrings();
  return (
    <TimelineSystemDivider
      icon={<IconFork />}
      label={S.chat.forkedFromDivider}
      detail={sourceTitle || undefined}
      actionLabel={onOpenSource ? S.chat.openForkSource : undefined}
      onAction={onOpenSource}
    />
  );
}

/** Centered model-switch indicator (`切换模型 · model1 -> model2`). */
export function ModelSwitchDivider({
  from,
  to,
}: {
  from: ModelSwitchEndpoint;
  to: ModelSwitchEndpoint;
}) {
  const S = useStrings();
  const a = formatModelSwitchEndpoint(from);
  const b = formatModelSwitchEndpoint(to);
  return (
    <TimelineSystemDivider>
      <span className="tl-model-pair">
        <span className="tl-divider-label">{S.chat.modelSwitched}</span>
        <span className="tl-model-ep">
          <span className="tl-provider-badge" style={{ color: a.color }} aria-hidden="true">{a.code}</span>
          <span className="tl-model-name">{a.label}</span>
        </span>
        <span className="tl-model-arr" aria-hidden="true"><IconArrowRight /></span>
        <span className="tl-model-ep">
          <span className="tl-provider-badge" style={{ color: b.color }} aria-hidden="true">{b.code}</span>
          <span className="tl-model-name">{b.label}</span>
        </span>
      </span>
    </TimelineSystemDivider>
  );
}
