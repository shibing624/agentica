import type { GitStatus } from "../api";

type GitStatusSlice = Pick<GitStatus, "changes" | "changed"> | null | undefined;

export function hasGitCodeChanges(status: GitStatusSlice): boolean {
  if (!status) return false;
  if (Array.isArray(status.changes) && status.changes.length > 0) return true;
  if (Array.isArray(status.changed) && status.changed.length > 0) return true;
  return false;
}

export function gitChangesSignature(status: GitStatusSlice): string {
  if (!hasGitCodeChanges(status)) return "";
  if (Array.isArray(status?.changes) && status.changes.length > 0) {
    return status.changes
      .map((c) => `${c.path}\t${c.status}\t${c.added || 0}\t${c.removed || 0}`)
      .sort()
      .join("\n");
  }
  return (status?.changed || []).slice().sort().join("\n");
}

export function shouldAutoOpenSessionDetails({
  status,
  handledSignature,
  detailsOpen,
}: {
  status: GitStatusSlice;
  handledSignature: string | null;
  detailsOpen: boolean;
}): { open: boolean; nextHandledSignature: string } {
  const sig = gitChangesSignature(status);
  if (!sig) {
    return { open: false, nextHandledSignature: "" };
  }
  if (sig === handledSignature) {
    return { open: false, nextHandledSignature: sig };
  }
  if (detailsOpen) {
    return { open: false, nextHandledSignature: sig };
  }
  return { open: true, nextHandledSignature: sig };
}
