/**
 * Pure helpers for clickable file path breadcrumbs in the right panel
 * (t3code FileBreadcrumbs style): split a workspace-relative path into
 * project root + intermediate folder crumbs + current file crumb, plus
 * directory entry sorting and parent-folder resolution.
 */

export interface FileBreadcrumb {
  label: string;
  /** Workspace-relative path (`""` for the workspace root). */
  path: string;
  kind: "project" | "directory" | "file";
}

export interface FolderEntry {
  name: string;
  kind: "dir" | "file";
  sizeBytes?: number;
}

export function buildFileBreadcrumbs(
  projectName: string,
  relativePath: string,
  includeProject = true,
): FileBreadcrumb[] {
  const cleaned = relativePath.replaceAll("\\", "/").replace(/^\/+|\/+$/g, "");
  const parts = cleaned ? cleaned.split("/").filter(Boolean) : [];
  const crumbs: FileBreadcrumb[] = [];
  if (includeProject) {
    crumbs.push({ label: projectName || "Workspace", path: "", kind: "project" });
  }
  for (let i = 0; i < parts.length; i++) {
    const isLast = i === parts.length - 1;
    crumbs.push({
      label: parts[i]!,
      path: parts.slice(0, i + 1).join("/"),
      kind: isLast ? "file" : "directory",
    });
  }
  return crumbs;
}

export function parentFolderPath(directoryPath: string): string | null {
  const cleaned = directoryPath.replace(/^\/+|\/+$/g, "");
  if (!cleaned) return null;
  const slash = cleaned.lastIndexOf("/");
  return slash < 0 ? "" : cleaned.slice(0, slash);
}

export function folderDisplayLabel(directoryPath: string, projectName: string): string {
  const cleaned = directoryPath.replace(/^\/+|\/+$/g, "");
  if (!cleaned) return projectName || "Workspace";
  const slash = cleaned.lastIndexOf("/");
  return slash < 0 ? cleaned : cleaned.slice(slash + 1);
}

const nameCollator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

export function sortFolderEntries<T extends FolderEntry>(entries: readonly T[]): T[] {
  return [...entries].sort((a, b) => {
    if (a.kind !== b.kind) return a.kind === "dir" ? -1 : 1;
    return nameCollator.compare(a.name, b.name);
  });
}
