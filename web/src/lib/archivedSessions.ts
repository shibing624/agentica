import { lastQueryTs } from "./format";

export type ArchivedSessionLike = Parameters<typeof lastQueryTs>[0] & {
  title: string;
  dir?: string;
  projectDir?: string;
  archived?: boolean;
};

/** Return archived sessions sorted newest-first, optionally filtered by title, directory, or id. */
export function filterArchivedSessions<T extends ArchivedSessionLike>(
  sessions: Record<string, T>,
  query: string,
): Array<[string, T]> {
  const archived = Object.entries(sessions).filter(([, sess]) => Boolean(sess && sess.archived));
  archived.sort(([, a], [, b]) => lastQueryTs(b) - lastQueryTs(a));
  const q = query.trim().toLowerCase();
  if (!q) return archived;
  const terms = q.split(/\s+/).filter(Boolean);
  return archived.filter(([id, sess]) => {
    const haystack = [sess.title, sess.dir, id].map((v) => String(v || "").toLowerCase()).join("\n");
    return terms.every((term) => haystack.includes(term));
  });
}

export type ArchivedProjectGroup<T> = {
  key: string;
  dir: string;
  name: string;
  rows: Array<[string, T]>;
};

/** Group archived rows by their project directory, keeping the newest-first
 *  order of both the groups (by their first/newest row) and the rows inside. */
export function groupArchivedByProject<T extends ArchivedSessionLike>(
  rows: Array<[string, T]>,
  nameForDir: (dir: string) => string,
): Array<ArchivedProjectGroup<T>> {
  const groups: Array<ArchivedProjectGroup<T>> = [];
  const byKey = new Map<string, ArchivedProjectGroup<T>>();
  for (const row of rows) {
    const [id, sess] = row;
    const dir = String(sess.projectDir || sess.dir || "");
    const key = dir.replace(/\/+$/, "") || "__none__";
    let group = byKey.get(key);
    if (!group) {
      group = { key, dir, name: nameForDir(dir), rows: [] };
      byKey.set(key, group);
      groups.push(group);
    }
    group.rows.push([id, sess]);
  }
  return groups;
}
