import { lastQueryTs } from "./format";

export type ArchivedSessionLike = Parameters<typeof lastQueryTs>[0] & {
  title: string;
  dir?: string;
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
