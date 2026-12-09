import { projectMonogram, projectToneColor } from "../lib/projectBadge";

/** Compact rounded-square monogram badge for a project (t3code ProjectMonogram style). */
export function ProjectBadge({ name, className = "" }: { name: string; className?: string }) {
  const letters = projectMonogram(name);
  const color = projectToneColor(name);
  return (
    <span
      className={"tb-project-badge" + (className ? " " + className : "")}
      style={{ color }}
      aria-hidden="true"
    >
      {letters}
    </span>
  );
}
