/** Composer commands, shared by the `+` menu and the `/` menu so the two never
 *  drift (same ids, labels, order). Pure; ChatPage runs them. */

export type CommandId = "file" | "skill" | "goal" | "queue" | "compact" | "permission" | "model" | "export";

export type CommandStrings = {
  cmdGroupAdd: string;
  cmdGroupCommands: string;
  cmdGroupSkills: string;
  cmdFile: string;
  cmdSkill: string;
  cmdGoal: string;
  cmdQueue: string;
  cmdCompact: string;
  cmdPermission: string;
  cmdModel: string;
  cmdExport: string;
  slashGoal: string;
  slashQueue: string;
  slashCompact: string;
  cmdPermissionDesc: string;
  cmdModelDesc: string;
  cmdExportDesc: string;
};

export type MenuItem = {
  key: string;
  /** Present for built-ins; skills carry their slash command in `cmd`. */
  id?: CommandId;
  cmd: string;
  label: string;
  desc: string;
  kind: "command" | "skill";
};

export type MenuGroup = { title: string; items: MenuItem[] };

function command(id: CommandId, S: CommandStrings): MenuItem {
  const label: Record<CommandId, string> = {
    file: S.cmdFile, skill: S.cmdSkill, goal: S.cmdGoal, queue: S.cmdQueue, compact: S.cmdCompact,
    permission: S.cmdPermission, model: S.cmdModel, export: S.cmdExport,
  };
  const desc: Record<CommandId, string> = {
    file: "", skill: "", goal: S.slashGoal, queue: S.slashQueue, compact: S.slashCompact,
    permission: S.cmdPermissionDesc, model: S.cmdModelDesc, export: S.cmdExportDesc,
  };
  return { key: "cmd:" + id, id, cmd: "/" + id, label: label[id], desc: desc[id], kind: "command" };
}

/** The `+` button: things to add to the message, then session commands. */
export function plusMenuGroups(S: CommandStrings): MenuGroup[] {
  return [
    { title: S.cmdGroupAdd, items: (["file", "skill", "goal"] as const).map((id) => command(id, S)) },
    { title: S.cmdGroupCommands, items: (["compact", "permission", "model", "export"] as const).map((id) => command(id, S)) },
  ];
}

/** Skills the user can invoke by slash command, as menu items. */
export function skillItems(skills: Array<Record<string, any>>): MenuItem[] {
  const out: MenuItem[] = [];
  for (const sk of skills || []) {
    if (sk.is_hidden || sk.user_invocable === false) continue;
    const cmd = String(sk.slash || sk.trigger || "").toLowerCase();
    if (!cmd.startsWith("/")) continue;
    out.push({ key: "skill:" + cmd, cmd, label: String(sk.name || cmd), desc: String(sk.description || ""), kind: "skill" });
  }
  return out;
}

/**
 * The `/` menu for what has been typed so far (``query`` starts with "/").
 * A command matches on its slash name or its label, a skill on its slash
 * command or its name; both by prefix. Empty groups are dropped.
 *
 * When triggered `inline` (mid-message), leading-only prefix commands like
 * `/queue` are omitted while skills and action/picker commands stay available.
 */
export function slashMenuGroups(
  query: string,
  skills: Array<Record<string, any>>,
  S: CommandStrings,
  position: "leading" | "inline" = "leading",
): MenuGroup[] {
  const q = query.replace(/^\//, "").toLowerCase();
  const hit = (it: MenuItem) => !q
    || it.cmd.slice(1).toLowerCase().startsWith(q)
    || it.label.toLowerCase().startsWith(q);
  const cmdIds: readonly CommandId[] = position === "leading"
    ? ["goal", "queue", "compact", "permission", "model", "export"]
    : ["goal", "compact", "permission", "model", "export"];
  const commands = cmdIds
    .map((id) => command(id, S)).filter(hit);
  const skill = skillItems(skills).filter(hit);
  return [
    { title: S.cmdGroupCommands, items: commands },
    { title: S.cmdGroupSkills, items: skill },
  ].filter((g) => g.items.length);
}

/** Groups flattened in display order: the keyboard cursor walks this. */
export function flatItems(groups: MenuGroup[]): MenuItem[] {
  return groups.flatMap((g) => g.items);
}

export type PickerOption = {
  key: string;
  label: string;
  /** Grey text after the label (profile name, a mode's hint). */
  sub?: string;
  icon?: import("react").ReactNode;
  selected?: boolean;
};
export type PickerGroup = { title: string; options: PickerOption[] };

/** Options whose label or sub contains ``query`` (case-insensitive); empty groups dropped. */
export function filterPicker(groups: PickerGroup[], query: string): PickerGroup[] {
  const q = query.trim().toLowerCase();
  if (!q) return groups.filter((g) => g.options.length);
  return groups
    .map((g) => ({ ...g, options: g.options.filter((o) => (o.label + " " + (o.sub || "") + " " + o.key).toLowerCase().includes(q)) }))
    .filter((g) => g.options.length);
}
