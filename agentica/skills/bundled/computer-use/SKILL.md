---
name: computer-use
description: >-
  Use when a user asks a local interactive macOS session to inspect or operate
  a native app window, such as a music player, spreadsheet, or document editor.
---

# Computer use on macOS

Use this workflow only for a person’s request in a local interactive desktop
session, not for a remote gateway, IM, headless run, or scheduled job. Prefer a
purpose-built app API, connector, or CLI when it can finish the task without
touching the desktop. Use the `browser` skill for ordinary browser tasks.

## Choose a driver

1. **`dsh_cua` MCP (preferred when present)**: look for `cua_get_api_reference`,
   `cua_run_code`, and `cua_reset` in your tool list (or check `use_capability`
   if `dsh_cua` uses `defer_schema`). Use it first when available — it runs in
   process with typed `cua` calls, structured accessibility inspection, and
   in-band screenshot return.
2. **Peekaboo via `execute` (fallback)**: use when `dsh_cua` MCP tools are
   unavailable.

## `dsh_cua` MCP workflow

1. Call `cua_get_api_reference` before your first `cua_run_code` call in the
   conversation, and again whenever it is no longer in context or a call fails
   on an unknown `cua` method. Follow every rule it returns (`inspect(...)`
   instead of `console`, erasable TypeScript syntax, no top-level `return`, and
   retain app/window objects across calls).
2. **Persistent session & state**: Agentica reuses one persistent MCP session
   across `cua_run_code` calls, so variables, `app`, and `win` objects stay
   alive between calls. Check current state (screenshot / tree) before retrying
   after any failure or timeout — never blindly replay a partially executed
   mutation.
3. **Targeting & input rules**:
   - Prefer `cua.getApp("<bundleId>")` (e.g. `com.google.Chrome`) when the
     target app is known rather than relying on `cua.listApps()` alone.
   - Take a fresh `getScreenshot()` in the same `cua_run_code` call before any
     coordinate click (`STALE_SNAPSHOT` / `WINDOW_CHANGED` invalidates older
     coordinates; coordinates do not transfer across resized windows).
   - Prefer accessibility actions (`invoke` / element actions) over keystrokes.
     When an app ignores non-system hotkeys (e.g. Chrome `Cmd+A`/`Cmd+C`),
     call `app.activate()` and pass `{ useSystemInput: true }` to `pressKey`.
   - When reading or restoring clipboard text via `node:child_process`
     (`pbpaste` / `pbcopy`), always pass `env: { LANG: "en_US.UTF-8", LC_ALL: "en_US.UTF-8" }`
     because CUA starts with an empty `process.env` and non-UTF-8 locales
     corrupt non-ASCII text.
4. Observe and act via `cua_run_code`. Keep actions scoped to the window the
   user asked about; if the task requires taking over foreground focus or shared
   keyboard/mouse input, explain what will happen and ask once first.
5. Call `cua_reset` only when the retained REPL environment becomes unusable or
   its state must be cleared before a new task.

If configuring `dsh_cua` in `mcp.json`, set `timeout` >= `120` (startup) and
`read_timeout` >= `600` (program budget), and `DSH_CUA_CONSENT=allow` in `env`
when no interactive elicitation prompt is available.

## Peekaboo fallback (`execute`)

Only when `dsh_cua` MCP is not available:

The driver is [Peekaboo](https://github.com/openclaw/Peekaboo), macOS only
(`uname -s`). Look for it with `command -v peekaboo`, then check
`peekaboo permissions status --no-remote`. If it is missing or lacks a
permission, say what is missing and stop. Do not switch to OS input scripts
(`osascript`, `cliclick`) or another harness, and do not use another driver to
get around a refusal or a cancellation.

Do not install Peekaboo yourself. It ships from a third-party tap, and on a
managed device installing it can break endpoint compliance — some corporate
endpoint agents sign the device out of the intranet when they detect it. If the
user asks for it, name the source and let them decide; once it is present, run
`peekaboo --version` and the permission check. Ask the user to grant missing
Accessibility or Screen Recording access in System Settings; do not change those
permissions for them.

Discover the app by name and select a specific window. Ask before reading its
contents if the user has not already authorized that target; explain that a
window screenshot sent through `analyze_image` can reach the configured model
service. Authorize a specific window for the current request, not an app-wide
grant. Use fresh snapshots after changes, and don't store screenshots or raw
Base64 in the project or send them to a public file host.

Use existing `execute` calls. For example, to inspect an approved TextEdit
window, use `peekaboo window list --app=com.apple.TextEdit --json --no-remote`,
then `peekaboo see --app=com.apple.TextEdit --window-id=<listed-id> --fresh
--no-screenshot --tree --json --no-remote`. Request a window-only screenshot
with `--path` in a private temporary directory if the tree is insufficient.
For mutations, use the element ID from a fresh, reusable snapshot with
`--input-strategy=actionOnly`; disable automatic focus where supported. For
`set-value` use `--snapshot=<snapshot-id> --on=<element-id> --value=<text>
--input-strategy=actionOnly --no-auto-focus --no-remote --json`. Do not combine
its explicit snapshot with app or window selectors: the snapshot already binds
the target. For other actions, check the installed command’s `--help`. Verify
with a fresh observation before retrying a mutation with an unknown outcome.

If background operation cannot finish, explain which app needs the foreground
and what will happen. Ask once before using shared mouse/keyboard input or
switching focus, including a foreground app launch. Only proceed with that
agreed operation; stop on refusal or cancellation.

In the `auto` tier the first command that operates the desktop (click, type,
set-value, close a window) shows an approval card, and that one approval covers
desktop commands until the turn ends. Observing (`see`, `window list`) shows
none. Run `peekaboo` directly in `execute`, not from a script file, so the card
shows what will happen. Stay inside the window the user asked about: the card
is consent for this task, not for other apps.
