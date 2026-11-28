"use strict";
/**
 * Native quit confirmation modeled after deepseek-harness's DesktopQuitConfirmation.
 * Kept free of Electron imports so prompt resolution and single-flight behavior
 * are unit-tested directly under `node --test`.
 */

const QUIT_MESSAGES = {
  zh: {
    title: "Agentica",
    message: "退出 Agentica？",
    quit: "退出",
    cancel: "取消",
    quitActiveTasks: "当前正在运行的任务将会中断",
    quitScheduledTasks: "应用关闭期间，定时任务不会运行",
    quitActiveAndScheduledTasks: "当前正在运行的任务将会中断，且应用关闭期间，定时任务不会运行",
  },
  en: {
    title: "Agentica",
    message: "Quit Agentica?",
    quit: "Quit",
    cancel: "Cancel",
    quitActiveTasks: "Running tasks will be interrupted.",
    quitScheduledTasks: "Scheduled tasks will not run while the app is closed.",
    quitActiveAndScheduledTasks: "Running tasks will be interrupted, and scheduled tasks will not run while the app is closed.",
  },
};

function resolveQuitPrompt(inspection) {
  if (inspection === "unknown") return "quitActiveTasks";
  if (!inspection) return null;
  if (inspection.activeTasks && inspection.scheduledTasks) return "quitActiveAndScheduledTasks";
  if (inspection.activeTasks) return "quitActiveTasks";
  if (inspection.scheduledTasks) return "quitScheduledTasks";
  return null;
}

function quitDialogOptions({ prompt, zh, platform = process.platform, icon }) {
  const m = zh ? QUIT_MESSAGES.zh : QUIT_MESSAGES.en;
  const windows = platform === "win32";
  // macOS lays buttons out right-to-left from index 0, so index 0 ("Quit") sits
  // on the right as the primary action and index 1 ("Cancel") sits on the left.
  return {
    type: windows ? "none" : "warning",
    ...(windows && icon ? { icon } : {}),
    title: m.title,
    message: m.message,
    detail: m[prompt],
    buttons: [m.quit, m.cancel],
    defaultId: 0,
    cancelId: 1,
    noLink: true,
  };
}

function parseHealthInspection(data) {
  const activeTasks = Number(data?.active_tasks || 0) > 0;
  const scheduler = data?.scheduler;
  const activeJobs = Number(scheduler?.active_jobs || 0) > 0;
  const schedulerEnabled = scheduler && typeof scheduler.enabled === "boolean" ? scheduler.enabled : true;
  return {
    activeTasks,
    scheduledTasks: Boolean(schedulerEnabled && activeJobs),
  };
}

async function inspectHealthForQuit(baseUrl, timeoutMs = 1200) {
  const resp = await fetch(`${baseUrl}/api/health`, {
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!resp.ok) {
    throw new Error(`health HTTP ${resp.status}`);
  }
  const data = await resp.json();
  return parseHealthInspection(data);
}

class QuitConfirmation {
  constructor(options) {
    this.options = options;
    this.pending = null;
    this.disposed = false;
  }

  confirm() {
    if (this.disposed) return Promise.resolve(false);
    if (this.pending) {
      this.options.focus?.();
      return this.pending;
    }
    const run = this._decide().finally(() => {
      if (this.pending === run) this.pending = null;
    });
    this.pending = run;
    return run;
  }

  dispose() {
    this.disposed = true;
  }

  async _decide() {
    const inspectionPromise = this.options.inspect();
    if (!inspectionPromise) return true;
    const inspection = await inspectionPromise.catch(() => "unknown");
    if (this.disposed) return false;
    const prompt = resolveQuitPrompt(inspection);
    if (!prompt) return true;
    const zh = Boolean(this.options.isZh());
    const result = await this.options.show(
      quitDialogOptions({
        prompt,
        zh,
        platform: this.options.platform,
        icon: this.options.icon,
      }),
    );
    if (this.disposed) return false;
    return result.response === 0;
  }
}

module.exports = {
  QUIT_MESSAGES,
  QuitConfirmation,
  inspectHealthForQuit,
  parseHealthInspection,
  quitDialogOptions,
  resolveQuitPrompt,
};
