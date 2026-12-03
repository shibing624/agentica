import {
  loadAuthStatus, loadDirHistory, loadPlugins, loadProfiles,
  loadProviders, loadStatus,
} from "../data";
import { setState } from "../store";

/** Loaded lazily so opening the settings modal always refreshes current server
 *  state without statically pulling the modal chunk into the initial bundle. */
export async function primeSettings(tab: string) {
  setState({ settingsModal: { open: true }, settingsTab: tab });
  await Promise.all([
    loadStatus(), loadProfiles(), loadProviders(), loadDirHistory(), loadPlugins(),
    loadAuthStatus(),
  ]);
}
