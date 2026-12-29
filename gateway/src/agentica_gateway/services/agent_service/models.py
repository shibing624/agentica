# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Model config resolution, profile switching, and side-task calls for AgentService.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

from agentica.agent.runtime_spec import build_fallback_models, build_sibling_model
from agentica.config.context_window import resolve_context_window
from agentica.config.profiles import (
    apply_global_config,
    provider_api_key_env,
    reasoning_effort_field,
    reasoning_effort_options,
    set_active_profile,
)
from agentica.utils.log import logger

from ...config import settings
from .types import _profile_model_config, _sibling_model_fields


def _pkg():
    return sys.modules["agentica_gateway.services.agent_service"]


class AgentModelMixin:
    """Model config properties, per-session profile resolution, and hot reload."""

    # ============== Model config (single source of truth: `settings`) ==============
    # These proxy directly to the gateway's global `settings` singleton instead
    # of keeping a duplicate copy, so routes only ever need to write to one
    # place (settings.xxx) and every reader (here, routes/settings.py, etc.)
    # sees the same value with no risk of drift.

    @property
    def model_provider(self) -> str:
        return settings.model_provider

    @model_provider.setter
    def model_provider(self, value: str) -> None:
        settings.model_provider = value

    @property
    def model_name(self) -> str:
        return settings.model_name

    @model_name.setter
    def model_name(self, value: str) -> None:
        settings.model_name = value

    @property
    def model_base_url(self) -> str:
        return settings.model_base_url

    @property
    def model_api_key(self) -> str:
        return settings.model_api_key

    @property
    def model_wire_api(self) -> str:
        return settings.model_wire_api

    @property
    def model_reasoning(self) -> str:
        return settings.model_reasoning

    @property
    def model_reasoning_effort(self) -> str:
        return settings.model_reasoning_effort

    @property
    def max_tokens(self) -> int:
        return settings.max_tokens

    @property
    def temperature(self) -> Optional[float]:
        return settings.temperature

    @property
    def top_p(self) -> Optional[float]:
        return settings.top_p

    @property
    def context_window(self) -> int:
        return settings.context_window

    @property
    def auxiliary_model_provider(self) -> str:
        return settings.auxiliary_model_provider

    @property
    def auxiliary_model_name(self) -> str:
        return settings.auxiliary_model_name

    @property
    def auxiliary_base_url(self) -> str:
        return settings.auxiliary_base_url

    @property
    def auxiliary_api_key(self) -> str:
        return settings.auxiliary_api_key

    @property
    def auxiliary_wire_api(self) -> str:
        return settings.auxiliary_wire_api

    @property
    def auxiliary_reasoning(self) -> str:
        return settings.auxiliary_reasoning

    @property
    def auxiliary_reasoning_effort(self) -> str:
        return settings.auxiliary_reasoning_effort

    def _default_model_config(self) -> Dict[str, Any]:
        """The gateway default (``settings``): config.yaml's active profile, or
        the env vars when no profile is configured."""
        pkg = _pkg()
        active_name = pkg.get_active_profile_name()
        active = pkg.get_profile(active_name) if active_name else {}
        aux = active.get("auxiliary_model") if isinstance(active.get("auxiliary_model"), dict) else {}
        matches_active = (
            bool(active)
            and active.get("model_provider") == self.model_provider
            and active.get("model_name") == self.model_name
        )
        review = active.get("auto_review_model") if matches_active else None
        raw_fallbacks = active.get("fallback_models") if matches_active else None
        fallbacks: List[Dict[str, Any]] = []
        if isinstance(raw_fallbacks, list):
            for fb in raw_fallbacks:
                if isinstance(fb, dict) and fb.get("model_provider") and fb.get("model_name"):
                    fallbacks.append(dict(fb))
        max_api_retry = active.get("max_api_retry") if matches_active else None
        return {
            "profile": active_name,
            "model_provider": self.model_provider,
            "model_name": self.model_name,
            "base_url": self.model_base_url,
            "api_key": self.model_api_key,
            "wire_api": self.model_wire_api,
            "reasoning": self.model_reasoning,
            "reasoning_effort": self.model_reasoning_effort,
            "max_tokens": self.max_tokens,
            "supports_images": active.get("supports_images") if matches_active else None,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "context_window": self.context_window,
            "enable_cache_control": active.get("enable_cache_control") if matches_active else None,
            "cache_control_messages": active.get("cache_control_messages") if matches_active else None,
            "cache_control_session_header": (active.get("cache_control_session_header") or "") if matches_active else "",
            "extra_body": (dict(active["extra_body"]) if isinstance(active.get("extra_body"), dict) else None) if matches_active else None,
            "extra_headers": (dict(active["extra_headers"]) if isinstance(active.get("extra_headers"), dict) else None) if matches_active else None,
            "default_headers": (dict(active["default_headers"]) if isinstance(active.get("default_headers"), dict) else None) if matches_active else None,
            "fallback_models": fallbacks,
            "max_api_retry": int(max_api_retry) if max_api_retry is not None else 2,
            "auxiliary_model_provider": self.auxiliary_model_provider,
            "auxiliary_model_name": self.auxiliary_model_name,
            "auxiliary_base_url": self.auxiliary_base_url,
            "auxiliary_api_key": self.auxiliary_api_key,
            "auxiliary_wire_api": self.auxiliary_wire_api,
            "auxiliary_reasoning": self.auxiliary_reasoning,
            "auxiliary_reasoning_effort": self.auxiliary_reasoning_effort,
            "auxiliary_extra_body": (dict(aux["extra_body"]) if isinstance(aux.get("extra_body"), dict) else None) if matches_active else None,
            "auxiliary_extra_headers": (dict(aux["extra_headers"]) if isinstance(aux.get("extra_headers"), dict) else None) if matches_active else None,
            **_sibling_model_fields(
                review, "auto_review", self.model_provider, self.model_base_url, self.model_api_key,
            ),
        }

    def _session_profile(self, session_id: str, owner: Optional[str], picked: Optional[str]) -> tuple[str, str]:
        """``(profile, source)`` a session runs on; ``("", "default")`` is the
        gateway default.

        A session the user picked a model for keeps it (``<id>.meta.json``
        ``profile_name``, the same sidecar field the CLI resumes from). A
        session without a choice follows its project's default
        (``project.json`` ``active_profile``), then config.yaml's. A name that
        is no longer in config.yaml falls through to the next layer.
        """
        pkg = _pkg()
        profiles = pkg.get_profiles()
        if picked and picked in profiles:
            return picked, "session"
        project = pkg.get_project_profile(self.get_session_work_dir(session_id, owner))
        if project and project in profiles:
            return project, "project"
        return "", "default"

    def session_profile_name(self, session_id: str, owner: Optional[str] = None) -> str:
        picked = self.session_log_for(session_id, owner).get_profile_name()
        return self._session_profile(session_id, owner, picked)[0]

    def session_profile_source(self, session_id: str, owner: Optional[str] = None) -> str:
        picked = self.session_log_for(session_id, owner).get_profile_name()
        return self._session_profile(session_id, owner, picked)[1]

    def session_model_config(self, session_id: str, owner: Optional[str] = None) -> Dict[str, Any]:
        """The flat model config a session's agent is built from."""
        log = self.session_log_for(session_id, owner)
        picked, effort = log.model_selection()
        name, source = self._session_profile(session_id, owner, picked)
        profile = _pkg().get_profile(name) if name else {}
        if profile.get("model_provider") and profile.get("model_name"):
            role = log.get_profile_role() if source == "session" else None
            if role == "auxiliary":
                aux = profile.get("auxiliary_model")
                if not isinstance(aux, dict) or not aux.get("model_name"):
                    logger.warning(f"Session {session_id}: auxiliary_model missing on profile '{name}'; using main model.")
                    role = "main"
            cfg = _profile_model_config(name, profile, model_role=role or "main")
        else:
            cfg = self._default_model_config()
            profile = _pkg().get_profile(cfg["profile"]) if cfg["profile"] else {}
        options = reasoning_effort_options(profile, cfg)
        override = effort if source == "session" and picked == cfg["profile"] and effort in options else None
        cfg.update(profile_source=source, reasoning_effort_options=options, reasoning_effort_override=override)
        if override is not None:
            cfg[reasoning_effort_field(cfg)] = override
        return cfg

    async def set_session_profile(
        self, session_id: str, name: str, owner: Optional[str] = None, *, model_role: str = "",
    ) -> Dict[str, Any]:
        """Pin a session to a profile; other sessions keep theirs.

        A run in flight finishes on its current model; the session rebuilds on
        its next request.
        """
        self.session_log_for(session_id, owner).set_profile(
            name, "session", clear_effort=True, role=model_role or None,
        )
        self._invalidate_session_model(session_id, owner)
        return self.session_model_config(session_id, owner)

    def clear_session_profile(self, session_id: str, owner: Optional[str] = None) -> None:
        """Clear the session's pinned profile so it inherits project/global default."""
        self._pending_model_switches.pop(self._sk(session_id, owner), None)
        self.session_log_for(session_id, owner).clear_profile()
        self._invalidate_session_model(session_id, owner)

    async def set_session_reasoning_effort(
        self, session_id: str, profile: str, effort: Optional[str], owner: Optional[str] = None,
    ) -> None:
        cfg = self.session_model_config(session_id, owner)
        if cfg["profile"] != profile:
            raise LookupError("The session profile changed. Reopen the model menu and try again.")
        if effort is not None and effort not in cfg["reasoning_effort_options"]:
            raise ValueError("That reasoning effort is not declared by the session profile.")
        log = self.session_log_for(session_id, owner)
        if effort is None and log.get_reasoning_effort_override() is None:
            return
        log.set_profile_effort(profile, effort)
        self._invalidate_session_model(session_id, owner)

    def is_session_stale(self, session_id: str, owner: Optional[str] = None) -> bool:
        return self._sk(session_id, owner) in self._stale_agents

    def pending_model_switch(self, session_id: str, owner: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return ``{"from": ..., "to": ...}`` when a switch is queued for the next turn."""
        pending = self._pending_model_switches.get(self._sk(session_id, owner))
        if not pending:
            return None
        return {"from": dict(pending["from"]), "to": dict(pending["to"])}

    def record_pending_model_switch(
        self,
        session_id: str,
        *,
        owner: Optional[str] = None,
        from_ep: Dict[str, Any],
        to_ep: Dict[str, Any],
        prev_meta: Dict[str, Any],
        was_stale: bool,
    ) -> Optional[Dict[str, Any]]:
        """Queue a model switch made mid-run until the in-flight turn finishes.

        Consecutive mid-run switches coalesce against the original endpoint and
        meta snapshot; switching back to the original model clears the pending
        entry and avoids rebuilding the cached agent if nothing else marked it stale.
        """
        key = self._sk(session_id, owner)
        existing = self._pending_model_switches.get(key)
        origin_from = existing["from"] if existing else dict(from_ep)
        origin_meta = existing["prev_meta"] if existing else dict(prev_meta)
        origin_was_stale = bool(existing["was_stale"]) if existing else bool(was_stale)
        if origin_from == to_ep:
            self._pending_model_switches.pop(key, None)
            if not origin_was_stale:
                self._stale_agents.discard(key)
            return None
        entry = {
            "from": origin_from,
            "to": dict(to_ep),
            "prev_meta": origin_meta,
            "was_stale": origin_was_stale,
        }
        self._pending_model_switches[key] = entry
        return {"from": dict(entry["from"]), "to": dict(entry["to"])}

    def cancel_pending_model_switch(self, session_id: str, owner: Optional[str] = None) -> Dict[str, Any]:
        """Undo a queued mid-run model switch and restore the previous sidecar meta."""
        key = self._sk(session_id, owner)
        pending = self._pending_model_switches.pop(key, None)
        if not pending:
            raise LookupError("No pending model switch to undo.")
        log = self.session_log_for(session_id, owner)
        log.restore_profile_meta(pending["prev_meta"])
        if not pending["was_stale"]:
            self._stale_agents.discard(key)
        if not self.is_session_active(session_id, owner) and key not in self._agent_builds:
            self._cache.delete(key)
            self._schedule_drain_released_agents()
        return {"from": dict(pending["from"]), "to": dict(pending["to"])}

    def flush_pending_model_switch(self, session_id: str, owner: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Persist a queued mid-run model switch once the in-flight turn completes."""
        key = self._sk(session_id, owner)
        pending = self._pending_model_switches.pop(key, None)
        if not pending:
            return None
        sw_from = pending["from"]
        sw_to = pending["to"]
        if sw_from == sw_to:
            return None
        log = self.session_log_for(session_id, owner)
        if not log.has_transcript():
            return None
        log.append_model_switch(
            from_profile=str(sw_from.get("profile") or ""),
            from_provider=str(sw_from.get("provider") or ""),
            from_model=str(sw_from.get("model") or ""),
            from_effort=str(sw_from.get("effort") or "") or None,
            to_profile=str(sw_to.get("profile") or ""),
            to_provider=str(sw_to.get("provider") or ""),
            to_model=str(sw_to.get("model") or ""),
            to_effort=str(sw_to.get("effort") or "") or None,
        )
        return {"from": dict(sw_from), "to": dict(sw_to)}

    def _invalidate_session_model(self, session_id: str, owner: Optional[str]) -> None:
        key = self._sk(session_id, owner)
        lock = self._session_locks.get(key)
        if (lock is not None and lock.locked()) or key in self._agent_builds:
            self._stale_agents.add(key)
        else:
            self._cache.delete(key)
            self._schedule_drain_released_agents()

    def _session_provider(self, session_id: str, owner: Optional[str] = None) -> str:
        """Provider slug of the session's model, for the ``provider/model`` label."""
        return self.session_model_config(session_id, owner)["model_provider"]

    @staticmethod
    def _sibling_model(cfg: Dict[str, Any], prefix: str) -> Optional[Any]:
        """Build a sibling (auxiliary) model if a model name is configured."""
        return build_sibling_model(
            cfg,
            prefix,
            model_factory=_pkg().create_model,
            inherit_endpoint_when_same_provider=False,
            positional_provider_name=True,
            extra_kwargs={
                "max_tokens": cfg.get("max_tokens") or 0,
                "context_window": cfg.get("context_window") or 0,
                "thinking": settings.model_thinking,
            },
        )

    @staticmethod
    def _fallback_models(cfg: Dict[str, Any]) -> List[Any]:
        """Build fallback Model instances from resolved profile fallback entries."""
        return build_fallback_models(
            cfg,
            model_factory=_pkg().create_model,
            require_provider=True,
            coerce_dicts=True,
            positional_provider_name=True,
        )

    def _build_sibling_model(self, prefix: str) -> Optional[Any]:
        return self._sibling_model(self._default_model_config(), prefix)

    def side_task_model(self) -> Any:
        """The model for gateway side tasks (titles, commit messages, prompt
        polish): the auxiliary model when configured, else the main model."""
        aux = self._build_sibling_model("auxiliary")
        if aux is not None:
            return aux
        return _pkg().create_model(
            self.model_provider,
            self.model_name,
            base_url=self.model_base_url or None,
            api_key=self.model_api_key or None,
            wire_api=self.model_wire_api,
            reasoning=self.model_reasoning,
            reasoning_effort=self.model_reasoning_effort,
        )

    async def side_task(self, system: str, user: str) -> str:
        """One system+user call on :meth:`side_task_model`; the reply text."""
        from agentica.model.message import Message

        model = self.side_task_model()
        response = await model.response([
            Message(role="system", content=system),
            Message(role="user", content=user),
        ])
        return ((response.content if response else "") or "").strip()

    # ============== Hot reload ==============

    async def reload_profile(self, profile_name: Optional[str] = None) -> None:
        """Switch to a different config.yaml profile at runtime.

        Reloads main + auxiliary model config from the active profile (or
        ``profile_name`` if given), projects the profile's api_key/env into
        os.environ, then clears the agent cache so agents rebuild on next
        request with the new model.
        """
        if profile_name:
            set_active_profile(profile_name)
        profile = apply_global_config() or {}
        aux_profile = profile.get("auxiliary_model") or {}
        if not isinstance(aux_profile, dict):
            aux_profile = {}

        # apply_global_config uses setdefault semantics, so switching between
        # two profiles on the SAME provider would leave the old api_key in
        # place. Force-overwrite the provider env vars so the new profile's
        # key actually takes effect for SDK code paths that read the env.
        new_provider = profile.get("model_provider")
        new_api_key = profile.get("api_key")
        if new_provider and new_api_key:
            os.environ[provider_api_key_env(new_provider)] = new_api_key
        if aux_profile:
            aux_provider = aux_profile.get("model_provider")
            aux_key = aux_profile.get("api_key")
            if aux_provider and aux_key:
                os.environ[provider_api_key_env(aux_provider)] = aux_key

        async with self._init_lock:
            if profile.get("model_provider"):
                settings.model_provider = profile["model_provider"]
            if profile.get("model_name"):
                settings.model_name = profile["model_name"]
            settings.model_base_url = profile.get("base_url") or settings.model_base_url
            settings.model_api_key = profile.get("api_key") or settings.model_api_key
            settings.model_wire_api = profile.get("wire_api") or ""
            settings.model_reasoning = profile.get("reasoning") or ""
            settings.model_reasoning_effort = profile.get("reasoning_effort") or ""
            settings.max_tokens = int(profile.get("max_tokens") or 0)
            settings.temperature = profile.get("temperature")
            settings.top_p = profile.get("top_p")
            settings.context_window = resolve_context_window(profile) or 0
            settings.auxiliary_model_provider = aux_profile.get("model_provider") or ""
            settings.auxiliary_model_name = aux_profile.get("model_name") or ""
            settings.auxiliary_base_url = aux_profile.get("base_url") or ""
            settings.auxiliary_api_key = aux_profile.get("api_key") or ""
            settings.auxiliary_wire_api = aux_profile.get("wire_api") or ""
            settings.auxiliary_reasoning = aux_profile.get("reasoning") or ""
            settings.auxiliary_reasoning_effort = aux_profile.get("reasoning_effort") or ""
            self._initialized = False
            self._drop_cached_agents()
            logger.info(
                f"Profile reloaded: {profile_name or 'active'} -> "
                f"{self.model_provider}/{self.model_name}"
            )
