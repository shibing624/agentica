# -*- coding: utf-8 -*-
"""Single-owner gateway authentication: status, login, logout, and password change."""
from fastapi import APIRouter, HTTPException, Request, Response

from .. import accounts, auth

router = APIRouter(prefix="/api/auth")


@router.get("/status")
async def auth_status(request: Request):
    enabled = auth.auth_enabled()
    session = accounts.store().read_session(request.cookies.get(auth.SESSION_COOKIE)) if enabled else None
    # Open mode's identity is assigned by the middleware, not a browser cookie.
    principal = None if enabled else request.state.principal
    default_id = accounts.default_account_id()
    user_id = principal.user_id if principal else default_id if session else None
    account = accounts.store().get_account(user_id) if user_id else None
    return {
        "auth_enabled": enabled,
        "password_set": accounts.store().has_password(),
        "authenticated": not enabled or session is not None,
        "user_id": user_id,
        "via": session.via if session else None,
        "default_account_id": default_id,
        # The login page says so, and the settings block nags. Not a secret: a
        # gateway that still has its generated password says as much to anybody
        # who can reach the login page, which is the population that should be
        # told to change it.
        "password_is_initial": account.password_is_initial if account
        else accounts.store().password_is_initial(),
        "min_password_length": accounts.MIN_PASSWORD_LENGTH,
    }


@router.post("/login")
async def login(request: Request, response: Response):
    body = await request.json()
    user_id = accounts.default_account_id()
    raw = str(body.get("username") or "").strip().lower()
    if raw and raw != user_id:
        raise HTTPException(status_code=401, detail="Incorrect password")
    password = str(body.get("password") or "")
    if not password:
        raise HTTPException(status_code=400, detail="Password is required")
    if not accounts.store().has_password():
        raise HTTPException(
            status_code=409,
            detail="No password is set on this gateway. Run "
                   "`agentica-gateway --set-password` on the machine running it.",
        )
    try:
        ok = accounts.store().check_password(user_id, password)
    except accounts.LoginThrottled as e:
        # 429 with the wait, so the page can say how long rather than looking
        # broken. Same answer for a wrong id as for a wrong password.
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed attempts. Try again in {e.retry_after:.0f}s.",
            headers={"Retry-After": str(int(e.retry_after) + 1)},
        )
    if not ok:
        raise HTTPException(status_code=401, detail="Incorrect password")

    auth.set_session_cookie(response, accounts.store().open_session(user_id, "password"))
    return {"status": "ok", "user_id": user_id}


@router.post("/redeem")
async def redeem_machine_token(request: Request, response: Response):
    """Exchange a machine-token header for an HttpOnly session cookie.

    Used by the desktop shell so it can sign its window in before navigating
    without putting a long-lived token into any URL query string.
    """
    principal: auth.Principal = request.state.principal
    if auth.auth_enabled() and principal.kind != "token":
        raise HTTPException(
            status_code=403,
            detail="A machine token header is required to redeem a session.",
        )
    if auth.auth_enabled():
        auth.set_session_cookie(
            response, accounts.store().open_session(principal.user_id, "token"),
        )
    return {"status": "ok", "user_id": principal.user_id}


@router.post("/logout")
async def logout(request: Request, response: Response):
    accounts.store().close_session(request.cookies.get(auth.SESSION_COOKIE))
    auth.clear_session_cookie(response)
    return {"status": "ok"}


@router.post("/password")
async def set_password(request: Request, response: Response):
    """Set or change your own password.

    The old password is required — except for a session that got in with the
    machine token (the printed URL, or the desktop shell). That holder already
    proved they can read a 0600 file on this machine, and on a gateway that
    never had a password there is no old one to type. This is the same
    reasoning as the "desktop session may set a password" allowance, applied to
    the one credential that outranks the password.
    """
    body = await request.json()
    new = str(body.get("password") or "")
    old = str(body.get("old_password") or "")
    principal: auth.Principal = request.state.principal
    user_id = principal.user_id

    session = accounts.store().read_session(request.cookies.get(auth.SESSION_COOKIE))
    privileged = principal.kind != "session" or (
        session is not None and session.via in ("token", "desktop")
    )

    if accounts.store().has_password(user_id) and not privileged:
        if not old or not accounts.store().check_password(user_id, old):
            raise HTTPException(status_code=400, detail="Current password is incorrect")

    try:
        accounts.store().set_password(user_id, new)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # set_password signs this account's browsers out, including this one — so
    # hand this one a fresh session instead of logging the user out of the page
    # they just used to set it.
    auth.set_session_cookie(response, accounts.store().open_session(user_id, "password"))
    return {"status": "ok", "user_id": user_id}
