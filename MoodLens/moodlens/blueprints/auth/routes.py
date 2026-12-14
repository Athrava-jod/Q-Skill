"""Authentication blueprint implementing register, login, and logout."""

from __future__ import annotations

from urllib.parse import urlparse

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from sqlalchemy import func, or_, select

from moodlens.extensions import db
from moodlens.models import User

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


def _is_safe_redirect_url(target: str | None) -> bool:
    """Return True only for relative local redirect paths."""
    if not target:
        return False
    parsed = urlparse(target)
    return not parsed.scheme and not parsed.netloc and target.startswith("/") and not target.startswith("//")


def _post_auth_redirect(default_endpoint: str = "history.index"):
    """Redirect to a validated ``next`` target or a safe fallback endpoint."""
    next_url = request.form.get("next") or request.args.get("next")
    if _is_safe_redirect_url(next_url):
        return redirect(next_url)
    return redirect(url_for(default_endpoint))


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Register a new user account with a hashed password."""
    if current_user.is_authenticated:
        return redirect(url_for("main.index"))

    username = ""
    email = ""
    error: str | None = None

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password")

        if len(username) < 3 or len(username) > 80:
            error = "Username must be between 3 and 80 characters."
        elif "@" not in email or "." not in email.split("@", 1)[-1]:
            error = "Please provide a valid email address."
        elif len(password) < 6:
            error = "Password must be at least 6 characters long."
        elif confirm_password is not None and password != confirm_password:
            error = "Passwords do not match."
        else:
            existing = db.session.scalar(
                select(User).where(
                    or_(
                        func.lower(User.username) == username.lower(),
                        func.lower(User.email) == email,
                    )
                )
            )
            if existing is not None:
                error = "An account with that username or email already exists."
            else:
                user = User(username=username, email=email)
                user.set_password(password)
                db.session.add(user)
                db.session.commit()
                login_user(user)
                flash(f"Welcome, {user.username}! Your account has been created.", "success")
                return _post_auth_redirect("history.index")

        return render_template(
            "auth/register.html",
            username=username,
            email=email,
            error=error,
            next_url=request.form.get("next", ""),
        ), 400

    return render_template(
        "auth/register.html",
        username=username,
        email=email,
        error=error,
        next_url=request.args.get("next", ""),
    )


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing user by username or email."""
    if current_user.is_authenticated:
        return redirect(url_for("main.index"))

    identifier = ""
    error: str | None = None

    if request.method == "POST":
        identifier = (
            request.form.get("identifier")
            or request.form.get("username")
            or request.form.get("email")
            or ""
        ).strip()
        password = request.form.get("password") or ""
        remember = bool(request.form.get("remember"))

        user = None
        if identifier:
            lowered = identifier.lower()
            user = db.session.scalar(
                select(User).where(
                    or_(
                        func.lower(User.username) == lowered,
                        func.lower(User.email) == lowered,
                    )
                )
            )

        if user is None or not user.check_password(password):
            error = "Invalid username/email or password."
            return render_template(
                "auth/login.html",
                identifier=identifier,
                error=error,
                next_url=request.form.get("next", ""),
            ), 401

        login_user(user, remember=remember)
        flash(f"Signed in as {user.username}.", "success")
        return _post_auth_redirect("history.index")

    return render_template(
        "auth/login.html",
        identifier=identifier,
        error=error,
        next_url=request.args.get("next", ""),
    )


@auth_bp.post("/logout")
@login_required
def logout():
    """Sign out the currently authenticated user."""
    logout_user()
    flash("You have been signed out.", "success")
    return redirect(url_for("main.index"))
