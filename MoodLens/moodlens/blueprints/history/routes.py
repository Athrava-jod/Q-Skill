"""History blueprint for browsing, filtering, searching, and deleting user analyses."""

from __future__ import annotations

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from moodlens.services.records import (
    VALID_LABELS,
    delete_sentiment_record,
    query_sentiment_records,
)

history_bp = Blueprint("history", __name__, url_prefix="/history")


@history_bp.get("/")
@login_required
def index():
    """Render paginated sentiment analysis history scoped to ``current_user``."""
    page = request.args.get("page", default=1, type=int) or 1
    label = request.args.get("label")
    search = request.args.get("q")
    per_page = current_app.config.get("HISTORY_PER_PAGE", 10)

    pagination, active_label, search_query = query_sentiment_records(
        user_id=current_user.id,
        label=label,
        search=search,
        page=page,
        per_page=per_page,
    )

    return render_template(
        "history/index.html",
        pagination=pagination,
        records=pagination.items,
        active_label=active_label,
        search_query=search_query,
        valid_labels=VALID_LABELS,
    )


@history_bp.post("/<int:record_id>/delete")
@login_required
def delete_record(record_id: int):
    """Delete a sentiment record owned by ``current_user``."""
    delete_sentiment_record(record_id, user_id=current_user.id)
    flash("Analysis record deleted.", "success")

    redirect_params: dict[str, str | int] = {}
    if label := request.form.get("label"):
        redirect_params["label"] = label
    if search := request.form.get("q"):
        redirect_params["q"] = search
    if page := request.form.get("page", type=int):
        if page > 1:
            redirect_params["page"] = page

    return redirect(url_for("history.index", **redirect_params))
