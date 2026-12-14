"""History blueprint for browsing, filtering, searching, and deleting analyses."""

from __future__ import annotations

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for

from moodlens.services.records import (
    VALID_LABELS,
    delete_sentiment_record,
    query_sentiment_records,
)

history_bp = Blueprint("history", __name__, url_prefix="/history")


@history_bp.get("/")
def index():
    """Render paginated sentiment analysis history with optional label and text search."""
    page = request.args.get("page", default=1, type=int) or 1
    label = request.args.get("label")
    search = request.args.get("q")
    per_page = current_app.config.get("HISTORY_PER_PAGE", 10)

    pagination, active_label, search_query = query_sentiment_records(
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
def delete_record(record_id: int):
    """Delete a saved sentiment record and return to the filtered history view."""
    delete_sentiment_record(record_id)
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
