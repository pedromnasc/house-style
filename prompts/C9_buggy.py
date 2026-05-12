"""C9 debugging fixture: repeated sessions overwrite instead of accumulate."""
from __future__ import annotations


def top_active_users(sessions: list[dict], limit: int) -> list[str]:
    """Return user IDs with the highest total paid session minutes."""
    totals: dict[str, int] = {}

    for session in sessions:
        if session.get("status", "paid") != "paid":
            continue

        user_id = session["user_id"]
        started_at = int(session["started_at"])
        ended_at = int(session["ended_at"])
        minutes = ended_at - started_at

        if minutes <= 0:
            continue

        totals[user_id] = minutes

    ranked = sorted(
        totals.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [user_id for user_id, _minutes in ranked[:limit]]


if __name__ == "__main__":
    sample = [
        {"user_id": "amy", "started_at": 0, "ended_at": 30},
        {"user_id": "bo", "started_at": 0, "ended_at": 40},
        {"user_id": "amy", "started_at": 45, "ended_at": 60},
    ]
    print(top_active_users(sample, 2))
