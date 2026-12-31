#!/usr/bin/env python3
"""Low-noise public activity watcher for the NemoChonk collaboration.

Checks our public PR #1 (comments, reviews, commits), our repo's issues/PRs and
main commits, and the watched upstream repositories for new activity.  It keeps
a local JSON state file and prints a compact digest only when something new
appears.  Read-only network calls via authenticated `gh api`; no ring/GPU work.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

OWNER_REPO = "JordiPosthumus/spark-nemochonk"
PR_NUMBER = 1
WATCH_REPOS = [
    "JordiPosthumus/spark-nemochonk",
    "christopherowen/spark-ds41f",
    "getrefined/nemochonk-flash-4x-dgx-spark",
    "local-inference-lab/b12x",
]
STATE_DEFAULT = Path(__file__).resolve().parent / ".state.json"


def gh_api(path: str, *, paginate: bool = False) -> object:
    cmd = ["gh", "api", path]
    if paginate:
        cmd.append("--paginate")
    out = subprocess.check_output(cmd, text=True, timeout=60)
    return json.loads(out)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def short(text: str | None, limit: int = 160) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def get_commits(repo: str, branch: str) -> list[dict]:
    data = gh_api(f"repos/{repo}/commits?sha={branch}&per_page=10")
    return [
        {
            "sha": c["sha"],
            "title": short((c.get("commit") or {}).get("message", "").split("\n")[0]),
            "author": ((c.get("commit") or {}).get("author") or {}).get("name"),
            "date": ((c.get("commit") or {}).get("author") or {}).get("date"),
            "url": c.get("html_url"),
        }
        for c in data
    ]


def get_issues(repo: str) -> list[dict]:
    data = gh_api(f"repos/{repo}/issues?state=all&sort=updated&direction=desc&per_page=20")
    return [
        {
            "key": f"{repo}#{i['number']}",
            "number": i["number"],
            "title": short(i.get("title"), 140),
            "state": i.get("state"),
            "is_pr": "pull_request" in i,
            "updated_at": i.get("updated_at"),
            "created_at": i.get("created_at"),
            "author": (i.get("user") or {}).get("login"),
            "comments": i.get("comments"),
            "url": i.get("html_url"),
        }
        for i in data
    ]


def get_pr_activity(repo: str, number: int) -> dict:
    comments = gh_api(f"repos/{repo}/issues/{number}/comments?per_page=100")
    reviews = gh_api(f"repos/{repo}/pulls/{number}/reviews?per_page=100")
    commits = gh_api(f"repos/{repo}/pulls/{number}/commits?per_page=100")
    return {
        "comments": {
            str(c["id"]): {
                "author": (c.get("user") or {}).get("login"),
                "updated_at": c.get("updated_at"),
                "url": c.get("html_url"),
                "snippet": short(c.get("body"), 240),
            }
            for c in comments
        },
        "reviews": {
            str(r["id"]): {
                "author": (r.get("user") or {}).get("login"),
                "state": r.get("state"),
                "submitted_at": r.get("submitted_at"),
                "url": r.get("html_url"),
                "snippet": short(r.get("body"), 240),
            }
            for r in reviews
        },
        "commits": {
            c["sha"]: {
                "title": short((c.get("commit") or {}).get("message", "").split("\n")[0]),
                "author": ((c.get("commit") or {}).get("author") or {}).get("name"),
                "date": ((c.get("commit") or {}).get("author") or {}).get("date"),
                "url": c.get("html_url"),
            }
            for c in commits
        },
    }


def default_branch(repo: str) -> str:
    data = gh_api(f"repos/{repo}")
    return (data.get("default_branch") or "main")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, default=STATE_DEFAULT)
    ap.add_argument("--force-baseline", action="store_true")
    args = ap.parse_args()

    old: dict | None = None
    if args.state.exists() and not args.force_baseline:
        old = json.loads(args.state.read_text(encoding="utf-8"))

    repos: dict[str, dict] = {}
    for repo in WATCH_REPOS:
        branch = default_branch(repo)
        repos[repo] = {
            "branch": branch,
            "commits": get_commits(repo, branch),
            "issues": get_issues(repo),
        }

    pr = get_pr_activity(OWNER_REPO, PR_NUMBER)

    digest: list[str] = []
    if old is None:
        print(
            f"UPSTREAM_WATCH initialized at {now_iso()}: targets={', '.join(WATCH_REPOS)} pr={OWNER_REPO}#{PR_NUMBER}",
            flush=True,
        )
    else:
        old_repos = old.get("repos", {})
        for repo, cur in repos.items():
            prev = old_repos.get(repo, {})
            prev_commits = {c["sha"] for c in prev.get("commits", [])}
            prev_issues = {
                i["key"]: i.get("updated_at") for i in prev.get("issues", [])
            }
            for c in cur["commits"]:
                if c["sha"] not in prev_commits:
                    digest.append(
                        f"NEW COMMIT {repo} {c['sha'][:9]} {c['title']} ({c['author']}, {c['date']}) {c['url']}"
                    )
            for i in cur["issues"]:
                if i["key"] not in prev_issues:
                    kind = "PR" if i["is_pr"] else "ISSUE"
                    digest.append(
                        f"NEW {kind} {i['key']} [{i['state']}] {i['title']} by {i['author']} {i['url']}"
                    )
                elif i.get("updated_at") != prev_issues[i["key"]]:
                    kind = "PR" if i["is_pr"] else "ISSUE"
                    digest.append(
                        f"UPDATED {kind} {i['key']} [{i['state']}] {i['title']} comments={i['comments']} updated={i['updated_at']} {i['url']}"
                    )

        old_pr = old.get("pr", {})
        for kind in ("comments", "reviews", "commits"):
            prev_items = old_pr.get(kind, {})
            for key, item in pr.get(kind, {}).items():
                if key not in prev_items:
                    if kind == "comments":
                        who = item.get("author")
                        digest.append(
                            f"NEW PR COMMENT #{PR_NUMBER} by {who}: {item.get('snippet')} {item.get('url')}"
                        )
                    elif kind == "reviews":
                        digest.append(
                            f"NEW PR REVIEW #{PR_NUMBER} by {item.get('author')} state={item.get('state')}: {item.get('snippet')} {item.get('url')}"
                        )
                    else:
                        digest.append(
                            f"NEW PR COMMIT #{PR_NUMBER} {key[:9]} {item.get('title')} ({item.get('author')}) {item.get('url')}"
                        )
                elif kind == "comments" and item.get("updated_at") != prev_items[key].get("updated_at"):
                    digest.append(
                        f"EDITED PR COMMENT #{PR_NUMBER} by {item.get('author')}: {item.get('snippet')} {item.get('url')}"
                    )

    state = {
        "schema": 1,
        "updated_at": now_iso(),
        "owner_repo": OWNER_REPO,
        "pr_number": PR_NUMBER,
        "repos": repos,
        "pr": pr,
    }
    args.state.parent.mkdir(parents=True, exist_ok=True)
    args.state.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    if old is not None:
        if digest:
            print(f"UPSTREAM_WATCH new_activity={len(digest)} at {now_iso()}")
            for line in digest:
                print(line)
        else:
            print(f"UPSTREAM_WATCH no_change at {now_iso()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
