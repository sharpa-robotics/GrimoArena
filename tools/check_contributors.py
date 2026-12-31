# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# %%

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_PATH = str(REPO_ROOT)
CONTRIBUTORS_FILE_PATH = REPO_ROOT / "CONTRIBUTORS.md"


def collect_contributor_entries(repo_path: str = REPO_PATH) -> dict[str, str]:
    """Return the author name of each contributor identifier (email or GitHub username) in the history of HEAD.

    - If a contributor has a GitHub noreply email, we extract the username from it and
      use that as their identifier.
    - Otherwise we fall back to the email address itself.
    """
    result = subprocess.run(
        ["git", "shortlog", "-sne", "HEAD"],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=True,
    )

    contributors: dict[str, str] = {}

    for line in result.stdout.splitlines():
        m = re.search(r"\s*\d+\s+(.*)\s+<(.+)>", line)
        if not m:
            continue
        name, email = m.groups()

        username: str | None = None
        # Extract GitHub username from noreply addresses like:
        #   username@users.noreply.github.com
        #   123456+username@users.noreply.github.com
        if email.endswith("@users.noreply.github.com"):
            local_part = email.split("@", 1)[0]
            # Strip any numeric prefix before '+' that GitHub may add
            if "+" in local_part:
                _, username = local_part.split("+", 1)
            else:
                username = local_part

        contributors[username or email] = name

    return contributors


def contributors_in_contributors_file(contributors_file_path: str, contributors: dict[str, str]) -> bool:
    """Check that CONTRIBUTORS.md names every contributor by author name, GitHub username or email."""
    with open(contributors_file_path) as f:
        contributors_file_content = f.read()

    missing_entries = sorted(
        entry
        for entry, name in contributors.items()
        if entry not in contributors_file_content and name not in contributors_file_content
    )

    if not missing_entries:
        print("All contributor entries are present in CONTRIBUTORS.md.")
        return True

    print("The following contributor entries are missing from CONTRIBUTORS.md:")
    for entry in missing_entries:
        is_email = "@" in entry
        if is_email:
            print(f"{contributors[entry]}, email: {entry}")
        else:
            print(f"{contributors[entry]}, username: @{entry}")

    return False


def main() -> None:
    contributors = collect_contributor_entries()
    print("Contributors:")
    for entry in contributors:
        is_email = "@" in entry
        if is_email:
            print(f"\temail: {entry}")
        else:
            print(f"\tusername: @{entry}")
    result = contributors_in_contributors_file(CONTRIBUTORS_FILE_PATH, contributors)
    if not result:
        raise SystemExit(1)
    raise SystemExit(0)


if __name__ == "__main__":
    main()
