#!/usr/bin/env bash
# Publish the game/ folder as a public GitHub Pages site.
#
#   scripts/deploy_github_pages.sh                 # asks before publishing; repo name "nines-a-crowd"
#   scripts/deploy_github_pages.sh my-repo-name
#   scripts/deploy_github_pages.sh --dry-run       # show what would happen, change nothing
#   scripts/deploy_github_pages.sh --yes           # no confirmation prompt
#
# Only the contents of game/ are published (never your data or analysis code).
# Re-run it after changing anything in game/ to update the live site.
# Needs the GitHub CLI (gh), logged in.  Any static host works instead: the
# game is plain files, so dragging the game/ folder onto https://app.netlify.com/drop
# is an equally good way to get a link.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="nines-a-crowd"
DRY=0
YES=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --yes) YES=1 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) REPO="$arg" ;;
  esac
done

ENDPOINT="$(sed -nE 's/^[[:space:]]*endpoint:[[:space:]]*"([^"]*)".*/\1/p' "$ROOT/game/config.js" | head -1)"
case "$ENDPOINT" in
  https://*) ;;
  *) echo "game/config.js still has endpoint \"$ENDPOINT\"." >&2
     echo "A published game with that setting would not save anyone's results." >&2
     echo "Run: python scripts/set_endpoint.py <your Apps Script URL>" >&2
     exit 1 ;;
esac

command -v gh >/dev/null || { echo "The GitHub CLI (gh) is not installed." >&2; exit 1; }
OWNER="$(gh api user -q .login)"
URL="https://${OWNER}.github.io/${REPO}/"

echo "This will publish the game publicly:"
echo "  repository : github.com/${OWNER}/${REPO} (public)"
echo "  site       : ${URL}"
echo "  results to : ${ENDPOINT}"
if [ "$DRY" -eq 1 ]; then
  echo "(dry run: nothing was changed)"
  exit 0
fi
if [ "$YES" -ne 1 ]; then
  read -r -p "Publish? [y/N] " answer
  case "$answer" in y|Y|yes) ;; *) echo "cancelled"; exit 1 ;; esac
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp -R "$ROOT/game/." "$TMP/"
touch "$TMP/.nojekyll"
cd "$TMP"
git init -q -b main
git add -A
git -c user.name="${GIT_AUTHOR_NAME:-$OWNER}" -c user.email="${GIT_AUTHOR_EMAIL:-$OWNER@users.noreply.github.com}" \
  commit -q -m "Publish game"

if gh repo view "${OWNER}/${REPO}" >/dev/null 2>&1; then
  git remote add origin "https://github.com/${OWNER}/${REPO}.git"
  git push -q --force origin main
else
  gh repo create "${REPO}" --public --source . --push >/dev/null
fi

if ! gh api "repos/${OWNER}/${REPO}/pages" >/dev/null 2>&1; then
  gh api -X POST "repos/${OWNER}/${REPO}/pages" -f "source[branch]=main" -f "source[path]=/" >/dev/null || {
    echo "Could not switch GitHub Pages on automatically." >&2
    echo "Do it by hand: github.com/${OWNER}/${REPO} > Settings > Pages > Branch: main, folder: / (root)." >&2
  }
fi

echo
echo "Published. The site can take a minute or two to appear:"
echo "  ${URL}"
echo "Open it once with ?debug=1 added to the address and play a round to confirm results arrive."
