#!/bin/sh
# Publish the site/ folder to GitHub Pages (the gh-pages branch).
# Run from this folder after committing your changes on main:
#   sh publish-site.sh
# It stamps a new version into site/index.html (so browsers fetch fresh files),
# commits that stamp, pushes main, then updates gh-pages from site/.
set -e
cd "$(dirname "$0")"
if [ -n "$(git status --porcelain)" ]; then
  echo "You have uncommitted changes. Commit them first (git add -A && git commit -m '...')."
  exit 1
fi
v=$(date +%Y%m%d%H%M)
sed -i '' -E "s/\?v=[0-9a-z]+\"/?v=$v\"/g; s/SITE_VERSION = \"[0-9a-z]+\"/SITE_VERSION = \"$v\"/" site/index.html
# version.json lets an open or cached page see that a newer version is out (check in index.html).
printf '{"v": "%s"}\n' "$v" > site/version.json
git add site/index.html site/version.json
git commit -q -m "Publish site version $v" || true
git push origin main
rev=$(git subtree split --prefix site main)
git push --force origin "$rev:refs/heads/gh-pages"
echo "Published version $v. The site updates in about a minute:"
# the site address comes from the repository name, not from the folder (a worktree can have any name)
echo "  https://sabit-ekin.github.io/$(basename "$(git remote get-url origin)" .git)/"
