#!/usr/bin/env bash
# Publica los apuntes (notes/) en GitHub Pages.
#
#   bash notes/publish.sh
#
# Renderiza con Quarto y sube el resultado a la rama gh-pages del remoto
# `github` (el espejo público del repositorio). No publica si el árbol tiene
# cambios sin commitear, para que lo publicado corresponda siempre a un commit.
#
# Variables opcionales:
#   QUARTO_BIN=quarto   ruta al ejecutable de Quarto
#   REMOTE=github       remoto del espejo
#   BRANCH=gh-pages     rama de publicación

set -euo pipefail

repo_root=$(git rev-parse --show-toplevel)
notes_dir="$repo_root/notes"
quarto_bin=${QUARTO_BIN:-quarto}
remote=${REMOTE:-github}
branch=${BRANCH:-gh-pages}
site_url=${SITE_URL:-https://kingjorjai.github.io/ehu-aic/}

if ! command -v "$quarto_bin" >/dev/null 2>&1; then
  echo "error: no encuentro Quarto (probado '$quarto_bin')." >&2
  echo "       instálalo o pasa QUARTO_BIN=/ruta/a/quarto" >&2
  exit 1
fi

if [ -n "$(git -C "$repo_root" status --porcelain)" ]; then
  echo "error: hay cambios sin commitear en $repo_root." >&2
  echo "       commitea primero: lo que se publica debe ser un commit." >&2
  exit 1
fi

if ! git -C "$repo_root" remote get-url "$remote" >/dev/null 2>&1; then
  echo "error: el remoto '$remote' no existe." >&2
  echo "       git remote add $remote https://github.com/KingJorjai/ehu-aic.git" >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

site="$tmp/site"
echo "Renderizando $notes_dir ..."
"$quarto_bin" render "$notes_dir" --output-dir "$site" >/dev/null

# GitHub Pages no debe procesar el sitio con Jekyll.
touch "$site/.nojekyll"

worktree="$tmp/checkout"
git -C "$repo_root" fetch --quiet "$remote" "$branch"
git -C "$repo_root" worktree add --quiet --detach "$worktree" FETCH_HEAD

rsync -a --delete --exclude '.git' "$site"/ "$worktree"/

git -C "$worktree" add -A
if git -C "$worktree" diff --cached --quiet; then
  echo "El sitio renderizado no ha cambiado; nada que publicar."
else
  git -C "$worktree" commit --quiet -m "Publish notes site"
  git -C "$worktree" push --quiet "$remote" "HEAD:$branch"
  echo "Publicado en $site_url"
fi

git -C "$repo_root" worktree remove --force "$worktree"
