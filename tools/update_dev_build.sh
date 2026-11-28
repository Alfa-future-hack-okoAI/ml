#!/usr/bin/env bash
# Обновить сборку dev.alfahack-okoai.ru: собрать product/frontend (текущая ветка _team/product) и открыть PR в Deployment
# с новыми файлами runtime/final/dev-site. Слить PR — выкладка на весь стенд (меняется runtime → перезапуск сервисов).
#
# Запуск из корня ml:  bash tools/update_dev_build.sh "что изменилось" [--merge]
# Требует: npm, gh с правом push в Deployment. Без --merge только открывает PR; с --merge ждёт проверки,
# сливает и ждёт, пока выкладки main-final закончатся (около 3–4 минут: перезапуск стенда).
set -euo pipefail
note="${1:?опишите изменение одной строкой}"
root="$(cd "$(dirname "$0")/.." && pwd)"
fe="$root/_team/product/frontend"
dep="$root/_team/Deployment"

sha="$(git -C "$fe" rev-parse --short HEAD)"
branch="$(git -C "$fe" rev-parse --abbrev-ref HEAD)"
(cd "$fe" && npm run build >/dev/null)

git -C "$dep" fetch -q origin
git -C "$dep" checkout -q -B "claude/dev-build-$sha" origin/main-final
rm -rf "$dep/runtime/final/dev-site"
mkdir -p "$dep/runtime/final/dev-site"
cp -r "$fe/dist/." "$dep/runtime/final/dev-site/"
sed -i -E "s|(# Сборка product, ветка )[^,]+, [0-9a-f]+:|\1$branch, $sha:|" "$dep/runtime/final/Caddyfile"
git -C "$dep" add -A runtime/final
git -C "$dep" commit -qm "DEV: сборка product $branch $sha — $note"
git -C "$dep" push -q -u origin "claude/dev-build-$sha"
pr="$(gh pr create -R Alfa-future-hack-okoAI/Deployment --base main-final --head "claude/dev-build-$sha" \
  --title "DEV: $note" --body "Сборка product \`$branch\` $sha в runtime/final/dev-site. $note" < /dev/null)"
echo "$pr"
[[ "${2:-}" == "--merge" ]] || exit 0
R=Alfa-future-hack-okoAI/Deployment
sleep 10
gh pr checks "$pr" --watch < /dev/null > /dev/null
gh pr merge "$pr" --merge < /dev/null
sleep 20
until [[ -z "$(gh run list -R $R -b main-final -L 5 --json status -q '.[]|select(.status!="completed")|.status' < /dev/null)" ]]; do sleep 15; done
gh run list -R $R -b main-final -L 1 < /dev/null
