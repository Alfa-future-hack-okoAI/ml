# Патчи для репозиториев, куда у ветки нет прав на запись

Ветка `claude/entry-flow` в Account-Service, Business-Impact-Service и Insight-Service не запушена: у аккаунта
только чтение. Коммиты лежат здесь патчами от `main-final`. Применить:

```bash
cd Business-Impact-Service
git checkout -b claude/entry-flow origin/main-final
git am ../ml/docs/patches/Business-Impact-Service/*.patch
```

Что в патчах — в [../ENTRY_FLOW.md](../ENTRY_FLOW.md), раздел «Как устроено».
