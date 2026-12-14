# Alertes FIBO2.0 (Step Index)

Petit serveur d'alertes lancé par GitHub Actions toutes les 5 minutes (au mieux).
Il lit les prix publics du Step Index chez Deriv, repère la tendance H4,
la Golden Area de Fibonacci active et les signaux d'entrée M15, puis envoie
un message Telegram.

**Il ne passe aucun ordre.** Outil d'étude personnel, pas un conseil d'investissement.

- `serveur/surveiller.py` : analyse et messages
- `serveur/deriv.py` : lecture des prix (API publique, lecture seule)
- `python/fibo/` : calculs (ZigZag, tendance, Fibonacci, signaux)
- `.github/workflows/alertes.yml` : lancement automatique

Secrets à renseigner dans le dépôt : `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`.
