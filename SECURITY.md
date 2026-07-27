# Security and data policy

- Do not commit API keys, tokens, model credentials, user logs, or private mobile data.
- Keep model weights, WebShop archives, search indexes, checkpoints, and training logs outside Git.
- Configure secrets through environment variables or a local `.env` file; `.env*` is ignored except for an optional `.env.example`.
- Before publishing experiment artifacts, check them for personal data and proprietary prompts.
- A production mobile Agent must require explicit confirmation before payments, messages, permission changes, or other irreversible actions.
