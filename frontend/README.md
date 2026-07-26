# Frontend HPS — Test des agents (React + Vite)

Interface web pour interroger l'analyste financier IA et voir les réponses en direct
(réponse sourcée, temps de calcul, outils mobilisés).

## Architecture
- **React + Vite** (ce dossier) sur le port **5174**.
- Appelle l'**API Django** (`/api/ask`) via un **proxy Vite** → pas de CORS.
- Le backend (agents, RAG) reste dans `../backend`.

```
Navigateur ──▶ Vite (5174)  ──proxy /api──▶  Django (8000) /api/ask ──▶ agents
```

## Lancer (2 terminaux)

**Terminal 1 — backend (API) :**
```bash
cd backend && source venv/bin/activate
python manage.py runserver 127.0.0.1:8000
```

**Terminal 2 — frontend :**
```bash
cd frontend
npm install      # la 1re fois seulement
npm run dev
```

Puis ouvrir **http://127.0.0.1:5174/**

## Utilisation
- Tape une question, choisis l'agent (Multi-agent / Financier / Unique), clique **Demander**
  (ou ⌘/Ctrl + Entrée).
- La réponse s'affiche avec ses **sources**, le **temps de calcul** et les **outils utilisés**.
- Les exemples cliquables permettent de tester vite.

## Structure
```
frontend/
├── index.html          # point d'entrée
├── vite.config.js      # port 5174 + proxy /api -> Django
└── src/
    ├── main.jsx        # bootstrap React
    ├── App.jsx         # l'interface
    ├── App.css         # styles (thème HPS)
    └── api.js          # appel à /api/ask
```
