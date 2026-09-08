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
- Tape une question puis clique **Demander** (ou ⌘/Ctrl + Entrée). Le frontend envoie
  toujours la demande au superviseur (`agent: multi`) ; le superviseur choisit en
  interne le chemin financier, documentaire, graphique ou multi-hop. Il n'y a donc
  pas de sélection manuelle d'agent dans l'interface.
- La réponse s'affiche avec ses **sources**, le **temps de calcul** et les **outils utilisés**.
- Les exemples cliquables permettent de tester vite.
- Une demande de graphique sans type ni couleur affiche d'abord la série validée et
  le sélecteur de graphique. Une demande comme « graphique en aire vert » est routée
  directement vers `chart_tool` sans seconde question. Un suivi comme « fais-moi un
  graphique pour ces valeurs » réutilise le KPI et la période du tour précédent.
- Les cartes de sources ouvrent l'aperçu de la page citée, avec navigation, zoom,
  citation exacte et accès au PDF complet. Le clic sur la page ouvre le preview centré
  et zoomable ; les graphiques disposent aussi d'une lightbox.
- Une demande de rapport ouvre le `Report Planner`. La configuration Human-in-the-Loop
  permet de sélectionner les sections, les sources, l'Explainability et les graphiques.
  Le brouillon n'est rédigé qu'après validation, puis l'utilisateur peut demander des
  modifications avant l'export PDF final.

## Contrat de réponse graphique

Le backend peut retourner `chart_choice_needed`, `chart_series_labels`,
`chart_series_values`, `chart_type`, `chart_colors`, `chart_image_url` et `sources`.
Le tableau et les sources sont donc indépendants de l'image : la sélection du type et
des couleurs ne relance pas le retrieval lorsque la série est déjà disponible.

## Tests rapides

```text
Donne-moi le chiffre d'affaires de 2021 à 2025 et fais-moi un graphique.
Je veux un graphique en aire vert pour les valeurs précédentes.
Fais-moi un graphique du ROE des cinq dernières années en barres horizontales.
Compare le discours du management sur la croissance entre 2022 et 2025.
Génère un rapport PDF détaillé avec tableau KPI, commentaire financier et sources.
```

Pour chaque test, contrôler la période, le KPI, les unités, les sources, la page PDF,
le type de graphique sélectionné et le temps total affiché.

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
