# HPS Finance Studio - AI Financial Analyst

Assistant d'analyse financière fondé sur un RAG agentique appliqué aux rapports
financiers de HPS (Hightech Payment Systems). Le projet collecte les publications,
préserve les tableaux, indexe les passages, extrait des KPI vérifiables, répond avec
des sources consultables et orchestre plusieurs chemins d'analyse selon la question.

Le corpus chargé couvre des documents publiés entre 2007 et 2026. Les séries annuelles
fiables couvrent au maximum 2007-2025, selon le KPI. Les données et calculs viennent de
composants contrôlés ; le LLM planifie, choisit des outils et synthétise les preuves.

> Projet de stage : concevoir, réaliser et évaluer un analyste financier intelligent
> utilisant le RAG, des outils déterministes et une orchestration agentique.

## Sommaire

1. [Fonctionnalités](#1-fonctionnalités)
2. [Architecture actuelle](#2-architecture-actuelle)
3. [Arborescence](#3-arborescence)
4. [Stack et modèles](#4-stack-et-modèles)
5. [Données et stockage](#5-données-et-stockage)
6. [Pipelines documentaires et KPI](#6-pipelines-documentaires-et-kpi)
7. [Retrieval RAG](#7-retrieval-rag)
8. [Agents, routage et multi-hop](#8-agents-routage-et-multi-hop)
9. [Outils financiers et graphiques](#9-outils-financiers-et-graphiques)
10. [Frontend et API](#10-frontend-et-api)
11. [Ollama distant avec Tailscale](#11-ollama-distant-avec-tailscale)
12. [Installation et démarrage](#12-installation-et-démarrage)
13. [Commandes](#13-commandes)
14. [Évaluation et couverture](#14-évaluation-et-couverture)
15. [Tests manuels recommandés](#15-tests-manuels-recommandés)
16. [Limites connues](#16-limites-connues)
17. [Décisions et corrections importantes](#17-décisions-et-corrections-importantes)
18. [Roadmap](#18-roadmap)

## 1. Fonctionnalités

- Scraping des rapports du site officiel HPS avec déduplication SHA-256.
- Parsing Docling avec conservation des tableaux en Markdown structuré.
- OCR de secours pour les PDF difficiles.
- Indexation dense et sparse dans Qdrant.
- Recherche hybride, filtres, query fusion, reranking et MMR.
- Extraction structurée des KPI avec validation Pydantic.
- Extraction visuelle ciblée de pages PDF avec Qwen2.5-VL.
- Nettoyage réversible avec `reliable` et `quality_note`.
- Calcul déterministe de ratios, variations, CAGR, fonds de roulement et dette nette.
- Données boursières HPS horodatées depuis `stockanalysis.com`.
- Réponses rapides sans LLM quand la base structurée suffit.
- Agents financier et documentaire spécialisés.
- Gateway LLM hybride : GPT-4o-mini pour le raisonnement avec fallback Qwen/Ollama.
- Workflow multi-hop avec recherches indépendantes parallèles.
- Evidence Builder déterministe : normalisation, déduplication métier, périmètres et conflits.
- Evidence Verifier : couverture, provenance, conflits et retry ciblé borné.
- Comparative Analysis Engine : écarts N/N-1, tendances, CAGR, comparaisons inter-rapports et recherche ciblée des facteurs.
- Financial Commentary Engine : commentaire professionnel strictement limité aux preuves validées.
- Executive Summary Engine : synthèse décisionnelle des résultats déjà validés.
- Financial Report Generator : brouillon de rapport, révision conversationnelle et export PDF.
- Narrative Consistency Engine : comparaison de l'évolution du discours du management entre rapports.
- Management Claim Verification Engine : confrontation des affirmations de la direction aux KPI et aux preuves.
- Outlook Verification Engine : comparaison des perspectives annoncées avec les résultats publiés ensuite.
- Graphiques : barres, barres horizontales, courbe, camembert et aire.
- Conversations persistées, appels d'outils et sources auditables.
- Interface React avec Accueil, Chat, Documents, thèmes et aperçu PDF.

## 2. Architecture actuelle

```text
Site officiel HPS                         stockanalysis.com
       |                                        |
       v                                        v
 scrape_reports.py                     scrape_market_data.py
       |                                        |
       v                                        v
PDF + catalogue PostgreSQL                 MarketData horodaté
       |
       v
ingest_v2.py + Docling
       |
       +-----------------------+
       |                       |
       v                       v
Qdrant report_chunks_v2       FinancialMetric PostgreSQL
dense bge-m3                  extraction texte / vision
sparse BM25                   nettoyage / ratios calculés
       |                       |
       +-----------+-----------+
                   v
         API Django /api/ask
                   |
      +------------+------------------------------+
      |            |             |                |
      v            v             v                v
 fast KPI      fast market   fast chart       SmartRouter
 0 LLM          0 LLM         0 LLM              |
                                      +------------+-------------+
                                      |            |             |
                                      v            v             v
                                Financial      Document      Multi-hop
                                  Agent          Agent       planifié
                                      |            |             v
                                      |            |      Evidence Builder
                                      |            |       faits + conflits
                                      |            |             v
                                      |            |      Evidence Verifier
                                      |            |             v
                                      |            | Comparative Analysis
                                      |            |             v
                                      |            |  Financial Commentary
                                      |            |             v
                                      |            |  Executive Summary / Report
                                      +------------+-------------+
                                                   v
                                  GPT-4o-mini / fallback Qwen
                                       réponse + sources + audit
                                                   |
                                                   v
                                      React + aperçu PDF cliquable
```

Principes :

- PostgreSQL contient les données structurées et l'audit.
- Qdrant contient les passages et leurs vecteurs.
- Les calculs financiers restent déterministes.
- Le LLM n'est jamais la source d'un chiffre financier.
- Une valeur absente reste absente, sans approximation.
- Une preuve conserve document, année, page, citation et statut vérifié.

### État et mémoire

Il n'existe pas encore de `StateGraph` global partagé avec checkpointer. Les agents
ReAct créés avec `create_react_agent` ont un état interne pendant une invocation,
mais chaque requête HTTP est une nouvelle invocation. La continuité est assurée par
`Conversation` et `AgentInteraction` dans PostgreSQL ; le frontend renvoie
l'historique `user/assistant` à `/api/ask`.

Le workflow multi-hop utilise un `StateGraph` partagé pendant l'invocation : plan,
résultats parallèles, `evidence_pack`, vérification, analyse comparative, commentaire financier,
synthèse exécutive conditionnelle, série graphique et temps. `evidence_builder` normalise et déduplique les preuves, puis
`verify_evidence` contrôle couverture, provenance, années manquantes et conflits. Il
peut demander un unique retry ciblé avant de continuer. Le nœud
`financial_commentary` transforme ensuite uniquement ces preuves validées en analyse
professionnelle. Pour une demande destinée à la direction, `executive_summary`
condense enfin les sorties déjà validées sans nouveau retrieval ni nouveau calcul.
Ce graphe n'a pas encore de checkpointer global : la mémoire entre
requêtes HTTP reste assurée par PostgreSQL.

Le graphe est donc *stateful pendant une invocation*, et non un état global partagé
entre tous les utilisateurs. Chaque nœud enrichit le même `HPSGraphState` : le plan,
les résultats des branches parallèles, les preuves, la vérification, les analyses,
les graphiques et les temps restent disponibles pour les nœuds suivants. Pour le tour
suivant, `Conversation` et `AgentInteraction` reconstruisent le contexte utile envoyé
au backend. Cette distinction évite de confondre mémoire conversationnelle et
checkpointer LangGraph.

Le nœud `comparative_analysis` calcule sans LLM les comparaisons N/N-1, variations
absolues et relatives, CAGR, tendances, points hauts/bas et retournements. Lorsqu'une
question analytique comporte une variation significative sans facteur documenté, il
peut demander au maximum deux recherches hybrides ciblées, exécutées en parallèle,
puis enrichir le même état avant le commentaire. La boucle n'est exécutée qu'une fois.

## 3. Arborescence

```text
HPS-FINNANCE-STUDIO/
├── README.md
├── docker-compose.yml
├── data/
│   ├── raw_pdfs/                       # PDF classés par année
│   └── generated_charts/               # PNG de chart_tool
├── scripts/
│   └── scrape_market_data_cron.sh       # collecte boursière planifiée
├── backend/
│   ├── .env.example
│   ├── manage.py
│   ├── requirements.txt
│   ├── config/
│   │   ├── settings.py
│   │   └── urls.py
│   └── documents/
│       ├── admin.py
│       ├── models.py
│       ├── views.py                     # API, preflights et audit
│       ├── tests.py
│       ├── migrations/
│       ├── management/commands/
│       │   ├── scrape_reports.py
│       │   ├── scrape_market_data.py
│       │   ├── setup_qdrant.py
│       │   ├── ingest_documents.py      # v1 conservée
│       │   ├── ingest_v2.py             # pipeline actif
│       │   ├── extract_kpi.py
│       │   ├── backfill_metric.py
│       │   ├── backfill_kpis_vision.py
│       │   ├── backfill_metric_vision.py
│       │   ├── clean_kpis.py
│       │   ├── compute_ratios.py
│       │   ├── search.py
│       │   ├── ask.py
│       │   ├── ask_multi.py
│       │   ├── build_benchmark.py
│       │   ├── evaluate.py
│       │   └── evaluate_answers.py
│       └── services/
│           ├── ollama_config.py
│           ├── retrieval.py
│           ├── market_data.py
│           └── agent/
│               ├── tools.py
│               ├── kpi_extraction.py
│               ├── analysis_workflow.py
│               ├── quantitative_workflow.py
│               ├── multi_hop_workflow.py
│               ├── state_graph_workflow.py
│               ├── evidence_builder.py
│               ├── evidence_verifier.py
│               ├── comparative_analysis.py
│               ├── financial_commentary.py
│               ├── executive_summary.py
│               ├── query_intelligence.py
│               ├── query_normalizer.py
│               ├── prompt_registry.py
│               ├── prompts/                 # bibliothèque Markdown versionnée
│               ├── plan_validator.py
│               ├── plan_repairer.py
│               └── agents/
│                   ├── specialists.py
│                   └── supervisor.py
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx
        ├── App.css
        ├── api.js
        ├── components/
        │   ├── Sidebar.jsx
        │   └── EvidencePanel.jsx
        └── pages/
            ├── HomePage.jsx
            ├── HomePage.css
            ├── ChatPage.jsx
            ├── DocumentsPage.jsx
            └── DocumentsPage.css
```

Les caches Python, migrations générées, logs et volumes Docker ne font pas partie de
l'architecture fonctionnelle.

## 4. Stack et modèles

| Domaine | Technologie | Emplacement | Utilisation |
|---|---|---|---|
| Backend | Django 6, DRF | Mac | ORM, API, admin |
| Frontend | React 18, Vite 5 | navigateur | Accueil, Chat, Documents |
| Structuré | PostgreSQL 16 | Docker Mac | documents, KPI, marché, audit |
| Vectoriel | Qdrant | Docker Mac | chunks dense et sparse |
| Parsing | Docling, RapidOCR | Mac | structure, tableaux, OCR |
| Dense | `bge-m3` | Ollama distant | embeddings 1024 dimensions |
| Sparse | `Qdrant/bm25`, FastEmbed | Mac | recherche lexicale |
| Reranker | `jina-reranker-v2-base-multilingual` | Mac | reclassement FR/EN |
| LLM raisonnement | `gpt-4o-mini` | API OpenAI-compatible | agents ReAct, plan, synthèse |
| Fallback texte | `qwen3.5:9b` | Ollama distant | secours du multi-hop, extraction locale |
| LLM vision | `qwen2.5vl:7b` | Ollama distant | pages PDF rendues en image |
| Orchestration | LangGraph/LangChain | Mac | ReAct, outils, routage |
| Graphiques | matplotlib | Mac | PNG déterministes |
| Réseau privé | Tailscale | Mac + PC | accès Ollama sur 11434 |

### Appels LLM

| Chemin | Appels typiques |
|---|---:|
| KPI simple trouvé en PostgreSQL | 0 |
| Snapshot boursier simple | 0 |
| Graphique direct sur série disponible | 0 |
| Recherche hybride simple | 0 pour le retrieval |
| Recherche avancée | 1 pour les reformulations |
| Agent ReAct spécialisé | GPT : décision outil + réponse, parfois plus |
| Multi-hop | GPT : 1 plan + 1 synthèse ; Qwen si le proxy échoue |

Les branches multi-hop sont lancées en parallèle, mais la concurrence effective dépend
du serveur d'embeddings/reranking, du réseau Tailscale et du fournisseur de génération.
Les appels GPT enregistrent fournisseur, modèle, latence et tokens dans
`workflow.llm_calls`, sans enregistrer la clé API.

## 5. Données et stockage

### PostgreSQL

- `Document` : métadonnées, URL, chemin, hash, statut et date d'ingestion.
- `FinancialMetric` : KPI, année, valeur, unité, scope, méthode, fiabilité, page,
  section et citation.
- `MarketData` : cours, capitalisation, actions, P/E, EPS, beta, dividende, range
  52 semaines, URL et date de récupération.
- `Conversation`, `AgentInteraction`, `ToolCall` : mémoire et audit du chat.
- `QABenchmark` : questions quantitatives et qualitatives de référence.
- `ScrapingLog` : historique du scraper documentaire.

`FinancialMetric.extraction_method` vaut `regex`, `llm` ou `computed`. Le
nettoyage ne supprime pas une ligne suspecte : il passe `reliable=False` et explique
la décision dans `quality_note`.

### KPI reconnus

```text
revenue                    net_income
ebitda                     ebit
depreciation_amortization  assets
liabilities                equity
cash_flow                  cash
current_assets             current_liabilities
retained_earnings          working_capital
net_debt                   roe
roa                        operating_margin
net_margin                 ebitda_margin
ev                         ev_ebitda
altman_z
```

Les trois derniers sont liés à la valorisation et ne constituent pas nécessairement
des séries historiques enregistrées.

### Qdrant

Collection active : `report_chunks_v2`.

Chaque point contient un vecteur dense BGE-M3, un vecteur sparse BM25 et les champs
`document_id`, `year`, `document_type`, `language`, `page_number`,
`section`, `section_type`, `scope`, `is_table` et `content_text`.

### État observé le 6 août 2026

| Élément | Valeur |
|---|---:|
| Documents | 52 |
| Documents ingérés | 52 |
| Période documentaire | 2007-2026 |
| Passages vectorisés annoncés | 11 375 |
| Lignes KPI | 479 |
| Lignes KPI fiables | 338 |
| Questions benchmark | 115 |
| Quantitatives / qualitatives | 109 / 6 |
| Snapshots boursiers | 79 |

Cet instantané évolue après ingestion, extraction, nettoyage ou collecte.

## 6. Pipelines documentaires et KPI

### 6.1 Acquisition

`scrape_reports.py` parcourt le pager du site HPS, classe les liens, télécharge les
nouveaux PDF, calcule leur SHA-256 et écrit un `ScrapingLog`. Les fichiers sont
rangés dans `data/raw_pdfs/<année>/`.

### 6.2 Ingestion v2

`ingest_v2.py` utilise Docling et `iterate_items` pour conserver les tableaux comme
blocs Markdown. Il enrichit chaque chunk avec le type de section, le périmètre et
`is_table`, puis génère les deux représentations dense/sparse.

Le traitement est idempotent, borné par lots et propose `--no-ocr` pour les PDF
problématiques. `ingest_documents.py` est la v1 historique.

### 6.3 Extraction textuelle

Le flux `kpi_extraction.py` et `extract_kpi.py` :

1. cible les états financiers et tableaux ;
2. demande un JSON structuré à Qwen3.5 ;
3. valide le contrat avec Pydantic ;
4. vérifie plausibilité, signe, devise et citation ;
5. écrit valeur, scope, page et preuve.

`backfill_metric.py` traite un KPI isolé pour les années manquantes.

### 6.4 Extraction visuelle

`backfill_kpis_vision.py` et `backfill_metric_vision.py` rendent une page PDF en
image, l'envoient à Qwen2.5-VL puis appliquent les validations avant écriture. La
vision est un second chemin ciblé, pas une validation automatique de tout résultat.

### 6.5 Nettoyage et ratios

`clean_kpis.py` est en dry-run par défaut. Il repère les citations incompatibles,
mauvaises devises, sous-totaux, magnitudes aberrantes, signes incohérents et confusions
comptables. Avec `--apply`, la ligne est marquée non fiable sans être supprimée.

`compute_ratios.py` calcule en Python les ratios dont les composants fiables existent.

## 7. Retrieval RAG

### Recherche hybride

`HybridRetriever.search()` :

1. produit l'embedding dense BGE-M3 ;
2. produit l'embedding sparse BM25 local ;
3. lance deux prefetch Qdrant ;
4. fusionne par RRF côté serveur ;
5. applique les filtres année, type, langue, document, section et scope.

Le dense retrouve le sens. Le sparse favorise les termes, années et libellés exacts.

### Recherche avancée

`search_advanced()` ajoute :

1. jusqu'à trois reformulations prudentes avec Qwen3.5 ;
2. fusion et déduplication des candidats ;
3. reranking cross-encoder Jina multilingue ;
4. MMR pour réduire les passages quasi identiques.

Les outils financiers utilisent surtout l'advanced retrieval ciblé. Une valeur déjà
fiable dans PostgreSQL ne repasse pas inutilement par Qdrant. Si une série est
incomplète, les années manquantes sont signalées ; le backfill offline reste le chemin
prévu pour enrichir la base.

Si Ollama distant est temporairement inaccessible, le retrieval ne bloque plus chaque
branche pendant une minute. Après un délai configurable de 5 secondes, il continue en
mode sparse BM25 local avec un pool réduit et MMR, puis retente le dense après un backoff de
120 secondes. Dès que le serveur revient, le chemin dense+sparse et la fusion RRF sont
automatiquement rétablis. Cette dégradation évite une panne totale, mais sa qualité
sémantique peut être inférieure au mode hybride complet et le reranker Jina est alors
temporairement contourné.

Un score RRF ou un logit de reranker n'est pas présenté comme un pourcentage de
confiance. Le frontend montre plutôt rang, citation, page et preuve.

## 8. Agents, routage et multi-hop

### Agents

- Financial Agent : KPI, séries, ratios, marché et valorisation.
- Document Agent : stratégie, risques, RSE/ESG et gouvernance.
- Supervisor : spécialistes comme outils et orchestration des graphiques.
- SmartRouter : entrée principale de l'API, conçue pour limiter les appels inutiles.

Les prompts actifs sont stockés dans `agent/prompts/` et chargés par le
`PromptRegistry`. Leur sélection par tâche est déterministe : aucun appel LLM
supplémentaire n'est utilisé pour choisir un prompt.

### Routage

```text
Question
  +-- Query Intelligence -------------------> correction, entités, intention
  +-- terme financier ambigu ---------------> clarification, 0 LLM
  +-- KPI simple disponible -----------------> fast metric, 0 LLM
  +-- question boursière simple -------------> fast market, 0 LLM
  +-- KPI + graphique déterminable ----------> fast chart / financial series, 0 LLM
  +-- graphique avec type/couleurs explicites -> chart_tool direct si la série est prête
  +-- suivi « fais-moi un graphique » -------> réutilisation de la dernière série
  +-- relation complexe, >= 2 thèmes --------> multi-hop
  +-- financier uniquement ------------------> Financial Agent
  +-- qualitatif uniquement -----------------> Document Agent
  +-- financier + qualitatif ----------------> branches spécialisées
  +-- graphique non déterministe ------------> Supervisor
  +-- question trop vague -------------------> demande de précision
```

Les chemins rapides expliquent les réponses quasi instantanées : lecture SQL et calcul
Python, sans génération LLM.

### Routage graphique et continuité conversationnelle

Le routage graphique conserve l'intention de la question originale avant la
normalisation orthographique. C'est important car le `Query Intelligence Engine`
peut normaliser un mot comme « graphique » ; la requête de routage séparée conserve
alors explicitement cette intention. Le backend distingue `chart_requested`,
`chart_routing_question` et la requête destinée au retrieval.

Le chemin attendu est le suivant :

1. une demande comme « donne-moi le chiffre d'affaires de 2021 à 2025 et fais-moi un
   graphique » récupère d'abord la série validée et ses sources ;
2. si le type ou les couleurs ne sont pas précisés, la réponse affiche le tableau et
   un sélecteur de graphique (`chart_choice_needed`) ; elle ne fabrique pas encore
   une image arbitraire ;
3. après sélection du type et des couleurs, le frontend envoie la configuration à
   `chart_tool`, qui rend le PNG à partir de la série déjà reçue ;
4. si l'utilisateur demande directement « un graphique en aire, vert », le type et la
   couleur sont transmis au routage et le système évite une seconde question ;
5. si l'utilisateur écrit ensuite « fais-moi un graphique pour ces valeurs », le
   backend réutilise le dernier KPI et la dernière plage d'années de la conversation
   au lieu de relancer une recherche ambiguë.

Les demandes de rapport suivent un chemin séparé : le `Report Planner` collecte les
préférences graphiques dans la configuration Human-in-the-Loop. Cette configuration
ne modifie pas le sélecteur de graphique du chat normal ; les deux workflows partagent
les données validées, mais pas leur état d'interface.

Le contrat graphique expose notamment :

| Champ | Rôle |
|---|---|
| `chart_choice_needed` | indique que la série est prête mais qu'un choix utilisateur est nécessaire |
| `chart_series_labels` | années ou catégories disponibles |
| `chart_series_values` | valeurs numériques utilisées par le rendu |
| `chart_type` | `bar`, `bar_horizontal`, `line`, `pie` ou `area` |
| `chart_colors` | une couleur par série ou par valeur selon le type |
| `chart_image_url` | PNG généré après validation du choix |
| `sources` | rapports, pages et preuves associées à la série |

Une requête graphique ne doit jamais être consommée par le fast-path KPI ou marché
avant que le routage ait enregistré cette intention. Cette garde corrige le cas où
le système retournait uniquement le tableau, puis demandait à nouveau le type et la
couleur alors que l'utilisateur les avait déjà fournis.

### Query Intelligence Engine

Toute question reçue par `/api/ask` traverse d'abord une couche déterministe commune :

1. nettoyage Unicode, espaces, apostrophes et ponctuation ;
2. correction contrôlée avec RapidFuzz et un lexique financier protégé ;
3. identification des KPI, années, produits, sociétés et régions ;
4. détection de l'intention, du type de relation et du workflow recommandé ;
5. clarification immédiate des termes ambigus comme `rentabilité`, `marge`, `profit`
   ou `cash` lorsqu'aucun périmètre précis n'est donné.

`HPS`, `CA`, `EBIT`, `EBITDA`, `ROE`, `ROA`, `PER`, `EPS`, `PowerCARD`, `RSE` et
`ESG` sont protégés contre l'autocorrection. La question originale reste enregistrée ;
seule la version normalisée est transmise aux workflows. L'objet d'audit contient
`original_query`, `cleaned_query`, `corrected_query`, `normalized_query`, corrections,
entités, intention, confiance, ambiguïtés et workflow recommandé.

Une réponse à une clarification, par exemple `marge nette`, hérite de la période du
tour précédent dans la même conversation. Le workflow recommandé pilote directement
le Financial Agent ou le Document Agent et n'est pas seulement informatif.

### Questions mixtes

Une demande chiffrée et qualitative peut utiliser deux branches. Si le KPI est reconnu,
le chemin déterministe sert les valeurs validées et lance un retrieval documentaire
borné. Un `RunnableParallel` reste disponible lorsque cette composition ne suffit pas.

### Workflow multi-hop

Le multi-hop ne se déclenche pas pour tout graphique. Il exige un langage de relation
(lien, influence, impact, contribution, explication, conséquence) et au moins deux
familles de sujets reconnues.

1. GPT-4o-mini produit un plan JSON de 2 à 6 tâches atomiques.
2. Le code rejette les types, KPI, années et concepts non demandés.
3. `ThreadPoolExecutor` lance les étapes indépendantes en parallèle.
4. Variations et CAGR sont calculés seulement sur une série compatible.
5. l'Evidence Verifier contrôle couverture, sources, conflits et données manquantes ;
6. il peut lancer un retry ciblé, puis arrête proprement si les preuves restent insuffisantes ;
7. le Comparative Analysis Engine calcule écarts, CAGR, tendances et prépare les séries graphiques ;
8. pour les plus forts écarts non expliqués, il peut lancer jusqu'à deux recherches documentaires ciblées en parallèle ;
9. le Financial Commentary Engine rédige à partir du pack validé et du pack comparatif, sans calcul ni retrieval ;
10. le graphique dépendant est produit après le commentaire, sur une série unique complète ;
11. le plan, les outils, les sources, les packs, le commentaire et les temps sont renvoyés pour audit.

Types autorisés : `document_search`, `financial_series`, `market_snapshot` et
`valuation`.

```text
              planner GPT-4o-mini
                        |
          +-------------+--------------+
          |             |              |
 document_search   financial_series   market/valuation
          |             |              |
          +------ exécution parallèle -+
                        |
                  Evidence Builder
                        |
                 Evidence Verifier
                    /        \
             retry ciblé    preuves prêtes
                    \        /
           Comparative Analysis Engine
                    /        \
       facteurs absents    analyse complète
          retrieval ciblé        |
                    \        /
             Financial Commentary Engine
                        |
        Executive Summary Engine (si demandé)
                        |
        Financial Report Generator (si demandé)
                        |
                chart optionnel + export PDF
```

Le Financial Commentary Engine choisit déterministement un niveau `executive`,
`standard` ou `detailed`. Il distingue fait déclaré, calcul validé, facteur causal
explicitement documenté et simple contexte. Une simultanéité ne suffit jamais à
affirmer une causalité. Une garde finale rejette tout chiffre, page ou causalité absent
du brief et utilise alors un commentaire déterministe sourcé.

### Executive Summary Engine

Cette couche de restitution n'est activée que pour une demande explicite de synthèse
exécutive, de COMEX ou de comité de direction. Elle reçoit le commentaire financier,
les tendances comparatives, l'état de vérification et les passages qualitatifs déjà
présents dans l'Evidence Pack. Elle n'interroge aucun outil et ne recalcule aucun KPI.

Pour un dossier principalement chiffré, la sélection et la rédaction sont
déterministes afin d'éviter un appel LLM inutile. Les principaux KPI, points hauts,
points bas, évolutions et limites sont alors restitués immédiatement. Les extraits
documentaires sont repris avec le rapport et la page. GPT-4o-mini n'intervient que si
des facteurs documentés doivent être fusionnés; une garde rejette les nouveaux
chiffres, les affirmations qualitatives non citées et les recommandations absentes des
preuves. Le chemin des questions simples reste inchangé.

### Financial Report Generator

Le `Financial Report Generator` est la couche finale de restitution. Il ne lance pas
de nouvelle recherche documentaire, ne recalcule pas les KPI et ne demande pas au LLM
d'inventer des éléments. Il assemble uniquement les sorties déjà validées par le
StateGraph : preuves, vérification, analyse comparative, commentaire financier,
synthèse exécutive, données de marché éventuelles, graphiques et références.

Le comportement est volontairement conversationnel :

1. l'utilisateur demande un rapport financier ou un livrable PDF ;
2. le `Report Planner` inspecte l'Analysis Package sans rédiger de contenu et propose
   un profil, un niveau de détail, un style, un format et uniquement les sections pour
   lesquelles des données sont disponibles ;
3. le chat s'arrête sur une vraie étape Human-in-the-Loop. L'utilisateur choisit le
   profil (direction, détaillé, audit, académique ou comité), active ou retire les
   sections, puis décide d'inclure les graphiques, les sources, l'Explainability et
   les données non vérifiées ;
4. aucune rédaction n'est lancée avant le clic `Valider et générer le brouillon` ;
5. la configuration validée est enregistrée avec l'interaction et devient
   contraignante pour le `Financial Report Generator` ;
6. le brouillon est produit dans la même interaction. L'utilisateur peut demander des
   modifications sans perdre le contexte ni créer de nouveaux chiffres ;
7. le second contrôle humain `Valider et exporter en PDF` fabrique le livrable final.

La charte du rapport est également explicite dans l'écran de configuration : violet
HPS `#7047EB`, bleu HPS `#4F8DF7`, bleu clair `#74C7F5`, vert positif, orange
d'attention, rouge de risque et gris de métadonnées. Elle est appliquée à la
couverture, aux en-têtes, tableaux, graphiques, encadrés et références. Les tableaux
de KPI sont construits dynamiquement depuis les séries validées ; aucune valeur
financière n'est codée en dur dans le générateur.

L'export PDF est produit côté Django avec `reportlab`. Chaque PDF contient le logo
texte `HPS/` en haut à gauche, le titre centré `Rapport financier HPS`, les sections
du rapport après l'en-tête, les tableaux Markdown convertis en tableaux PDF, les
graphiques déjà générés par `chart_tool` et les références documentaires. Les
consignes de validation affichées dans le chat sont retirées avant l'export afin de
ne pas polluer le livrable final.

Deux endpoints dédiés gèrent cette couche :

- `POST /api/reports/generate` : enregistre la configuration humaine et génère le
  brouillon dans la même interaction ;
- `POST /api/reports/export-pdf` : exporte le dernier brouillon de rapport validé
  dans la conversation ;
- `GET /api/report-file?filename=...` : ouvre le PDF généré dans le navigateur.

Le frontend affiche un bouton `Valider et exporter en PDF` uniquement sur les
réponses produites par `financial_report_generator`. L'utilisateur peut donc
relire le brouillon, demander des changements, puis générer le fichier final au bon
moment. Cette étape évite de produire un rapport figé trop tôt et respecte le mode de
travail attendu pour une démonstration : analyse, validation, puis livrable.

### Comparative Analysis Engine

Le moteur comparatif ne constitue pas un nouvel agent LLM. Il reçoit uniquement les
faits utilisables de l'Evidence Pack et produit un `Comparative Analysis Pack` :

- valeurs comparables par KPI et année ;
- écarts absolus et relatifs entre périodes successives ;
- variation cumulée et CAGR lorsque la série ne traverse pas zéro ;
- tendance croissante, décroissante, stable, mixte ou volatile ;
- point haut, point bas et retournements de tendance ;
- variations significatives, fixées à 10 % pour les montants et 2 points pour les ratios ;
- facteurs explicitement documentés et références correspondantes ;
- années ou explications manquantes ;
- données `labels/values` prêtes pour le Chart Tool.

La comparaison inter-rapports réutilise ce même contrat. Par exemple, le moteur peut
comparer le chiffre d'affaires de l'exercice 2023 dans le rapport 2023 avec la colonne
comparative 2023 du rapport 2024. Les lignes correspondent par KPI et périmètre, puis
l'écart est calculé en Python avec les deux pages sources.

Les demandes Budget/Réalisé et Forecast/Réalisé sont reconnues, mais restent marquées
`not_available` tant qu'aucune source budgétaire ou prévisionnelle validée n'est
présente. Le moteur ne fabrique jamais ces valeurs.

Le routage est fondé sur les exigences normalisées de la question. Les comparaisons
multi-KPI, les explications d'écarts, Budget/Réalisé, Forecast/Réalisé et les
graphiques multi-séries utilisent le StateGraph comparatif. Une consultation ou une
comparaison historique simple à un seul KPI reste sur le chemin SQL déterministe,
plus rapide. Cette règle couvre les formulations équivalentes et ne dépend pas d'une
liste de questions codées en dur.

La rédaction GPT possède un timeout dédié de 15 secondes. En cas d'indisponibilité du
proxy, le système ne relance pas Ollama pour cette étape et produit immédiatement une
synthèse comparative déterministe à partir des tendances et calculs validés. Les
outils financiers, les preuves et les graphiques restent utilisables sans LLM.

### Moteurs narratifs et de vérification

Ces moteurs sont spécialisés et ne sont pas appelés pour une consultation KPI simple.
Le superviseur les active selon l'intention détectée ; ils travaillent sur les
passages retrouvés et les preuves validées, puis leurs résultats sont ajoutés au même
état du StateGraph.

- **Narrative Consistency Engine** (`narrative_consistency.py`) compare le discours
  sur la croissance, les risques, la stratégie ou les perspectives entre plusieurs
  rapports. Il classe les thèmes comme maintenus, nouveaux, abandonnés ou modifiés,
  et conserve les rapports/pages comparés. Une absence signifie « non retrouvé dans
  les sources analysées », pas « absent de tous les documents ».
- **Management Claim Verification Engine** (`management_claim_verification.py`)
  confronte une affirmation du management aux KPI et aux preuves documentaires. Il
  retourne un statut `supported`, `partially_supported`, `contradicted` ou
  `insufficient_evidence`, sans transformer une corrélation en preuve et sans
  compléter une valeur manquante par estimation.
- **Outlook Verification Engine** (`outlook_verification.py`) relie une perspective
  annoncée dans un rapport antérieur aux résultats effectivement publiés dans les
  rapports suivants. Il classe l'objectif comme atteint, partiellement atteint,
  non atteint ou non évaluable, avec la période, le KPI et les sources nécessaires.

Ces moteurs peuvent être combinés à une analyse financière ou à un rapport. Ils ne
remplacent ni le retrieval hybride ni les calculs déterministes : ils ajoutent une
lecture textuelle et une vérification traçable quand la question le demande.

## 9. Outils financiers et graphiques

| Outil | Fonction |
|---|---|
| `retriever_tool` | recherche avancée avec passages et pages |
| `document_context_tool` | contexte qualitatif sourcé |
| `financial_context_tool` | recherche limitée aux sections financières |
| `kpi_tool` | consultation des KPI structurés fiables |
| `financial_series_tool` | série annuelle citée |
| `compare_metric_tool` | comparaison multi-années contrôlée |
| `calculator_tool` | growth, CAGR, ratio, somme, moyenne |
| `market_data_tool` | dernier snapshot boursier horodaté |
| `valuation_tool` | EV/EBITDA et Altman Z si les composants existent |
| `chart_tool` | rendu matplotlib vers PNG |

Les moteurs `narrative_consistency_engine`, `management_claim_verification_engine`
et `outlook_verification_engine` sont des étapes spécialisées du workflow, et non
des outils à appeler pour chaque question. `evidence_builder` et
`evidence_verifier` fournissent le contrat de preuves utilisé par ces étapes.

### Formules

```text
Variation (%) = (finale - initiale) / |initiale| * 100
CAGR = (finale / initiale)^(1 / nombre d'années) - 1
Marge nette = résultat net / chiffre d'affaires * 100
Marge opérationnelle = EBIT / chiffre d'affaires * 100
Marge EBITDA = EBITDA / chiffre d'affaires * 100
ROE = résultat net / capitaux propres * 100
ROA = résultat net / total actif * 100
Fonds de roulement = actif circulant - passif circulant
Dette nette = dette financière brute - trésorerie
Valeur d'entreprise = capitalisation boursière + dette nette
EV/EBITDA = valeur d'entreprise / EBITDA
```

Le CAGR n'est pas calculé si la série traverse zéro ou commence par une valeur non
positive. Un graphique partiel n'est pas présenté comme une série complète.

Types : `bar`, `bar_horizontal`, `line`, `pie`, `area`. Couleurs : rouge,
orange, jaune, vert, bleu, turquoise, violet, gris, noir ou hexadécimal. Les barres et
camemberts peuvent demander une couleur par valeur. Un suivi réutilise la série du tour
précédent sans refaire le retrieval.

## 10. Frontend et API

### Pages React

- **Accueil** : cours HPS, variation, CA, indicateurs, sources et accès au chat.
- **Chat** : composer, questions populaires, Markdown, tableaux, graphiques, choix des
  couleurs, historique et sources.
- **Documents** : statistiques, import PDF, filtres, années, statut d'indexation,
  ouverture du PDF et santé de la base.
- **EvidencePanel** : source cliquable, page citée, navigation, zoom, citation exacte
  et ouverture du PDF complet.

Les styles Accueil et Documents sont séparés dans leurs fichiers CSS. Le thème est
persisté dans `localStorage` et appliqué via `data-theme`.

L'import enregistre le PDF et une ligne `Document` en `pending`. Il ne lance pas
encore automatiquement `ingest_v2` dans un worker.

### Endpoints

| Méthode | Endpoint | Fonction |
|---|---|---|
| POST | `/api/ask` | réponse, outils, sources, temps et workflow |
| GET | `/api/dashboard` | KPI, marché et compteurs Accueil |
| GET | `/api/conversations` | historique |
| GET | `/api/conversations/<id>` | tours d'une conversation |
| GET | `/api/documents` | catalogue et vectorisation |
| POST | `/api/documents/upload` | ajout PDF, max 50 Mo |
| GET | `/api/document-preview` | PNG d'une page PDF |
| GET | `/api/document-file` | PDF original |
| GET | `/api/chart-image/<filename>` | graphique généré |

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Quel était le chiffre d’affaires de HPS en 2024 ?","agent":"multi","history":[]}'
```

La réponse expose `answer`, `tools`, `sources`, `elapsed`, `conversation_id`,
`query_intelligence`, `chart_choice_needed`, `chart_series_labels` et parfois
`workflow`.

## 11. Ollama distant avec Tailscale

Tous les modèles Ollama sont prévus sur le PC distant. Le Mac conserve Django,
Docling, FastEmbed, PostgreSQL, Qdrant et React.

### PC serveur

1. Installer Tailscale et rejoindre le même tailnet que le Mac.
2. Installer Ollama et les modèles :

```powershell
ollama pull bge-m3
ollama pull qwen3.5:9b
ollama pull qwen2.5vl:7b
```

3. Autoriser Ollama à écouter hors de localhost, puis relancer le service :

```powershell
setx OLLAMA_HOST "0.0.0.0:11434"
```

4. Autoriser TCP 11434 pour le réseau privé/Tailscale. Ne pas exposer directement
   Ollama sur Internet.

### Mac client

```bash
curl http://100.x.x.x:11434/api/tags
```

```dotenv
OLLAMA_BASE_URL=http://100.x.x.x:11434
OLLAMA_REMOTE_ONLY=True
```

`ollama_config.py` centralise l'adresse. En mode remote-only, `localhost`,
`127.0.0.1` et `::1` sont refusés.

Le stockage et les modèles Ollama sont privés et distribués via Tailscale. Quand le
fournisseur `openai` est actif, le prompt et le Financial Evidence Pack transitent
également vers l'API OpenAI-compatible configurée.

## 12. Installation et démarrage

Prérequis : Docker, Python 3.14, Node.js/npm, Tailscale sur les deux machines et
Ollama avec les trois modèles sur le PC.

### Backend

```bash
docker compose up -d postgres qdrant

cd backend
/opt/homebrew/bin/python3.14 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python manage.py migrate
python manage.py runserver
```

Configuration hybride minimale dans `backend/.env` :

```dotenv
REASONING_LLM_PROVIDER=openai
PLANNER_LLM_PROVIDER=openai
SYNTHESIS_LLM_PROVIDER=openai
AGENT_LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
OPENAI_SYNTHESIS_MAX_TOKENS=1800
OPENAI_FALLBACK_TO_OLLAMA=True
OLLAMA_REASONING_MODEL=qwen3.5:9b
```

`OPENAI_SYNTHESIS_MAX_TOKENS` est une limite, pas une longueur imposée : le modèle
s'arrête dès que la réponse est terminée. La clé réelle ne doit jamais être commitée.

Backend : `http://127.0.0.1:8000`

Admin : `http://127.0.0.1:8000/admin/`

Qdrant : `http://127.0.0.1:6333/dashboard`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Vite affiche l'URL réelle, généralement `http://localhost:5173`.

### Initialisation d'une base vide

```bash
cd backend
source venv/bin/activate
python manage.py scrape_reports
python manage.py setup_qdrant
python manage.py ingest_v2
python manage.py extract_kpi
python manage.py clean_kpis --apply
python manage.py compute_ratios
python manage.py build_benchmark --clear
```

Ingestion et extraction peuvent être longues. Les étapes séparées permettent la reprise
et l'audit.

## 13. Commandes

| Commande | Rôle |
|---|---|
| `python manage.py scrape_reports` | télécharger les nouveaux rapports |
| `python manage.py scrape_market_data` | ajouter un snapshot boursier |
| `python manage.py setup_qdrant` | créer/configurer Qdrant |
| `python manage.py ingest_documents` | ancienne ingestion v1 |
| `python manage.py ingest_v2 [--no-ocr] [--max-new N]` | ingestion active |
| `python manage.py extract_kpi [--skip-done] [--clear-llm]` | extraction textuelle |
| `python manage.py backfill_metric --metric <nom> [...]` | compléter un KPI |
| `python manage.py backfill_kpis_vision [...]` | backfill vision global |
| `python manage.py backfill_metric_vision [...]` | backfill vision ciblé |
| `python manage.py clean_kpis [--apply] [--reset]` | auditer/nettoyer les KPI |
| `python manage.py compute_ratios [--clear]` | calculer les ratios |
| `python manage.py search "<question>" [...]` | tester le retrieval |
| `python manage.py ask "<question>"` | tester l'agent historique |
| `python manage.py ask_multi "<question>"` | tester le superviseur |
| `python manage.py build_benchmark [...]` | construire le benchmark |
| `python manage.py evaluate --retriever hybrid\|advanced [...]` | retrieval |
| `python manage.py evaluate_answers [--sample N]` | réponses finales |
| `python manage.py test documents` | tests Django |

Le script `scripts/scrape_market_data_cron.sh` peut être lancé par `launchd` chaque
heure. Cela concerne le marché, pas encore les nouveaux rapports annuels.

## 14. Évaluation et couverture

### Benchmark

La base contient 115 questions : 109 quantitatives issues de valeurs fiables et 6
qualitatives manuelles.

Dernier résultat historique documenté sur 58 questions quantitatives et 6 qualitatives,
en mode `--search-all --targeted`, `k=5` :

| Catégorie | Hybrid | Advanced |
|---|---:|---:|
| Quantitatif P@1 | 68,2 % | 81,0 % |
| Quantitatif P@3 | 97,7 % | 100 % |
| Quantitatif MRR | 0,822 | 0,894 |
| Qualitatif P@5 | 66,7 % | 33,3 % |
| Qualitatif MRR | 0,367 | 0,200 |

Ces résultats sont historiques, pas le score officiel des 115 questions actuelles.
L'échantillon qualitatif de 6 questions est trop petit pour conclure. Un test historique
de réponses sur 15 questions de bilan avait obtenu 15/15 ; il ne remplace pas une
comparaison complète des architectures.

### Multi-hop et temps

Chaque exécution fournit :

```json
{
  "planning": 0.0,
  "parallel_execution": 0.0,
  "synthesis": 0.0,
  "chart": 0.0,
  "total": 0.0,
  "individual_steps": {}
}
```

Les nombres sont mesurés pour la requête courante. Le benchmark LLM peut être relancé :

```bash
python manage.py benchmark_reasoning_llms --limit 5
```

Mesure du 10 août 2026, cinq questions multi-hop réelles, une exécution par cas,
même PostgreSQL/Qdrant et même Ollama distant pour les embeddings :

| Mesure | GPT-4o-mini | Qwen3.5 9B |
|---|---:|---:|
| Temps total moyen | 33,78 s | 37,49 s |
| Temps total médian | 27,02 s | 36,56 s |
| Synthèse médiane | 6,92 s | 21,27 s |
| Tokens de sortie moyens | 708 | 939 |
| Citations `rapport + page` moyennes | 7,0 | 0,0 |
| Réponses intégralement en français | 5/5 | 2/5 |

Le résultat détaillé est écrit dans `tmp/llm-benchmark-*.json`. Il s'agit d'un petit
benchmark fonctionnel, pas d'une mesure statistique définitive : le proxy GPT a produit
un outlier à 72,9 s et le réseau/reranker fait varier la latence. La revue qualitative
montre aussi que GPT peut encore surinterpréter un lien causal ; les citations et le
pack de preuves doivent rester visibles pour contrôle.

### Couverture fiable 2007-2025

| KPI | Années | Couverture |
|---|---:|---:|
| `revenue` | 19 | 100 % |
| `assets` | 19 | 100 % |
| `equity` | 19 | 100 % |
| `net_income` | 18 | 94,7 % |
| `roe` | 18 | 94,7 % |
| `roa` | 18 | 94,7 % |
| `net_margin` | 18 | 94,7 % |
| `ebit` | 16 | 84,2 % |
| `current_assets` | 16 | 84,2 % |
| `current_liabilities` | 16 | 84,2 % |
| `operating_margin` | 16 | 84,2 % |
| `working_capital` | 15 | 78,9 % |
| `retained_earnings` | 13 | 68,4 % |
| `cash` | 12 | 63,2 % |
| `depreciation_amortization` | 11 | 57,9 % |
| `ebitda` | 10 | 52,6 % |
| `ebitda_margin` | 10 | 52,6 % |
| `liabilities` | 9 | 47,4 % |
| `cash_flow` | 9 | 47,4 % |
| `net_debt` | 5 | 26,3 % |

La couverture compte les années distinctes. Une année peut avoir plusieurs documents.

## 15. Tests manuels recommandés

1. `Quel était le chiffre d'affaires de HPS en 2024 ?`
2. `Donne le résultat net des quatre dernières années disponibles.`
3. `Compare le chiffre d'affaires entre 2019 et 2025 avec variation et CAGR.`
4. `Quelle était la marge nette de HPS en 2023 ?`
5. `Quelles années manquent pour l'EBITDA entre 2007 et 2025 ?`
6. `Donne le cours, la capitalisation, le PER et la date de récupération.`
7. `Calcule l'EV/EBITDA avec la formule, les données et les sources.`
8. `Le score Altman Z est-il disponible ? Explique les composants manquants.`
9. `Que disent les rapports sur la stratégie RSE de HPS ?`
10. `Quels risques de cybersécurité sont mentionnés et dans quelles pages ?`
11. `Compare les chiffres 2024 et les risques opérationnels associés.`
12. `Comment l'expansion internationale influence-t-elle le CA entre 2021 et 2025 ?`
13. `Quel lien existe entre acquisitions, croissance externe et risques d'intégration ?`
14. `Analyse comment le SaaS et les revenus récurrents influencent la rentabilité.`
15. `Comment PowerCARD contribue-t-il à la croissance et quels risques sont cités ?`
16. `Fais une courbe bleue du chiffre d'affaires entre 2019 et 2025.`
17. `Fais des barres du ROE pour les trois dernières années.`
18. `Pour le tableau précédent, utilise des barres rouge, bleu et vert.`
19. `Crée un camembert de la dette nette si ce type est adapté aux données.`
20. `Analyse l'impact de la croissance externe sur le CA entre 2021 et 2025 puis crée des barres violet, bleu, turquoise, gris et noir.`
21. `Compare le discours du management sur la croissance, les risques et la stratégie entre les rapports 2022 à 2025.`
22. `La direction affirme que la croissance vient de l'expansion internationale : cette affirmation est-elle confirmée par les KPI et les rapports ?`
23. `Quelles perspectives annoncées dans le rapport 2022 ont été atteintes dans les résultats publiés en 2023 et 2024 ?`
24. `Vérifie si le chiffre d'affaires 2023 du rapport 2023 est identique à la colonne 2023 du rapport 2024, avec les deux pages sources.`
25. `Analyse le chiffre d'affaires, le résultat net et la marge nette entre 2021 et 2025, explique les variations documentées et prépare un graphique.`
26. `Génère un rapport PDF détaillé sur 2021-2025 avec un tableau KPI, une synthèse exécutive, les commentaires, les sources et le graphique précédent.`
27. `Ajoute une section sur les risques et une section sur les limites, puis montre-moi le brouillon avant l'export PDF.`
28. `Compare Budget, Forecast et Réalisé pour 2024, puis explique ce qui manque si les sources budgétaires ne sont pas disponibles.`
29. `Après le tableau du chiffre d'affaires, fais-moi un graphique en aire vert sans me redemander le KPI ni la période.`
30. `Clique sur la source du chiffre d'affaires 2024 et affiche la page PDF centrée, zoomable, avec le passage exact surligné.`

Vérifier pour chaque cas : exactitude, période, unité, outil, source, page, aperçu PDF,
temps total et absence de causalité inventée.

## 16. Limites connues

- Certains KPI restent incomplets, surtout dette nette, cash-flow, liabilities et EBITDA.
- Société mère, consolidé et part du groupe restent parfois ambigus.
- Qwen3.5 9B peut varier dans une boucle ReAct.
- Les règles multi-hop peuvent rater une formulation complexe inhabituelle.
- Une corrélation temporelle ne prouve pas une causalité.
- L'advanced retrieval peut dégrader des questions qualitatives générales.
- Ollama distant reste une dépendance réseau et matérielle.
- Le proxy GPT est une dépendance réseau externe et sa latence peut varier fortement.
- Avec `REASONING_LLM_PROVIDER=openai`, les questions et le pack de preuves quittent
  la machine ; l'interface ne doit donc plus annoncer « 100 % local » sans nuance.
- La latence dépend des modèles, de la VRAM, des caches et du nombre de générations.
- L'API n'offre pas encore de streaming de tokens.
- L'upload PDF ne déclenche pas automatiquement ingestion et extraction.
- Le scraping des nouveaux rapports n'est pas encore planifié automatiquement.
- La source boursière externe peut changer son HTML ou ses valeurs.
- L'application de développement n'a pas encore auth, permissions, rate limiting,
  supervision et durcissement pour une exposition publique.
- Les endpoints PDF doivent être protégés avant un déploiement multi-utilisateur.
- L'export PDF est implémenté ; les exports Word, PPTX et Power BI ne le sont pas encore.
- Les données Budget et Forecast ne sont disponibles que si une source budgétaire ou
  prévisionnelle validée est ajoutée ; les rapports annuels seuls contiennent surtout
  le réalisé.

## 17. Décisions et corrections importantes

### Choix structurants

- RAG plutôt que fine-tuning pour un corpus évolutif et traçable.
- PostgreSQL plus Qdrant pour séparer structuré et vectoriel.
- Extraction offline pour des réponses simples rapides et stables.
- Dense plus sparse pour combiner sens et correspondance exacte.
- Cross-encoder Jina pour corriger « bon passage, mauvais rang ».
- Calculs en Python, jamais en génération libre.
- Ollama distant pour réserver la RAM du Mac à l'application.
- SmartRouter pour supprimer des générations superviseur inutiles.
- Multi-hop borné, validé, parallèle puis synthétisé.
- GPT-4o-mini pour le tool calling et la synthèse, avec outils financiers déterministes.
- Fallback automatique du multi-hop vers Qwen si l'API OpenAI-compatible échoue.

### Pipeline documentaire

- Classification élargie pour les titres historiques.
- Agrandissement de `ScrapingLog.status`.
- Lots d'ingestion pour limiter la mémoire.
- Garde-fous sur colonnes fusionnées et nombres anormaux.
- `--no-ocr` après des crashes natifs.
- Ingestion v2 table-aware à la place des tableaux aplatis.
- Collection active fixée à `report_chunks_v2`.

### KPI et calculs

- `Total Passif` n'est plus assimilé aux dettes.
- Citation et nombre sont comparés avant validation.
- Détection de libellés collés comme `ACTIFCIRCULANT`.
- Rejet des euros écrits comme MAD.
- Actif immobilisé non assimilé au total actif.
- Produits d'exploitation non assimilés à l'EBIT.
- Capacité d'autofinancement non assimilée au cash-flow.
- Contrôle du signe des pertes.
- Plausibilité basée sur la magnitude pour les valeurs négatives réelles.
- Coercition prudente des pages comme `p.30`.
- Repli sur la page du chunk si la page LLM manque.
- Correction du CA 2023 qui correspondait à un sous-ensemble récurrent.
- Routage des KPI de bilan du terme le plus spécifique au plus général.
- CAGR calculé avec le nombre réel d'années.
- Séries demandées sur N ans limitées aux N années disponibles.

### Agent, graphique et performance

- Preflights sans LLM pour KPI, marché et graphiques déterministes.
- Questions mixtes parallélisées lorsque les branches sont indépendantes.
- Questions vagues arrêtées tôt avec demande de précision.
- Plans multi-hop filtrés contre les concepts non demandés.
- Causalité interdite sans preuve explicite.
- Temps détaillés exposés pour le multi-hop.
- Choix graphique détecté depuis la trace réelle des outils.
- Une couleur par valeur est supportée.
- Suivi type/couleur réutilisant la série précédente.
- Graphique multi-hop créé après la collecte des preuves.
- Préservation de l'intention graphique avant la normalisation de la requête.
- Blocage du fast-path KPI/marché lorsqu'un graphique est explicitement demandé.
- Réutilisation du dernier KPI et de la dernière plage d'années pour les suivis
  comme « fais-moi un graphique pour ces valeurs ».
- Séparation stricte entre le sélecteur graphique du chat et la configuration
  graphique du Report Planner.
- Routage conditionnel des moteurs narratif, claim management et outlook.
 - `OLLAMA_REMOTE_ONLY` empêche le repli silencieux sur le Mac.

### Frontend

- Correction du bouton Demander qui recevait un `MouseEvent`.
- Chat maintenu monté pendant la navigation.
- CSS Accueil et Documents isolés.
- Suppression des largeurs résiduelles qui réduisaient l'Accueil.
- Boutons Importer/Ajouter reliés au sélecteur.
- Sources cliquables reliées à `EvidencePanel`.
- Aperçu de la page exacte, zoom, navigation et PDF complet.
- Lightbox des graphiques et thèmes clair/sombre cohérents.

## 18. Roadmap

### Priorité haute

- [ ] Relancer et versionner le benchmark complet de 115 questions.
- [ ] Comparer agent historique, SmartRouter et multi-hop sur plusieurs répétitions.
- [ ] Étendre le benchmark qualitatif.
- [ ] Compléter les KPI manquants par texte puis vision contrôlée.
- [ ] Ajouter une queue pour ingestion/extraction après upload.
- [ ] Planifier les nouveaux rapports officiels.
- [ ] Ajouter auth, permissions, rate limiting et contrôle des PDF.

### Produit et exploitation

- [ ] Streaming et état progressif du workflow.
- [ ] Observabilité et métriques par outil.
- [ ] Tests frontend end-to-end desktop/mobile.
- [ ] Containerisation backend/frontend.
- [ ] Suppression contrôlée de la collection v1.
- [ ] Génération Word/PDF.
- [ ] Génération PowerPoint.
- [ ] Intégration Power BI.

---

Le stockage, Django, PostgreSQL, Qdrant, parsing, reranking et frontend restent
auto-hébergés ; les modèles Ollama tournent sur un PC distant via Tailscale. Le mode
actuel utilise une API OpenAI-compatible pour le raisonnement et la synthèse. Pour un
fonctionnement entièrement local, définir `REASONING_LLM_PROVIDER=ollama` et
`AGENT_LLM_PROVIDER=ollama`.
