# AI Financial Analyst — HPS Finance Studio

Assistant d'analyse financière basé sur un **RAG agentique** appliqué à une décennie
de rapports financiers du groupe **HPS** (Hightech Payment Systems). Le système
ingère, indexe et interroge ~10 ans de rapports annuels, semestriels et ESG, répond
à des questions analytiques avec **sources vérifiables**, extrait des indicateurs
financiers structurés, et sert de socle à une couche multi-agents.

> **Contexte** : projet de stage. Sujet — *"Design, build and evaluate an intelligent
> financial analyst agent that leverages Retrieval-Augmented Generation over ten years
> of annual reports."*

---

## Table des matières

1. [Architecture générale](#1-architecture-générale)
2. [Stack technique](#2-stack-technique)
3. [Infrastructure (Docker)](#3-infrastructure-docker)
4. [Modèle de données](#4-modèle-de-données)
5. [Les couches, en détail](#5-les-couches-en-détail)
6. [Installation & démarrage](#6-installation--démarrage)
7. [Commandes disponibles](#7-commandes-disponibles)
8. [Décisions techniques & bugs résolus](#8-décisions-techniques--bugs-résolus)
9. [État actuel & limites connues](#9-état-actuel--limites-connues)
10. [Roadmap](#10-roadmap)

---

## 1. Architecture générale

Le système est organisé en **couches**, de la donnée brute vers l'intelligence :

```
Site HPS ──scraping──▶ PDF (disque) + catalogue (PostgreSQL)
                              │
                     ingestion v2 (Docling)
                   ┌──────────┴───────────┐
        chunks table-aware          extraction KPI
        + métadonnées               (Pydantic + LCEL)
        (Qdrant report_chunks_v2)   (PostgreSQL FinancialMetric)
                   └──────────┬───────────┘
                    recherche hybride (dense+sparse+RRF)
                              │
                       agent (qwen3.5:9b)
                              │
                   traçabilité (AgentInteraction / ToolCall)
```

**Principe directeur** : données propres → recherche fiable → agent juste. Chaque
couche ne dépend que de la précédente et se teste isolément.

**Deux bases de données, deux rôles** :
- **PostgreSQL** : données structurées (catalogue documents, KPI chiffrés, traçabilité)
- **Qdrant** : base vectorielle (chunks + embeddings, recherche sémantique)

---

## 2. Stack technique

| Domaine | Technologie | Rôle |
|---|---|---|
| Backend | **Django 6 + Django REST Framework** | ORM, admin, futures API |
| Base relationnelle | **PostgreSQL 16** (Docker) | Données structurées |
| Base vectorielle | **Qdrant** (Docker) | Embeddings + recherche |
| Scraping | **requests + BeautifulSoup4** | Récupération des PDF |
| Parsing documentaire | **Docling** (+ RapidOCR) | Texte, tableaux, structure |
| Embeddings dense | **bge-m3** (via Ollama, 1024 dim) | Recherche sémantique |
| Embeddings sparse | **Qdrant/bm25** (via fastembed) | Recherche lexicale |
| LLM raisonnement | **qwen3.5:9b** (via Ollama) | Agent, extraction |
| LLM vision | **qwen2.5vl:7b** (via Ollama) | Lecture de diagrammes (prévu) |
| Orchestration agents | **LangGraph** | Multi-agent (en cours) |
| Chaînes LLM | **LCEL + Pydantic** | Extraction structurée validée |
| Graphiques | **matplotlib** | Génération de charts |
| Accélération | **Metal (MPS)** sur Mac M4 Pro | GPU pour Docling & Ollama |

**100 % local** : aucune donnée ne sort de la machine (souveraineté des données),
aucune API cloud payante. Tous les modèles tournent via Ollama en local.

---

## 3. Infrastructure (Docker)

Fichier `docker-compose.yml` à la racine — deux services :

```yaml
postgres : image postgres:16, port hôte 5433 → 5432 conteneur
           (5433 car un PostgreSQL natif occupait déjà 5432)
           user=hps, password=hps_password, db=hps_financial
           volume: postgres_data (persistance)

qdrant   : image qdrant/qdrant, ports 6333 (REST/dashboard) + 6334 (gRPC)
           volume: qdrant_data (persistance)
```

Les **volumes** garantissent la persistance des données hors du cycle de vie des
conteneurs. Démarrage : `docker compose up -d postgres qdrant`.

- Dashboard Qdrant : http://localhost:6333/dashboard
- PostgreSQL : accessible via DBeaver sur `localhost:5433`

---

## 4. Modèle de données

### PostgreSQL (via Django ORM)

**`Document`** — catalogue d'un PDF récupéré
| Champ | Rôle |
|---|---|
| `year`, `title`, `document_type`, `language` | métadonnées de filtrage |
| `source_url`, `file_path` | provenance + chemin disque |
| `sha256` (unique) | déduplication |
| `status` (pending/ingested/failed) | suivi du pipeline |
| `ingested_at` | horodatage |

`document_type` ∈ annual_report, interim_report, esg_report, quarterly_release,
earnings_presentation, proxy_form.

**`FinancialMetric`** — indicateur chiffré extrait
| Champ | Rôle |
|---|---|
| `document` (FK), `year`, `metric_name` | qui / quand / quoi |
| `value` (Decimal), `unit` | valeur exacte + devise (MAD) |
| **`scope`** (consolidated/parent/unknown) | périmètre comptable |
| **`extraction_method`** (regex/llm) | méthode d'extraction |
| `page_reference`, `source_text` | traçabilité (citation) |
| contrainte unique (document, metric_name, year) | |

**`ScrapingLog`** — historique des exécutions du scraper (date, nb nouveaux docs, statut)

**`MarketData`** — relevé boursier horodaté (scrapé, pas extrait des rapports)
| Champ | Rôle |
|---|---|
| `price`, `currency` | cours de l'action au moment du relevé |
| `market_cap`, `shares_outstanding` | capitalisation + actions en circulation |
| `pe_ratio`, `eps`, `beta`, `dividend_yield_pct` | ratios de marché bruts (source) |
| `week52_low`, `week52_high` | range 52 semaines |
| `source_url`, `scraped_at` | provenance + horodatage |

Chaque scrape **insère une nouvelle ligne** plutôt que d'écraser la précédente — le
cours bouge, donc un relevé sans horodatage ne veut rien dire.

**`AgentInteraction`** — une question + plan + réponse finale + modèle utilisé

**`ToolCall`** — chaque appel d'outil de l'agent (nom, entrées, sorties, sources, ordre)
— le journal d'audit exigé par le sujet ("auditable answers").

### Qdrant

**Collection `report_chunks_v2`** — deux vecteurs par point :
- `dense` : 1024 dim, distance cosinus (sémantique)
- `sparse` : BM25 (lexical)

**Payload** (métadonnées v2) : `document_id`, `year`, `document_type`, `language`,
`page_number`, `section` (titre), **`section_type`** (income_statement / balance_sheet /
cash_flow / key_figures / narrative), **`scope`** (consolidated / parent / unknown),
**`is_table`** (booléen), `content_text`.

*(Collection `report_chunks` = v1, conservée en filet de sécurité, désormais inutilisée.)*

---

## 5. Les couches, en détail

### 5.1 Acquisition — `scrape_reports.py`
Un **management command Django** (pas un agent : tâche déterministe). Détecte
dynamiquement le nombre de pages du pager Drupal du site HPS, parcourt `?page=0..N`,
parse le HTML (BeautifulSoup), déduit type/année/langue de chaque document, télécharge
les PDF nouveaux (déduplication par hash SHA-256) dans `data/raw_pdfs/<année>/`, et
journalise chaque exécution. **Résultat : 52 documents, 2007-2026.**

### 5.2 Ingestion v2 — `ingest_v2.py`
Correction racine de la v1 (qui aplatissait les tableaux en texte illisible). Parcourt
la structure du document Docling (`iterate_items`) et :
- garde chaque **tableau comme un bloc Markdown structuré** (colonnes préservées) ;
- **enrichit les métadonnées** : `section_type` (détecté par le titre de section),
  `scope` (consolidé/société-mère par mots-clés), `is_table` ;
- génère les embeddings dense (bge-m3) + sparse (bm25) → collection `report_chunks_v2`.

Robustesse : traitement idempotent (saute les docs déjà en v2), option `--no-ocr`
(fallback pour PDF dont l'OCR crashe), traitement par lots (mémoire bornée).
**Résultat : 11 375 chunks, dont 2 524 tableaux structurés.**

### 5.3 Extraction KPI propre — `kpi_extraction.py` + `extract_kpi.py`
Pipeline **offline** produisant une table KPI validée (approche "ETL", pas à la volée) :
1. **Cible** les chunks des états financiers via les métadonnées v2 (section_type ∈
   {income_statement, balance_sheet, cash_flow, key_figures}).
2. **Chaîne LCEL** : `prompt | qwen3.5(JSON) | parser Pydantic` → KPI structurés.
   Le contrat Pydantic impose : `metric` (clé canonique), `value` (entier), `scope`,
   `quote` (citation), `page`.
3. **Validation déterministe** : plausibilité (fourchette réaliste) + cohérence
   citation↔valeur (le chiffre doit apparaître dans sa citation). Sinon → rejeté.
4. Écrit dans `FinancialMetric` avec `method=llm`, `scope`, citation.
**Résultat : 119 KPI validés, consolidés et cités (CA 2019→2024 : 683M → 1 204M MAD).**

### 5.4 Recherche hybride — `retrieval.py` (`HybridRetriever`)
La brique de récupération, réutilisée par l'agent. À partir d'une question :
1. vectorise en dense (bge-m3) **et** sparse (bm25) — mêmes modèles qu'à l'ingestion ;
2. lance une requête Qdrant combinant les deux (prefetch), fusionnée par **RRF**
   (Reciprocal Rank Fusion) côté serveur ;
3. filtre par métadonnée (year, document_type, language, document_ids, **section_type,
   scope, is_table**) ;
4. renvoie les top-k chunks avec source complète.

### 5.5 Outils de l'agent — `tools.py`
| Outil | Rôle | Fiabilité |
|---|---|---|
| `retriever_tool` | recherche qualitative + chiffres cités | hybride |
| `kpi_tool` | indicateur chiffré (table LLM propre, dédupliqué, plausibilité) | ✅ validé |
| `financial_series_tool` | série pluriannuelle (décomposée année/année + vérif. citation) | ✅ |
| `calculator_tool` | croissance / CAGR / ratio (déterministe, jamais le LLM) | ✅ |
| `chart_tool` | graphique matplotlib → PNG | ✅ |

Principe : le LLM **décide** quel outil ; l'outil **fait** le travail en code
déterministe. Les chiffres ne sont jamais inventés par le modèle.

### 5.6 Données de marché — `market_data.py` + `market_data_tool`
Les rapports financiers HPS ne contiennent aucune donnée boursière (cours, P/E,
capitalisation) — il faut une source externe. `services/market_data.py` scrape
`stockanalysis.com/quote/cbse/HPS/` en HTTP simple (pas de navigateur nécessaire :
la page est rendue côté serveur).

**Pourquoi ce site et pas Investing.com** : Investing.com est protégé par Cloudflare
Bot Management — testé en direct, bloqué (403) aussi bien en `requests` simple qu'en
vrai navigateur Playwright headless. stockanalysis.com répond en ~0,5s sans blocage,
et ses chiffres sont cohérents en interne (P/E × EPS et Capitalisation/Actions
donnent le même cours implicite, à 0,2 MAD près) et concordent avec Investing.com sur
tous les champs comparables sauf la capitalisation (écart normal, lié à l'horodatage
du cours).

`market_data_tool()` (dans `tools.py`) sert le dernier relevé en base (`MarketData`,
cache de 6h, re-scrape automatique au-delà) et calcule en plus un **P/E "maison"**
(capitalisation ÷ notre résultat net déjà extrait et vérifié des rapports HPS), pour
comparaison avec le P/E affiché par la source boursière — les deux peuvent diverger
si leur résultat net TTM ne couvre pas exactement le même exercice que le nôtre.

L'agent financier **refuse explicitement** de répondre sur l'EV/EBITDA ou le score
Altman Z (testé, confirmé) : leur calcul demande la dette financière nette, la
trésorerie et le fonds de roulement, qui ne sont pas encore des indicateurs extraits
des rapports — mieux vaut le dire que d'approximer avec le Total Passif (trompeur,
il inclut les dettes fournisseurs).

### 5.7 Agent unique — `single_agent.py` + `ask.py`
Agent ReAct (LangGraph `create_react_agent`) piloté par qwen3.5:9b, équipé des outils.
System prompt durci : recopie exacte des chiffres, citations obligatoires, devise MAD,
interdiction d'inventer. Chaque exécution est journalisée (AgentInteraction / ToolCall).
Testé et fonctionnel sur : questions qualitatives (RSE), chiffre unique (CA 2024).

### 5.8 Valorisation — `valuation_tool` + backfill des indicateurs de bilan
`market_data_tool` répond aux questions purement boursières (cours, capi, P/E,
dividende) ; `valuation_tool` combine le bilan (rapports) avec la capitalisation
actuelle pour calculer **EV/EBITDA** et le **score Altman Z**. Chaque champ null
est accompagné d'un `_note` qui explique précisément ce qui manque (typiquement
`retained_earnings` pour le Z-score), plutôt que de renvoyer une approximation.

Pour rendre ces calculs possibles, `backfill_metric.py` a extrait indicateur par
indicateur les nouveaux postes de bilan nécessaires : `cash`, `current_assets`,
`current_liabilities`, `retained_earnings`, `net_debt` (calculé), `working_capital`
(calculé) — chacun avec sa propre recherche + prompt ciblé, ses règles de rejet
anti-piège écrites au fur et à mesure des erreurs trouvées (bugs #15-22 puis
#23-28 ci-dessous).

### 5.9 Architecture distribuée (optionnelle)
Ollama (qwen3.5:9b + bge-m3) peut tourner sur une autre machine du LAN via la
variable d'environnement `OLLAMA_BASE_URL` — configurée dans `backend/.env`.
Sur la machine cible : `setx OLLAMA_HOST 0.0.0.0` (Windows) puis `ollama serve`,
et ouvrir le port 11434 dans le pare-feu. Testé en vrai avec un Ryzen 9 5900X +
RTX 4060 (32 Go) : quelques millisecondes de réseau au-dessus de `localhost`
en LAN, largement compensées par la fin des plantages mémoire côté Mac (Docker
et Ollama se battaient pour la RAM). Chaque `ChatOllama(base_url=...)` du code
lit ce même token, donc un seul changement de config bascule tout le pipeline.

### 5.10 Scraping planifié — `scripts/scrape_market_data_cron.sh`
Un agent `launchd` (macOS, préféré à `crontab` qui exige un accès disque
complet) lance `scrape_market_data` toutes les heures, survit aux redémarrages
(`RunAtLoad: true`). Chaque exécution ajoute une nouvelle ligne `MarketData`
(jamais d'écrasement) : c'est ce qui construit l'historique de prix nécessaire
à une vraie variation jour/jour et à la mini-courbe de la page d'accueil.
Fichier `plist` généré à la volée puis chargé via `launchctl load`.

### 5.11 Frontend — page d'accueil + graphiques interactifs
- **Page d'accueil** (`pages/HomePage.jsx` + `HomePage.css`) — dashboard qui
  agrège l'endpoint `/api/dashboard` (KPI + marché + sources). Design minimaliste
  type Linear/Stripe : police Inter locale (`@fontsource-variable/inter`),
  palette rouge/orange/jaune stricte, thème clair/sombre commuté sur
  `data-theme` du `<html>` (persisté en `localStorage`). CSS scopé sous
  `.home-page` pour ne pas polluer les autres pages.
- **Sélecteur de graphique** — quand une question demande un graphique sans
  préciser le type/couleur, un composant `ChartPicker` (cartes avec aperçu
  SVG) apparaît sous la réponse ; le choix envoie automatiquement un message
  de suivi. La détection "il faut choisir" se fait **côté backend sur les
  vrais appels d'outils** (`views.py::ask_api`), pas sur une balise texte —
  le modèle 9B n'émet pas de marqueur littéral de façon fiable.
- **Graphiques** — 5 types (barres, barres horizontales, courbe, camembert,
  aire), 9 couleurs nommées. Barres et camembert utilisent une rotation de
  palette (une couleur par catégorie) plutôt qu'une couleur unique ; le texte
  à l'intérieur d'une part choisit noir ou blanc automatiquement selon la
  luminosité de cette part (formule WCAG).
- **Lightbox** — clic sur un graphique = agrandissement plein écran, clic
  droit natif pour télécharger. Fermeture par clic hors image ou touche Échap.

---

## 6. Installation & démarrage

```bash
# 1. Infrastructure
docker compose up -d postgres qdrant

# 2. Environnement Python (Python 3.14 via Homebrew)
cd backend
/opt/homebrew/bin/python3.14 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Base de données
python manage.py migrate
python manage.py createsuperuser   # pour l'admin

# 4. Modèles Ollama (locaux)
ollama pull bge-m3          # embeddings
ollama pull qwen3.5:9b      # raisonnement / extraction
ollama pull qwen2.5vl:7b    # vision (diagrammes)

# 5. Collection vectorielle
python manage.py setup_qdrant
```

Config via `backend/.env` (DB, Qdrant, dimensions). Admin Django : `python manage.py
runserver` → http://127.0.0.1:8000/admin/

---

## 7. Commandes disponibles

| Commande | Rôle |
|---|---|
| `python manage.py scrape_reports` | Scrape le site HPS, télécharge les nouveaux PDF |
| `python manage.py scrape_market_data` | Scrape un relevé boursier HPS (cours, capi, P/E, beta...) |
| `python manage.py setup_qdrant` | Crée la collection Qdrant v1 |
| `python manage.py ingest_documents` | Ingestion v1 (obsolète) |
| `python manage.py ingest_v2 [--no-ocr] [--max-new N]` | Ingestion v2 (table-aware) |
| `python manage.py extract_kpi [--skip-done] [--clear-llm]` | Extraction KPI propre (LLM), tous indicateurs en un passage |
| `python manage.py backfill_metric --metric <nom> [--language fr\|en\|all] [--dry-run]` | Ré-extraction CIBLÉE d'UN SEUL indicateur, pour les rapports où il manque |
| `python manage.py clean_kpis [--apply] [--reset]` | Détecte/marque les KPI corrompus (dry-run par défaut) |
| `python manage.py compute_ratios [--clear]` | Calcule EBITDA/ROE/ROA/marges à partir des KPI validés |
| `python manage.py search "<question>" [--years] [--types]` | Test recherche hybride |
| `python manage.py ask "<question>"` | Interroger l'agent unique |
| `python manage.py ask_multi "<question>"` | Interroger le **multi-agent superviseur** |
| `python manage.py build_benchmark [--clear] [--min-year N]` | Construire le benchmark QA |
| `python manage.py evaluate --retriever hybrid\|advanced [--search-all] [--targeted]` | Précision retrieval |
| `python manage.py evaluate_answers [--sample N]` | Answer accuracy bout-en-bout |

**Endpoints API supplémentaires** :
| Endpoint | Rôle |
|---|---|
| `GET /api/dashboard` | Résumé KPI (rapports) + snapshot marché (bourse) + comptages de sources — consommé par la page d'accueil (`HomePage.jsx`). Sépare strictement base/bourse : jamais un chiffre qui mélange les deux sources sans le dire. |

**Scraping planifié (macOS)** : agent `launchd` chargé via
```
launchctl load ~/Library/LaunchAgents/com.hps.scrape-market-data.plist
```
Un nouveau `MarketData` est créé toutes les heures, `RunAtLoad: true` (survit
aux redémarrages du Mac). Voir §5.10.

---

## 8. Décisions techniques & bugs résolus

**Choix structurants :**
- **Django + DRF** (pas FastAPI/Streamlit) — pour un futur frontend React custom.
- **PostgreSQL + Qdrant** (pas une seule base) — structuré vs vectoriel séparés.
- **RAG plutôt que fine-tuning** — données évolutives (nouveaux rapports/an) + sources
  traçables.
- **Modèles locaux (Ollama)** — souveraineté des données (les rapports ne sortent pas).
- **Retriever comme source des chiffres** — plus auditable qu'une table brute.
- **Extraction KPI offline (Pydantic+LCEL)** — données propres construites une fois.

**Bugs réels rencontrés & corrigés (utile pour le rapport de stage) :**
1. Regex de classification trop stricte ("Annual Financial Report 2019" ignoré).
2. Colonne `ScrapingLog.status` trop courte pour les messages d'erreur réseau.
3. Crash mémoire sur gros batch d'ingestion → traitement par lots + processus neufs.
4. Dépassement numérique (colonnes de tableau fusionnées) → garde-fou sur la longueur.
5. Crash natif (segfault) de l'OCR sur certains PDF → option `--no-ocr`.
6. "Total Passif" ≠ Liabilities (équation du bilan) → mapping corrigé.
7. Tableaux aplatis en texte illisible → **ingestion v2 table-aware** (correction racine).
8. Modèle 9B qui déforme les chiffres en synthèse → vérification citation↔valeur (code).
9. `.env` écrasant le défaut de collection → bascule explicite vers v2.

---

## 9. État actuel & limites connues

### ✅ Fonctionnel
- Scraping (52 docs), ingestion v2 (tableaux structurés + métadonnées), extraction KPI
  propre, recherche hybride v2, retriever avancé (fusion+rerank+MMR), agent unique et
  **multi-agent superviseur** (Financial + Document + Chart), **couche d'évaluation**
  (benchmark QA + précision retrieval + answer accuracy), traçabilité complète.

### 📊 Évaluation (benchmark : 58 questions quantitatives + 6 qualitatives)
Précision retrieval (mode réaliste `--search-all --targeted`, k=5) :

| | hybrid | advanced |
|---|---|---|
| Quantitatif — P@1 / P@3 / MRR | 68.2% / 97.7% / 0.822 | **81.0% / 100% / 0.894** |
| Qualitatif — P@5 / MRR | 66.7% / 0.367 | 33.3% / 0.200 |

→ Le retriever avancé **gagne nettement sur le chiffré** mais **dégrade le qualitatif**
(query-fusion sur-fusionne des sujets présents chaque année). D'où le **routage du
multi-agent** : advanced+ciblé pour l'Agent Financier, hybrid pour l'Agent Documentaire.
*(Nuance : n=6 pour le qualitatif → peu fiable statistiquement. Le P@1 quantitatif a
reculé de 87,3% à 81,0% après extension du benchmark de 44 à 58 questions — attendu,
pas une régression : les 14 questions ajoutées portent sur les KPI de bilan
[dettes/actifs/cash flow] qui étaient justement les plus durs à retrouver, d'où le
travail de backfill ciblé ci-dessous.)*

Answer accuracy (multi-agent, échantillon de 15 questions couvrant les KPI de bilan
fraîchement backfillés) : **15/15 = 100%**.

### ⚠️ Limites honnêtes
- **Qualité des KPI de bilan — largement corrigée** : l'évaluation avait révélé que
  `actifs` / `dettes` / `capitaux propres` étaient largement corrompus (confusion
  "Total Passif" = total actif, valeurs aberrantes). Deux passages de correction :
  (1) `clean_kpis.py` durci — détection de libellés partiels ("actif circulant",
  "passif circulant", "actif immobilisé") même collés sans espace, vérification
  citation↔valeur, bande de plausibilité sur la magnitude — puis (2) ré-extraction
  CIBLÉE indicateur par indicateur (`backfill_metric.py`, §5.3) plutôt qu'en bloc,
  avec des garde-fous anti-piège écrits au fur et à mesure des erreurs trouvées
  (bugs #15-22 ci-dessus). Couverture (sur 19 rapports annuels FR) : `liabilities`
  1→8/19, `assets` 2→4/19, `cash_flow` 2→4/19, `equity` 12→17/19, `revenue`
  11→16/19, `ebit` 5→10/19. Les années encore manquantes ont été laissées vides
  intentionnellement (aucune valeur certaine trouvée) plutôt que remplies par
  approximation.
- **EV/EBITDA et score Altman Z toujours indisponibles** : `liabilities` couvre la
  dette financière brute, mais ces deux calculs ont besoin en plus de la trésorerie,
  du fonds de roulement (actif circulant − passif circulant) et des réserves —
  aucun des trois n'est encore un indicateur extrait.
- **Fiabilité de l'agent (LLM 9B)** : les outils sont déterministes et corrects, mais
  l'agent qwen 9B **choisit parfois le mauvais outil ou la mauvaise ligne** et **varie
  d'un run à l'autre** (ex. un même appel d'extraction peut renvoyer une valeur à un
  passage et "incertain" au suivant — observé plusieurs fois pendant le backfill).
  Contre-mesure : `compare_metric_tool`, qui verrouille le chemin multi-années en
  code plutôt que de laisser l'agent recomposer le raisonnement.
- **Nuance société-mère / consolidé** : parfois ambiguë ("résultat net part du groupe"
  vs "résultat net consolidé total").
- **Lecture des diagrammes** : chiffres écrits capturés, sémantique visuelle pure non
  → modèle vision prévu.

### 🐛 Bugs corrigés pendant l'évaluation (utile pour le rapport)
10. `financial_series_tool` cherchait dans les passages narratifs → **recherche ciblée**
    sur les sections d'états financiers.
11. Appel d'extraction sans `num_ctx` → contexte des tableaux tronqué, LLM sortant `{"`
    vide → **`num_ctx=8192` + passages plafonnés**.
12. JSON du LLM enrobé de ```` ```json ```` non nettoyé → chiffres corrects silencieusement
    jetés → **strip des balises markdown** (mirroir de `retrieval._paraphrase`).
13. `calculator_tool` CAGR faux sur 2 valeurs (déduisait les périodes de `len-1`=1) →
    **paramètre explicite `periods`** (nombre d'années).
14. `clean_kpis` (nettoyage automatique des KPI) : le résultat net 2025
    (105 777 740 MAD, correctement extrait) était marqué `reliable=False` par un
    ancien passage de nettoyage, avec une bande de tolérance plus étroite que
    l'actuelle — jamais rejoué après l'élargissement des seuils. Repéré en
    comparant le P/E recalculé (58,83) au P/E de la source boursière (41,88) :
    l'écart venait de ce flag obsolète, pas d'une erreur de calcul. Revérifié
    (croissance 2024→2025 = 40,5%, cohérente avec le rapport et avec le résultat
    net externe) puis réactivé manuellement.

### 🐛 Bugs trouvés pendant le backfill ciblé des KPI de bilan (`backfill_metric.py`)
Chaque bug ci-dessous a été trouvé en lisant individuellement la citation de
CHAQUE valeur candidate avant de l'écrire — pas en faisant confiance au fait
que l'extraction "avait l'air plausible" :

15. Libellés de tableau collés sans espace (`"ACTIFCIRCULANT"` au lieu de
    `"actif circulant"`) — passaient au travers du filtre `clean_kpis`, qui
    cherchait la version avec espace. **Corrigé dans `clean_kpis.py` aussi**,
    pas seulement dans le nouveau script (le trou existait dans le filet de
    sécurité général).
16. Une valeur "actifs" citait littéralement *"5.149.828 **euros**"*, écrite
    telle quelle en MAD sans conversion (~5,1 Md MAD, invraisemblable) →
    garde-fou devise ajouté (`_CURRENCY_TRAP`).
17. `"Actif Immobilisé"` (immobilisations seules) et `"Produits d'Exploitation"`
    (chiffre d'affaires + autres produits, PAS le résultat) confondus
    respectivement avec le total des actifs et l'EBIT — deux ans où l'EBIT
    "extrait" valait 10× l'ordre de grandeur historique.
18. `"Capacité d'autofinancement"` et `"Fonds de roulement"` — deux notions
    comptables réelles mais différentes du flux de trésorerie d'exploitation
    — confondues avec `cash_flow`.
19. Une citation disait explicitement *"une **perte** nette consolidée de
    KMAD 47 527"* mais le modèle renvoyait la valeur en **positif** (signe
    perdu) → rejeté plutôt que corrigé automatiquement (mieux vaut une année
    manquante qu'un bénéfice qui était en réalité une perte).
20. Bande de plausibilité de `clean_kpis` comparée sur la valeur signée, pas
    sa magnitude — un EBIT négatif légitime (perte d'exploitation réelle de
    -13,3M en 2011) aurait été rejeté à tort → comparaison sur `abs(valeur)`.
21. Le modèle renvoie parfois `"page": "p.30"` (texte) au lieu de `30`
    (entier) — aurait fait échouer l'écriture dans le champ entier de la base
    → coercition sécurisée avant écriture.
22. Le pipeline d'extraction original (`extract_kpi.py`) n'avait aucun repli
    quand le LLM omettait le numéro de page : une valeur par ailleurs
    correcte et sourcée était rejetée pour "preuve incomplète" à cause de
    cette seule métadonnée manquante → repli sur la page du chunk source
    (même logique que `financial_series_tool`).

### 🐛 Bugs trouvés pendant l'extension EV/EBITDA + Z-score et la construction de l'Accueil
23. **CA 2023 faux depuis le début du projet** (808,6 M au lieu de 1,19 Md) :
    la citation extraite disait littéralement *"of which regular revenue &
    recurring revenue"* — un **sous-ensemble** du CA total, jamais le total.
    Distordait silencieusement la marge nette 2023 (12,36% affiché → vraie
    valeur 8,39%) et toute comparaison year-over-year touchant 2023.
    Corrigé + règle générale ajoutée dans `clean_kpis.py` (`ofwhich`/`dont`
    sur les lignes `revenue`) et dans `backfill_metric.py`.
24. **Bug de routage `_METRIC_KEYWORDS`** (répétition du bug historique) :
    les nouveaux indicateurs `cash`, `working_capital`, `current_assets`,
    `retained_earnings`, `net_debt` n'étaient dans aucune liste de mots-clés
    de routage, donc "trésorerie disponible en 2022" ou "fonds de roulement"
    tombaient dans la mauvaise branche. Aussi, "actif circulant" et "passif
    circulant" devaient précéder "actif"/"passif" dans la liste (règle
    substring-first déjà documentée). Corrigé.
25. **ROE 2024 renvoyait un texte d'intention au lieu d'un chiffre**
    (reproductible 3/3) : l'agent expliquait la formule du ROE en prose au
    lieu d'appeler l'outil. Prompt renforcé : interdiction explicite
    d'expliquer une formule de ratio, appel direct à `financial_series_tool`
    qui renvoie le ratio déjà calculé.
26. **"Produits d'Exploitation" confondu avec "Résultat d'Exploitation"**
    pour EBIT : 728M et 1,19Md cités comme EBIT alors que l'historique
    tourne à 30-150M → rejet dans `backfill_metric.py`.
27. **Régression React `submit()`** : le bouton "Demander" passait l'événement
    de clic comme premier argument à la fonction, qui tentait `.trim()` sur un
    `MouseEvent`. Cassait toute soumission de question, y compris depuis le
    Chat. Trouvé en testant l'app dans un vrai navigateur (Playwright), pas
    en lisant le code.
28. **`ChatPage` démonté à la navigation** : passer de Chat à Documents
    pendant qu'une réponse générait détruisait l'état du composant, la
    réponse arrivait à un composant inexistant et était silencieusement
    perdue. Corrigé : les deux pages restent montées en permanence, seul
    `display` change (`none`/`contents`).
29. **Cache Docker/Ollama saturant la mémoire du Mac** (24 Go) — cause racine
    de nombreuses tâches tuées par le système au fil de la session. Résolu
    par l'architecture distribuée (§5.9) : Ollama tourne sur un desktop
    dédié via `OLLAMA_BASE_URL`, plus aucune contention mémoire côté Mac.

### 🐛 Bugs trouvés en construisant la page d'accueil
30. **`.home-page { max-width: 1240px }` résiduel** de l'ancien design encore
    présent dans `App.css` après le redesign : contraignait le contenu à
    ~1170px même sur un écran ultra-large de 2560px, laissant ~1000px de
    vide à droite. Trouvé en mesurant la chaîne DOM avec Playwright (pas
    à l'œil). Ancien bloc CSS entièrement supprimé, tout le style Home
    isolé dans `HomePage.css` scopé sous `.home-page`.
31. **Balise `[[CHART_CHOICE_NEEDED]]` jamais émise de façon fiable** par
    qwen3.5:9b (0/3 essais) malgré l'instruction explicite dans le prompt —
    faiblesse connue des petits modèles pour du texte littéral. Remplacée
    par une détection **côté code** basée sur les vrais appels d'outils
    (`views.py::ask_api` : chart demandé + aucun `chart_tool` appelé =
    afficher le sélecteur).

---

## 10. Roadmap

**P1 — exigé par le sujet :**
- [x] Benchmark d'évaluation (Q&A ground-truth : accuracy + retrieval precision + MRR)
      → commandes `build_benchmark`, `evaluate`, `evaluate_answers`
- [x] **Nettoyer / ré-extraire les KPI de bilan** (`clean_kpis.py` durci +
      `backfill_metric.py` indicateur par indicateur — cf. bugs #15-22).
      Couverture largement améliorée, pas totale (années sans valeur certaine
      laissées vides intentionnellement).
- [x] Interface de chat (frontend React — sources, preview PDF, conversations)
- [x] **Page d'accueil** (`HomePage.jsx`) — dashboard KPI+marché+sources,
      thème clair/sombre, Inter local, palette rouge/orange/jaune stricte (§5.11)
- [x] **Mise à jour automatique du scraping boursier** (launchd, horaire, §5.10)
- [x] Documentation technique (ce README + artifact d'architecture)
- [x] **EV/EBITDA disponible** (§5.8) — via extraction ciblée de `cash`,
      `current_assets`, `current_liabilities` + calculs `net_debt` et
      `working_capital`. **Z-score toujours partiel** : `retained_earnings`
      isolé dans seulement 2 rapports, aucune année ne réunit encore les 7
      composants requis — l'outil dit précisément quoi manque plutôt qu'approximer.

**P2 — multi-agent (en cours) :**
- [x] Orchestrateur superviseur (LangGraph, specialists-as-tools) + Financial Agent +
      Document Agent + Chart → commande `ask_multi`
- [x] Outil composite `compare_metric_tool` (verrouille le chemin multi-années fiable)
- [x] Donnée de marché boursière (`market_data_tool`, scraping stockanalysis.com) —
      P/E, capitalisation, beta, dividende (§5.6)
- [x] **`valuation_tool` (EV/EBITDA + Z-score)** (§5.8)
- [x] **Architecture distribuée** — Ollama sur machine dédiée via `OLLAMA_BASE_URL` (§5.9)
- [x] **Graphiques interactifs** — sélecteur type+couleur, 5 types, lightbox (§5.11)
- [ ] Comparer answer accuracy agent unique vs multi-agent sur benchmark nettoyé
- [x] MMR + re-ranking dans le retriever (`search_advanced`)
- [ ] Vision Agent (qwen2.5vl pour les diagrammes)
- [x] Mémoire de conversation (multi-tours, `Conversation`/`AgentInteraction`)

**P3 — vision produit :**
- [ ] Génération de rapports (Word/PDF) — Report Agent
- [ ] Génération de présentations (PPTX) — Presentation Agent
- [ ] Intégration Power BI
- [ ] Frontend React complet

**Optimisations :**
- [ ] Re-ranking (cross-encoder), cohérence temporelle des KPI, containerisation Django,
  observabilité (LangSmith), streaming des réponses, nettoyage collection v1.

---

*Projet développé en local sur Mac M4 Pro (Metal/MPS). Tous les traitements IA sont
exécutés sans dépendance cloud.*
