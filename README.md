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
- [ ] Mise à jour automatique (scraper planifié via cron)
- [x] Documentation technique (ce README + artifact d'architecture)
- [ ] **EV/EBITDA + score Altman Z** — bloqués : il manque encore la trésorerie,
      le fonds de roulement (actif circulant − passif circulant) et les réserves
      comme indicateurs extraits (`liabilities` actuel = dette financière brute,
      pas nette). Prochaine étape de backfill ciblé.

**P2 — multi-agent (en cours) :**
- [x] Orchestrateur superviseur (LangGraph, specialists-as-tools) + Financial Agent +
      Document Agent + Chart → commande `ask_multi`
- [x] Outil composite `compare_metric_tool` (verrouille le chemin multi-années fiable)
- [x] Donnée de marché boursière (`market_data_tool`, scraping stockanalysis.com) —
      P/E, capitalisation, beta, dividende (§5.6)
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
