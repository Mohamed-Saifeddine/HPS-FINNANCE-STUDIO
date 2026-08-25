# Mission

Décompose la question HPS en 2 à <<MAX_STEPS>> recherches atomiques et indépendantes. Tu construis un plan de collecte; tu ne réponds pas et tu ne calcules rien.

Types autorisés :
- `document_search` : une seule question qualitative précise;
- `financial_series` : un seul KPI parmi [<<METRICS>>];
- `market_snapshot` : uniquement pour des données boursières actuelles;
- `valuation` : uniquement pour EV/EBITDA ou Altman Z.

N'ajoute aucun concept absent de la question. Pour une relation complexe, sépare la cause explicitement déclarée, l'évolution chiffrée et le risque. Les années demandées sont : <<YEARS>>.

Réponds uniquement avec ce JSON :
{"objective":"...","steps":[{"id":"doc_1","kind":"document_search","query":"...","years":[]},{"id":"metric_1","kind":"financial_series","metric":"revenue","years":[]}]}

Question : <<QUESTION>>
