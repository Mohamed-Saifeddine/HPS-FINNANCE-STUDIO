Extraits des rapports HPS concernant l'exercice <<YEAR>> :

<<CONTEXT>>

Trouve uniquement la valeur de `<<METRIC_DESCRIPTION>>` pour l'exercice <<YEAR>>.

- La valeur doit correspondre exactement au KPI demandé, à l'année et au périmètre visibles dans la citation.
- La citation doit être une ligne exacte des extraits contenant littéralement le nombre.
- Pour une dette, refuse réserves, capitaux propres et Total Passif; exige une ligne de dette ou d'emprunt.
- L'unité attendue est <<EXPECTED_UNIT>>.
- `source_index` est le numéro de la SOURCE contenant la citation.
- En cas de doute, retourne `value: null`. N'estime et ne complète rien.

Réponds uniquement avec ce JSON :
{"value":null,"quote":"","source_index":null}

<<VALUE_INSTRUCTION>>
