Lis l'image de la page <<PAGE>> du rapport annuel HPS <<YEAR>> et extrais uniquement le total des actifs consolidés du groupe pour l'exercice <<YEAR>>.

- Refuse l'actif circulant, Total Passif, une filiale, les comptes sociaux et toute autre année.
- Si plusieurs colonnes existent, prends la colonne Net de <<YEAR>>, jamais Gross, amortissements ou la colonne comparative.
- La citation recopie une ligne visible contenant le nombre. Si elle n'est pas lisible exactement, retourne une citation vide et une confiance faible.
- Le texte suivant est seulement un indice à vérifier dans l'image : <<TEXT_HINT>>

Réponds uniquement avec ce JSON :
{"metric":"assets","year":<<YEAR>>,"value_mad":null,"unit":"MAD","page":<<PAGE>>,"quote":"","confidence":"low"}
