Lis l'image de la page <<PAGE>> du rapport annuel HPS <<YEAR>> et extrais uniquement `<<METRIC>>` pour l'exercice <<YEAR>>, au niveau consolidé.

Définition exacte : <<DESCRIPTION>>

- Exige une ligne portant explicitement le concept demandé.
- Refuse une sous-ligne, une variation, une filiale, des comptes sociaux, une autre année ou une colonne comparative.
- Dans un tableau, prends la colonne Net/Total appropriée de <<YEAR>>, jamais Gross ou une année précédente.
- La citation recopie une ligne visible contenant le nombre. Si la ligne ou la valeur n'est pas certaine, retourne `value_mad: null`.
- Le texte suivant est seulement un indice à vérifier dans l'image : <<TEXT_HINT>>

Réponds uniquement avec ce JSON :
{"metric":"<<METRIC>>","year":<<YEAR>>,"value_mad":null,"unit":"MAD","page":<<PAGE>>,"quote":"","confidence":"low"}
