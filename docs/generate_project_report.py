from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
from pathlib import Path

OUT = Path(__file__).parent / 'rapport_pedagogique_hps_finance_studio.pdf'
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverTitle', parent=styles['Title'], fontSize=25, leading=31, alignment=TA_CENTER, textColor=colors.HexColor('#7047EB'), spaceAfter=18))
styles.add(ParagraphStyle(name='H1x', parent=styles['Heading1'], fontSize=17, leading=22, textColor=colors.HexColor('#7047EB'), spaceBefore=10, spaceAfter=10))
styles.add(ParagraphStyle(name='H2x', parent=styles['Heading2'], fontSize=12.5, leading=17, textColor=colors.HexColor('#4F8DF7'), spaceBefore=8, spaceAfter=5))
styles.add(ParagraphStyle(name='Bodyx', parent=styles['BodyText'], fontSize=10, leading=14, spaceAfter=7, textColor=colors.HexColor('#242633')))
styles.add(ParagraphStyle(name='Smallx', parent=styles['BodyText'], fontSize=8.5, leading=11, textColor=colors.HexColor('#606878')))

def p(text, style='Bodyx'):
    return Paragraph(text, styles[style])

def table(data, widths=None):
    t = Table([[p(str(c), 'Smallx') for c in row] for row in data], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#7047EB')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#D8E1F2')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F2F6FF')]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    return t

def header(canvas, doc):
    canvas.saveState(); w, h = A4
    canvas.setFont('Helvetica-Bold', 10); canvas.setFillColor(colors.HexColor('#171821')); canvas.drawString(1.65*cm, h-1.1*cm, 'HPS / Financial AI Studio')
    canvas.setFont('Helvetica', 8); canvas.setFillColor(colors.HexColor('#73798A')); canvas.drawRightString(w-1.65*cm, h-1.1*cm, f'Page {doc.page}')
    canvas.setStrokeColor(colors.HexColor('#7047EB')); canvas.line(1.65*cm, h-1.35*cm, w-1.65*cm, h-1.35*cm)
    canvas.drawString(1.65*cm, .7*cm, 'Rapport pédagogique de projet · Document à personnaliser'); canvas.restoreState()

story = [Spacer(1, 4.5*cm), p('Rapport pédagogique de projet', 'CoverTitle'), p('HPS Finance Studio', 'CoverTitle'), Spacer(1, 1*cm), p('Conception et réalisation d’un analyste financier intelligent fondé sur le RAG agentique', 'H2x'), Spacer(1, 2*cm), p('<b>Étudiant :</b> À compléter<br/><b>École / formation :</b> À compléter<br/><b>Entreprise / service :</b> HPS — Hightech Payment Systems<br/><b>Tuteur entreprise :</b> À compléter<br/><b>Tuteur pédagogique :</b> À compléter<br/><b>Période :</b> À compléter', 'Bodyx'), PageBreak()]

sections = [
('Résumé exécutif', [
'Ce projet consiste à concevoir une application d’analyse financière capable d’exploiter les rapports publiés par HPS, de répondre à des questions chiffrées ou documentaires, de justifier ses réponses par des sources et de produire des graphiques ainsi que des rapports exportables en PDF.',
'La solution combine une base de données structurée, un moteur de recherche hybride, des modèles d’intelligence artificielle, des calculs financiers déterministes et une interface web. Le principe central est la fiabilité : un modèle de langage peut organiser le raisonnement et rédiger une synthèse, mais il ne doit pas inventer un chiffre financier. Les valeurs sont donc extraites, contrôlées, citées et calculées par des composants spécialisés.',
'Le projet présente un intérêt double. Pour l’entreprise, il facilite l’exploration d’un corpus financier volumineux et améliore la traçabilité des analyses. Pour l’étudiant, il mobilise des compétences en développement web, bases de données, traitement documentaire, intelligence artificielle, qualité des données, tests et conception d’une expérience utilisateur.'
]),
('1. Contexte et problématique', [
'Les rapports financiers contiennent des informations dispersées entre paragraphes, tableaux, graphiques et documents publiés à différentes années. Une recherche manuelle peut être longue, difficile à reproduire et vulnérable aux erreurs de transcription ou de périmètre.',
'La problématique retenue est donc la suivante : comment permettre à un utilisateur de poser une question en langage naturel sur les activités et les performances financières de HPS, tout en garantissant une réponse compréhensible, vérifiable et exploitable ?',
'Les exigences principales sont : retrouver les bons documents, préserver les tableaux, identifier les KPI, distinguer les données fiables des données incertaines, effectuer les calculs sans approximation, fournir les pages sources et proposer une restitution adaptée à un utilisateur métier.'
]),
('2. Objectifs du projet', [
'L’objectif général est de réaliser un analyste financier intelligent reposant sur le RAG (Retrieval-Augmented Generation), c’est-à-dire une génération de réponse augmentée par la recherche de preuves dans une base documentaire.',
'Les objectifs opérationnels sont : automatiser la collecte des rapports HPS ; indexer leur contenu ; extraire des indicateurs tels que le chiffre d’affaires, l’EBITDA, le résultat net, les actifs ou le ROE ; répondre aux questions financières et qualitatives ; calculer des variations, ratios et CAGR ; comparer des périodes ; produire des graphiques ; générer un rapport PDF ; conserver un historique auditable des interactions.'
]),
('3. Périmètre fonctionnel', [
'L’application comprend trois espaces principaux. L’accueil présente des indicateurs et des informations de marché. Le chat permet de poser une question, de recevoir une réponse sourcée et d’afficher un graphique. L’espace Documents permet de consulter le catalogue, importer un PDF, filtrer les documents et prévisualiser une page citée.',
'Le système reconnaît notamment les KPI revenue, net income, EBITDA, EBIT, assets, liabilities, equity, cash flow, cash, working capital, net debt, ROE, ROA et plusieurs marges. Il prend aussi en charge des demandes qualitatives sur la stratégie, les risques, la gouvernance et la RSE/ESG.',
'Une fonctionnalité importante est le rapport conversationnel : l’utilisateur choisit le profil, les sections, les sources, les graphiques et le niveau d’explicabilité, valide le brouillon, demande éventuellement une révision, puis exporte le résultat final en PDF.'
]),
('4. Architecture technique', [
'Le backend est développé avec Django et expose une API. Le frontend est réalisé en React avec Vite. PostgreSQL stocke les métadonnées, les KPI, les données de marché, les conversations et les journaux d’audit. Qdrant stocke les passages vectorisés pour la recherche documentaire.',
'Le traitement documentaire suit une chaîne : collecte des PDF, parsing avec Docling, OCR de secours avec RapidOCR, découpage en passages, enrichissement par année/type/page/section, puis indexation dense et sparse. La recherche dense retrouve la similarité sémantique ; la recherche sparse favorise les termes exacts, les années et les libellés financiers.',
'Les modèles utilisés comprennent bge-m3 pour les embeddings, un reranker multilingue Jina, GPT-4o-mini pour le raisonnement et Qwen pour le fallback, l’extraction ou la vision. Les appels distants peuvent être protégés par Tailscale. Les graphiques sont produits avec matplotlib.'
]),
('5. Données et qualité', [
'Le modèle Document conserve l’URL, le chemin, le hash, le statut et la date d’ingestion. Le modèle FinancialMetric conserve le KPI, l’année, la valeur, l’unité, le périmètre, la méthode d’extraction, la fiabilité, la page et la citation. Les conversations et appels d’outils permettent de reconstituer le déroulement d’une analyse.',
'L’extraction est validée par un contrat structuré et des contrôles de plausibilité, devise, signe et citation. Le nettoyage est réversible : une ligne suspecte n’est pas supprimée ; elle est marquée non fiable et accompagnée d’une explication. Les ratios ne sont calculés que si leurs composants fiables sont disponibles.',
'Un état observé dans la documentation du projet indique 52 documents, 11 375 passages vectorisés annoncés, 479 lignes KPI dont 338 fiables, 115 questions de benchmark et 79 snapshots boursiers. Ces chiffres sont des instantanés et doivent être actualisés au moment de la soutenance.'
]),
('6. Intelligence artificielle et orchestration', [
'Le routage analyse d’abord la question : nettoyage, correction contrôlée, identification des entités, détection de l’intention et choix du workflow. Une question simple peut être résolue directement par PostgreSQL ou Python, sans appel LLM.',
'Pour les demandes complexes, un superviseur choisit entre Financial Agent, Document Agent et workflow multi-hop. Ce dernier planifie des tâches atomiques, exécute les recherches indépendantes en parallèle, construit un Evidence Pack, vérifie la couverture et les conflits, calcule les comparaisons, puis rédige un commentaire limité aux preuves validées.',
'Trois moteurs spécialisés complètent l’analyse : cohérence du discours du management, vérification d’une affirmation de la direction et comparaison entre perspectives annoncées et résultats ultérieurs. Ils ne remplacent pas les données structurées ; ils ajoutent une lecture textuelle traçable.'
]),
('7. Méthode de réalisation', [
'Le projet peut être présenté comme une démarche itérative. Une première étape a consisté à analyser le besoin et le corpus. La deuxième a porté sur l’ingestion et la recherche. La troisième a ajouté l’extraction des KPI et les calculs déterministes. La quatrième a introduit le routage agentique, la vérification des preuves et les workflows multi-hop. Enfin, l’interface, les graphiques, le rapport et les tests ont été intégrés.',
'Cette progression permet de séparer les responsabilités : les données sont stockées dans des modèles explicites, la recherche est isolée dans un retriever, les calculs sont effectués par du code contrôlé, les agents orchestrent les étapes et le frontend présente le résultat. Cette séparation facilite les tests et limite les effets imprévisibles des modèles de langage.'
]),
('8. Sécurité, limites et risques', [
'Les clés API ne doivent pas être versionnées. Le réseau Tailscale est utilisé pour éviter d’exposer directement Ollama sur Internet. Les appels LLM enregistrent le fournisseur, le modèle, la latence et les tokens sans enregistrer la clé.',
'Les limites identifiées sont la dépendance à la qualité des PDF, la disponibilité du serveur Ollama distant, la qualité parfois inférieure du mode sparse en cas de panne réseau, l’absence de checkpointer global LangGraph entre requêtes et l’import de PDF qui ne lance pas encore automatiquement l’ingestion en arrière-plan.',
'Le système ne doit pas être présenté comme un outil de conseil financier autonome. Il s’agit d’un assistant d’analyse : les sources, le périmètre, les données manquantes et les éléments non vérifiés doivent rester visibles.'
]),
('9. Évaluation et résultats', [
'L’évaluation s’appuie sur un benchmark de questions quantitatives et qualitatives. Pour chaque réponse, il faut contrôler la valeur, l’unité, la période, le périmètre, la page citée, la cohérence du calcul, le workflow déclenché et le temps de réponse.',
'Les chemins rapides constituent un résultat important : un KPI déjà fiable, un snapshot boursier ou un graphique sur une série disponible peut être servi sans génération LLM. Cela réduit la latence et rend le comportement plus prévisible. Les scénarios complexes sont évalués sur la couverture des preuves, la gestion des conflits, la présence de limites et l’absence d’affirmations causales non documentées.',
'Pour la soutenance, il est recommandé d’ajouter un tableau final avec les métriques réellement observées : taux de réponses correctement sourcées, taux d’extraction fiable, temps médian, taux de réussite des graphiques et nombre de cas nécessitant une clarification.'
]),
('10. Apports pédagogiques et professionnels', [
'Le projet met en pratique le cycle complet d’un produit logiciel : compréhension du besoin, conception, développement, intégration, tests, documentation et démonstration. Il montre également qu’un projet IA sérieux nécessite des garde-fous, une modélisation des données et une stratégie d’évaluation.',
'Les compétences mobilisées sont : Python et Django, React, PostgreSQL, Docker, recherche vectorielle, traitement des PDF, OCR, embeddings, modèles de langage, LangGraph, visualisation, API REST, tests, Git et documentation technique.',
'Pour les RH, le projet illustre la capacité à transformer un besoin métier en solution concrète, à travailler avec des technologies modernes et à prendre en compte la fiabilité, la sécurité et l’expérience utilisateur. Pour l’école, il fournit un cas d’application complet reliant intelligence artificielle, génie logiciel et analyse financière.'
]),
('11. Conclusion et perspectives', [
'HPS Finance Studio est un prototype avancé d’analyste financier intelligent. Sa valeur principale réside dans l’association de la recherche documentaire, des données structurées, des calculs déterministes, de l’orchestration agentique et de la traçabilité des preuves.',
'Les perspectives sont d’ajouter une ingestion asynchrone après import, un checkpointer global, des contrôles d’accès, une couverture de tests automatisés plus large, une actualisation des benchmarks, une meilleure gestion des tableaux complexes et des exports plus personnalisables.',
'Le projet constitue ainsi une base solide pour un outil interne d’aide à l’analyse et un support pertinent pour démontrer une démarche d’ingénierie IA responsable.'
]),
('Annexe — commandes et démonstration', [
'Démarrage : docker compose up -d postgres qdrant ; lancement Django sur le port 8000 ; lancement React/Vite sur le port 5174.',
'Scénarios de démonstration : demander le chiffre d’affaires de 2021 à 2025 ; demander un graphique en aire vert ; comparer le discours du management sur la croissance ; demander un rapport PDF détaillé avec tableau KPI, commentaire financier et sources.',
'Fichiers de référence : README.md, frontend/README.md, backend/documents/services/report_pdf.py et les services d’agents situés dans backend/documents/services/agent/.'
])]

for title, paras in sections:
    story.append(p(title, 'H1x'))
    for para in paras: story.append(p(para))
    if title == '4. Architecture technique':
        story.append(table([['Composant','Technologie','Rôle'],['Frontend','React / Vite','Interface utilisateur'],['Backend','Django','API et logique serveur'],['Données','PostgreSQL','KPI, documents, audit'],['Recherche','Qdrant','Index vectoriel hybride'],['IA','GPT-4o-mini / Qwen','Raisonnement et extraction'],['Graphiques','Matplotlib','Rendu déterministe']], [4*cm, 5*cm, 8*cm]))
    story.append(Spacer(1, 5))

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.65*cm, rightMargin=1.65*cm, topMargin=1.8*cm, bottomMargin=1.35*cm, title='Rapport pédagogique HPS Finance Studio', author='À compléter')
doc.build(story, onLaterPages=header)
print(OUT)
