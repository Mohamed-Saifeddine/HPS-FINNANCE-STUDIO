from pathlib import Path
import re

src = Path('/tmp/hpsrag.txt').read_text(encoding='utf-8')
lines = src.splitlines()

def esc(s):
    s = s.replace('\\', r'\textbackslash{}')
    for a, b in [('&', r'\&'), ('%', r'\%'), ('$', r'\$'), ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}')]:
        s = s.replace(a, b)
    return s.replace('ﬁ', 'fi').replace('ﬀ', 'ff').replace('ﬂ', 'fl').replace('ﬃ', 'ffi').replace('ﬄ', 'ffl').replace('œ', r'\oe{}')

def heading(line):
    m = re.match(r'^(\d+)\.(\d+)\.(\d+)\s+(.+)$', line)
    if m: return r'\subsubsection{%s}' % esc(m.group(4))
    m = re.match(r'^(\d+)\.(\d+)\s+(.+)$', line)
    if m: return r'\section{%s}' % esc(m.group(3))
    m = re.match(r'^(\d+)\s+(.+)$', line)
    if m and len(m.group(2)) > 4: return r'\section{%s}' % esc(m.group(2))
    return None

drop = ('HPS FINANCE STUDIO · RAPPORT PFA', 'EMSI — 4IIR', 'HPS Finance Studio · Rapport PFA')
chapter_titles = {'Présentation du cadre de projet', 'Spécification des besoins', 'Conception du système', 'Réalisation du système'}
start = next((i for i, x in enumerate(lines) if x.strip() == 'INTRODUCTION GÉNÉRALE'), 0)
lines = lines[start:]
clean = []
pending_chapter = None
for line in lines:
    line = line.replace('\u00a0', ' ').strip()
    if not line or re.match(r'^HPS FINANCE STUDIO\s*·\s*RAPPORT PFA', line, re.I) or re.match(r'^EMSI\s*—\s*4IIR$', line) or line == '\x0c':
        clean.append('')
        continue
    if re.match(r'^\d{2}$', line):
        continue
    mch = re.match(r'^CHAPITRE\s+(\d+)$', line, re.I)
    if mch:
        pending_chapter = mch.group(1)
        continue
    if pending_chapter and not line.startswith('Figure ') and not line.startswith('Tableau '):
        clean.append(f'Chapitre {pending_chapter} : {line}')
        pending_chapter = None
        continue
    if line in chapter_titles:
        continue
    if line in ('TABLE DES MATIÈRES', 'LISTE DES FIGURES', 'LISTE DES TABLEAUX'):
        continue
    if line.startswith('Figure ') or line.startswith('Tableau '):
        clean.append(r'\par\medskip\noindent\textbf{' + esc(line) + r'}\par\medskip')
    elif line.startswith('›'):
        clean.append('ITEM ' + line.lstrip('› ').strip())
    else:
        clean.append(line)

body = []
para = []
in_tree = False
for line in clean:
    if line.startswith('Annexe C :'):
        in_tree = True
    if in_tree and line and not line.startswith('Annexe D :'):
        if line.startswith('ITEM '):
            continue
        if line.startswith('Annexe C :'):
            if para: body.append(esc(' '.join(para))); para=[]
            body.append(r'\section{Arborescence du projet}\begin{verbatim}')
            continue
        if line.startswith('├') or line.startswith('└') or line.startswith('│') or line.startswith('  '):
            body.append(line)
            continue
    if in_tree and line.startswith('Annexe D :'):
        body.append(r'\end{verbatim}')
        in_tree = False
    mchapter = re.match(r'^Chapitre\s+(\d+)\s*:\s*(.+)$', line, re.I)
    if mchapter and not in_tree:
        if para: body.append(esc(' '.join(para))); para=[]
        body.append(r'\chapter{%s}' % esc(mchapter.group(2)))
        continue
    if re.match(r'^Annexe [ABD] :', line) and not in_tree:
        if para: body.append(esc(' '.join(para))); para=[]
        body.append(r'\chapter*{%s}\addcontentsline{toc}{chapter}{%s}' % (esc(line), esc(line)))
        continue
    if line.upper() == 'INTRODUCTION GÉNÉRALE' and not in_tree:
        if para: body.append(esc(' '.join(para))); para=[]
        body.append(r'\chapter*{Introduction générale}\addcontentsline{toc}{chapter}{Introduction générale}')
        continue
    if line.upper() == 'CONCLUSION GÉNÉRALE' and not in_tree:
        if para: body.append(esc(' '.join(para))); para=[]
        body.append(r'\chapter*{Conclusion générale}\addcontentsline{toc}{chapter}{Conclusion générale}')
        continue
    if line.upper() == 'BIBLIOGRAPHIE ET NÉTOGRAPHIE' and not in_tree:
        if para: body.append(esc(' '.join(para))); para=[]
        body.append(r'\chapter*{Bibliographie et nétographie}\addcontentsline{toc}{chapter}{Bibliographie et nétographie}')
        continue
    h = heading(line) if not in_tree else None
    if h:
        if para: body.append(esc(' '.join(para))); para=[]
        body.append(h)
        continue
    if line.startswith('ITEM '):
        if para: body.append(esc(' '.join(para))); para=[]
        body.append(r'\begin{itemize}\item ' + esc(line[5:]) + r'\end{itemize}')
        continue
    if line.startswith(r'\par\medskip'):
        if para: body.append(esc(' '.join(para))); para=[]
        body.append(line)
        continue
    if not line:
        if para:
            body.append(esc(' '.join(para))); para=[]
    else:
        para.append(line)
if para: body.append(esc(' '.join(para)))

tex = r'''\documentclass[12pt,a4paper,oneside]{report}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{lmodern}
\usepackage[a4paper,top=2.5cm,bottom=2.5cm,left=2.5cm,right=2.5cm]{geometry}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{longtable}
\usepackage{hyperref}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{enumitem}
\graphicspath{{assets/}}
\definecolor{hpsblue}{HTML}{123B5D}
\definecolor{hpscyan}{HTML}{00A6A6}
\hypersetup{colorlinks=true,linkcolor=hpsblue,urlcolor=hpscyan,citecolor=hpsblue,pdftitle={HPS Finance Studio}}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small HPS Finance Studio}\fancyhead[R]{\small Rapport PFA}\fancyfoot[C]{\thepage}
\titleformat{\chapter}[display]{\bfseries\color{hpsblue}}{\Large CHAPITRE \thechapter}{8pt}{\Huge}
\titleformat{\section}{\Large\bfseries\color{hpsblue}}{\thesection}{0.7em}{}
\titleformat{\subsection}{\large\bfseries\color{hpscyan}}{\thesubsection}{0.7em}{}
\setlist[itemize]{leftmargin=1.3cm,itemsep=2pt,topsep=3pt}
\begin{document}
\begin{titlepage}
\centering
\vspace*{0.4cm}\includegraphics[width=0.82\textwidth]{emsi_logo.png}\\[1.2cm]
\textcolor{hpsblue}{\rule{\textwidth}{1.2pt}}\\[1.2cm]
{\Huge\bfseries\color{hpsblue} PROJET DE FIN D'ANNÉE\par}\vspace{1cm}
{\Large 4ème année en Ingénierie Informatique et Réseaux\par}\vspace{2cm}
{\LARGE\bfseries Conception et développement d'une plateforme intelligente d'analyse financière\par}\vspace{0.5cm}
{\large basée sur les grands modèles de langage (LLM), le Retrieval-Augmented Generation (RAG) et les systèmes multi-agents\par}\vspace{1cm}
{\large Application aux rapports financiers de HPS\par}\vfill
\begin{tabular}{>{\bfseries}p{5cm}p{7cm}}
Réalisé par : & Mohamed Saifeddine\\
Encadrant pédagogique : & EL JONHY Younes\\
Encadrante professionnelle : & Hind El Kinnani\\
Organisme d'accueil : & HPS (Hightech Payment Systems)\\
Année universitaire : & 2025--2026
\end{tabular}
\vfill\textcolor{hpsblue}{\rule{\textwidth}{1.2pt}}
\end{titlepage}
\chapter*{Dédicaces}\addcontentsline{toc}{chapter}{Dédicaces}
À mes chers parents, pour leur soutien inconditionnel et leurs sacrifices tout au long de mon parcours académique.\\[0.6em]
À ma famille, pour son encouragement constant et sa confiance en moi.\\[0.6em]
À toutes les personnes qui ont contribué, de près ou de loin, à la réussite de ce travail.
\chapter*{Remerciements}\addcontentsline{toc}{chapter}{Remerciements}
Nous tenons à exprimer notre sincère gratitude à toutes les personnes qui ont contribué à la réalisation de ce projet de fin d'année. Nous remercions particulièrement Mme Hind El Kinnani, notre encadrante professionnelle au sein de HPS, ainsi que M. EL JONHY Younes, notre encadrant pédagogique à l'EMSI, pour leur accompagnement, leurs conseils et leur disponibilité. Nous remercions également l'ensemble de l'équipe de HPS pour son accueil et le corps enseignant de l'EMSI pour la qualité de la formation dispensée.
\tableofcontents\listoffigures\listoftables\clearpage
\pagenumbering{arabic}\setcounter{page}{1}
''' + '\n'.join(body) + r'''
\end{document}
'''
Path('rapport_hps_finance_studio.tex').write_text(tex, encoding='utf-8')
print('generated', len(tex), 'characters')
