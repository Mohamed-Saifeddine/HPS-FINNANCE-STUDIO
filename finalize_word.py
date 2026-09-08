from pathlib import Path
from docx import Document
from docx.shared import Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

root = Path(__file__).parent
doc = Document('/tmp/test_report.docx')
for sec in doc.sections:
    sec.top_margin = Inches(.98); sec.bottom_margin = Inches(.98)
    sec.left_margin = Inches(.98); sec.right_margin = Inches(.98)
    for p in sec.footer.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run('HPS Finance Studio — ')
        fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE'); p._p.append(fld)

doc.add_page_break()
h = doc.add_heading('UML de l’application HPS Finance Studio', 0)
h.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph('Les diagrammes suivants complètent la conception du système et présentent les acteurs, les composants, le scénario principal d’interaction et les principales entités de données.')
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
figs = [('uml_use_cases.png','Figure UML 1 — Diagramme de cas d’utilisation'), ('uml_components.png','Figure UML 2 — Diagramme de composants'), ('uml_sequence.png','Figure UML 3 — Diagramme de séquence : question financière'), ('uml_classes.png','Figure UML 4 — Modèle de données principal')]
for fn, cap in figs:
    doc.add_picture(str(root/'assets'/'uml'/fn), width=Inches(6.25))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    q = doc.add_paragraph(cap); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.runs[0].bold = True; q.runs[0].font.color.rgb = RGBColor(18,59,93)
doc.save(root/'rapport_hps_finance_studio_avec_uml.docx')
print(root/'rapport_hps_finance_studio_avec_uml.docx')
