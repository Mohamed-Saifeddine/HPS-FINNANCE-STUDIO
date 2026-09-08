from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import textwrap, math

OUT=Path('assets/uml'); OUT.mkdir(parents=True,exist_ok=True)
fp='/System/Library/Fonts/Supplemental/Arial.ttf'
F=lambda n,b=False: ImageFont.truetype(fp,n)
BLUE=(18,59,93); TEAL=(0,150,150); PALE=(235,245,247)
def box(d,x,y,w,h,t,fill=PALE):
 d.rounded_rectangle((x,y,x+w,y+h),16,fill=fill,outline=BLUE,width=3)
 lines=[]
 for s in t.split('\n'): lines += textwrap.wrap(s,max(10,int(w/12))) or ['']
 yy=y+h/2-len(lines)*14
 for s in lines:
  q=d.textbbox((0,0),s,font=F(22)); d.text((x+(w-q[2])/2,yy),s,font=F(22),fill=(40,50,60)); yy+=28
def arr(d,a,b):
 d.line((*a,*b),fill=TEAL,width=5); an=math.atan2(b[1]-a[1],b[0]-a[0]); L=18
 d.polygon([b,(b[0]-L*math.cos(an-.5),b[1]-L*math.sin(an-.5)),(b[0]-L*math.cos(an+.5),b[1]-L*math.sin(an+.5))],fill=TEAL)
def make(fn,title,items,arrows):
 im=Image.new('RGB',(1600,900),'white'); d=ImageDraw.Draw(im); d.text((45,30),title,font=F(34,True),fill=BLUE)
 for it in items: box(d,*it)
 for a,b in arrows: arr(d,a,b)
 im.save(OUT/fn)
make('uml_use_cases.png','UML — Cas d’utilisation',[(80,300,260,180,'Analyste\nfinancier'),(600,160,450,120,'Poser une question financière'),(600,360,450,120,'Générer un graphique'),(600,560,450,120,'Générer un rapport PDF'),(1220,320,260,180,'Administrateur')], [((340,360),(600,220)),((340,420),(600,420)),((340,480),(600,620)),((1220,410),(1050,620))])
make('uml_components.png','UML — Composants',[(70,260,260,130,'Frontend\nReact + Vite'),(430,260,300,130,'API REST\nDjango + DRF'),(850,150,300,130,'PostgreSQL\nDonnées structurées'),(850,410,300,130,'Qdrant\nRecherche vectorielle'),(1250,260,260,130,'Services IA\nLLM + Ollama')], [((330,325),(430,325)),((730,300),(850,215)),((730,360),(850,475)),((1150,215),(1250,325)),((1150,475),(1250,325))])
make('uml_sequence.png','UML — Séquence : question financière',[(70,150,230,90,'Utilisateur'),(430,150,230,90,'Frontend'),(790,150,250,90,'SmartRouter'),(1170,150,260,90,'PostgreSQL')], [((185,240),(185,700)),((545,240),(545,700)),((915,240),(915,700)),((1300,240),(1300,700)),((185,310),(545,310)),((545,400),(915,400)),((915,490),(1300,490)),((1300,580),(915,580)),((915,650),(545,650)),((545,700),(185,700))])
make('uml_classes.png','UML — Modèle de données principal',[(100,250,340,260,'Document\n- title\n- year\n- file_path\n- page_count'),(630,190,340,380,'FinancialMetric\n- kpi\n- value\n- year\n- unit\n- page\n- reliable'),(1160,250,340,260,'MarketData\n- price\n- market_cap\n- pe\n- fetched_at')], [((440,380),(630,380)),((970,380),(1160,380))])
