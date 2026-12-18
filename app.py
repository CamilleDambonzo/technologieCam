from pathlib import Path
import html
import numpy as np
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="TrafiCam  | Command Center", page_icon="🚦", layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
:root {--navy:#081425;--panel:#101e33;--muted:#9ab0c9;--aqua:#39e3c0;--coral:#ff8a70}
.stApp {background:radial-gradient(ellipse at 80% 0%,#17334b 0%,#081425 48%,#07111e 100%);color:#edf7ff}
.block-container{max-width:1420px;padding-top:1.4rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1c30,#10263a);border-right:1px solid #29445b}
[data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label {color:#e9f5ff}
header[data-testid="stHeader"] {background:transparent}
[data-testid="stMetric"]{background:#12283a;border:1px solid #31526a;border-radius:17px;padding:19px 20px;box-shadow:0 8px 25px #0002}
[data-testid="stMetricLabel"]{color:#adbed0}
[data-testid="stMetricValue"]{color:#eafff8}
[data-testid="stTabs"] button{font-weight:700;color:#bad0df;letter-spacing:.01em}
[data-testid="stTabs"] button[aria-selected="true"]{color:#4bf2cb}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#294a60!important;border-radius:18px!important}
div.stButton>button, div.stDownloadButton>button{border:1px solid #3e887e;border-radius:11px;background:#123c43;color:#bcfff1;font-weight:750;transition:all .2s}
div.stButton>button:hover,div.stDownloadButton>button:hover{background:#1c5a60;border-color:#61ffdf;color:white}
.hero{padding:26px 30px;border:1px solid #2b576a;border-radius:24px;background:linear-gradient(110deg,#123b4b 0%,#142c45 62%,#332841 100%);margin-bottom:22px;box-shadow:0 18px 38px #0004}
.eyebrow{color:#58ecd0;letter-spacing:3px;font-size:11px;font-weight:850;text-transform:uppercase}
.hero h1{color:#fff;font-size:clamp(30px,4vw,51px);line-height:1.1;margin:10px 0;font-weight:850}
.hero p{color:#c4e4e5;max-width:800px;font-size:15px;line-height:1.65;margin-bottom:0}
.badge{display:inline-block;background:#16534d;border:1px solid #408b7b;border-radius:50px;padding:5px 12px;color:#a7ffe4;font-weight:750;font-size:12px}
.section{font-size:21px;color:#e9fcff;margin:18px 0 12px;font-weight:800}
.caption{color:#a5bfd0;font-size:13px;line-height:1.5;margin-bottom:14px}
.traffic-pill{padding:11px 15px;border-radius:12px;text-align:center;font-weight:850;letter-spacing:.03em}
.pill-green{background:#124f3f;color:#8cffe0;border:1px solid #25ae89}
.pill-orange{background:#624723;color:#ffe3a1;border:1px solid #d39a41}
.pill-red{background:#652d38;color:#ffc3c8;border:1px solid #e36e7b}
.smallnote{border:1px solid #284e60;background:#10283a;padding:12px 16px;border-radius:11px;color:#abcddd;font-size:13px}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden}
@media(max-width:650px){.hero{padding:19px}.block-container{padding-left:1rem;padding-right:1rem}}
</style>""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent
@st.cache_resource
def charger_modele():
    return joblib.load(BASE / "modele_trafic.pkl")
try:
    model = charger_modele()
    colonnes = list(joblib.load(BASE / "colonnes.pkl"))
except Exception as e:
    st.error("Impossible de charger les fichiers modele_trafic.pkl et colonnes.pkl. Place-les à côté de app.py.")
    st.code(str(e))
    st.stop()
if len(colonnes) != model.n_features_in_:
    st.error("Le fichier colonnes.pkl ne correspond pas au nombre de variables du modèle.")
    st.stop()
heure_col = next((c for c in colonnes if c.lower().strip() in ("heure", "heures", "hour")), None)

st.markdown("""<div class="hero"><div class="eyebrow">CamTechnologies • Mobilité intelligente</div>
<h1> Kinshasa <span style="color:#57f5cc">TrafiCam</span></h1>
<p>Centre de contrôle intelligent du trafic. Explore les volumes estimés, les tendances horaires et les scénarios de mobilité dans une interface unifiée.</p>
<br><span class="badge">● Prototype de démonstration/Camille Dambonzo</span> &nbsp; <span class="badge">Kinshasa, RDC</span></div>""",unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Console de simulation")
    st.caption("Les entrées doivent respecter les unités et les codages du dataset utilisé pour l'entraînement.")
    valeurs = {}
    for nom in colonnes:
        if nom == heure_col:
            valeurs[nom] = st.number_input(nom, min_value=0,max_value=23,value=8,step=1,key=f"input_{nom}")
        else:
            valeurs[nom] = st.number_input(nom,value=0.0,step=1.0,key=f"input_{nom}")
    st.divider()
    st.markdown("####  Niveaux indicatifs")
    seuil1 = st.number_input("Trafic modéré à partir de",min_value=0.0,value=500.0,step=50.0)
    seuil2 = st.number_input("Trafic élevé à partir de",min_value=0.0,value=1000.0,step=50.0)
    st.caption("Seuils de présentation, non calibrés pour Kinshasa.")
if seuil2 <= seuil1:
    st.error("Le seuil de trafic élevé doit dépasser le seuil modéré.")
    st.stop()

def predire(lignes):
    donnees = pd.DataFrame(lignes, columns=colonnes)
    return np.asarray(model.predict(donnees)).reshape(-1)

def niveau(n):
    return ("FAIBLE","pill-green") if n < seuil1 else (("MODÉRÉ","pill-orange") if n < seuil2 else ("ÉLEVÉ","pill-red"))

base = dict(valeurs)
try:
    estimation = float(predire([base])[0])
except Exception as e:
    st.error("Pas moyen de predire les variable oooh. Vérifie les noms, types et codages des colonnes.")
    st.code(str(e))
    st.stop()
label, classe = niveau(estimation)
st.caption("⚠️ La prediction vien de données simulée par CamTechnologie.")

t1,t2,t3,t4 = st.tabs(["▣  Vue d’ensemble", "📈  Analyse horaire", "🗺️  Carte urbaine", "🤖  Prévisions IA"])

with t1:
    st.markdown('<div class="section">Vue d’ensemble du réseau</div>',unsafe_allow_html=True)
    a,b,c = st.columns(3,gap="medium")
    a.metric(" Volume de trafic estimé",f"{estimation:,.0f}".replace(","," "))
    b.metric("🧠 Variables analysées",str(len(colonnes)))
    c.metric("🕒 Heure sélectionnée",f"{int(base[heure_col]):02d}h" if heure_col else "Indisponible")
    st.markdown(f'<div class="traffic-pill {classe}">● NIVEAU DE CONGESTION ESTIMÉ : {label}</div>',unsafe_allow_html=True)
    st.markdown('<div class="section">Paramètres du scénario</div>',unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([base]),hide_index=True)
    with st.container(border=True):
        st.info("Ces niveaux ne constituent pas des alertes de circulation.")
        if estimation < 0:
            st.warning("Une estimation négative n'est pas valide comme volume de trafic : vérifie les données et le modèle.")

with t2:
    st.markdown('<div class="section">Évolution estimée sur 24 heures</div>',unsafe_allow_html=True)
    st.markdown('<div class="caption">Variation de l’heure uniquement, tous les autres paramètres restent fixes.</div>',unsafe_allow_html=True)
    if heure_col is None:
        st.warning("Aucune variable 'heure' n’a été trouvée dans colonnes.pkl. L'analyse horaire est indisponible.")
    else:
        lignes = []
        for h in range(24):
            v=base.copy();v[heure_col]=h;lignes.append(v)
        horaire=pd.DataFrame({"Heure":list(range(24)),"Trafic estimé":predire(lignes)})
        with st.container(border=True):
            st.line_chart(horaire,x="Heure",y="Trafic estimé")
        st.dataframe(horaire,hide_index=True)
        st.caption("RL.")

with t3:
    st.markdown('<div class="section">Explorer Kinshasa</div>',unsafe_allow_html=True)
    st.markdown('<div class="caption">Carthographie juste simulée pour le boulevar LMB.</div>',unsafe_allow_html=True)
    st.map(pd.DataFrame({"lat":[-4.32758],"lon":[15.31357]}),zoom=11)
    st.info("Axes à explorer : boulevard du 30 Juin, boulevard Lumumba. Zoome pour voir les rues sur le fond de carte.")
    fichier=st.file_uploader("Ajouter des emplacements de routes (CSV : nom, lat, lon)",type="csv")
    if fichier is not None:
        try:
            lieux=pd.read_csv(fichier)
            if not {"nom","lat","lon"}.issubset(lieux.columns):
                st.error("Il faut les colonnes nom, lat, lon.")
            else:
                for c in ("lat","lon"):
                    lieux[c]=pd.to_numeric(lieux[c],errors="coerce")
                lieux=lieux.dropna(subset=["lat","lon"])
                lieux=lieux[lieux.lat.between(-90,90)&lieux.lon.between(-180,180)]
                if lieux.empty: st.warning("Aucune coordonnée valide.")
                else:
                    st.map(lieux,zoom=11)
                    st.dataframe(lieux[["nom","lat","lon"]],hide_index=True)
        except Exception as e:
            st.error(f"Fichier CSV illisible : {e}")

with t4:
    st.markdown('<div class="section">Simulateur de prévisions</div>',unsafe_allow_html=True)
    st.markdown('<div class="caption">Calcule un scénario sur les heures suivantes à partir des variables actuelles.</div>',unsafe_allow_html=True)
    if heure_col is None:
        st.warning("La prévision horaire exige une colonne 'heure' dans colonnes.pkl.")
    else:
        n=st.slider("Horizon de simulation (heures)",1,24,8)
        debut=int(base[heure_col]);lignes=[]
        for i in range(1,n+1):
            v=base.copy();v[heure_col]=(debut+i)%24;lignes.append(v)
        p=predire(lignes)
        futur=pd.DataFrame({"Dans (h)":range(1,n+1),"Heure":[(debut+i)%24 for i in range(1,n+1)],"Trafic estimé":p,"Niveau indicatif":[niveau(float(k))[0] for k in p]})
        aa,bb=st.columns(2)
        aa.metric("Première estimation",f"{p[0]:,.0f}".replace(","," "))
        bb.metric("Dernière estimation",f"{p[-1]:,.0f}".replace(","," "))
        with st.container(border=True): st.line_chart(futur,x="Dans (h)",y="Trafic estimé")
        st.dataframe(futur,hide_index=True)
        st.download_button("⬇ Exporter les prévisions CSV",futur.to_csv(index=False).encode("utf-8-sig"),"previsions_trafic.csv","text/csv")
        st.warning("Les autres paramètres, y compris le jour lors du changement de date...")

st.divider()
st.markdown('<div class="caption" style="text-align:center">KINSHASA TRAFICAM · Prototype expérimental · CamTechnologies</div>',unsafe_allow_html=True)
