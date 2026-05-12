import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import truncnorm
import warnings
warnings.filterwarnings('ignore')

# ================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILO
# ================================================================
st.set_page_config(page_title="GeoCAD - Análisis Geomecánico", layout="wide")
st.markdown("""
<style>
    html, body, .stApp, div, p, span, label, .stMarkdown, .stText,
    .stNumberInput label, .stSelectbox label, .stRadio label,
    .stMetric label, .stButton button, .stDataFrame, .stCaption,
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Times New Roman', serif !important;
    }
    h1, h2, h3, h4 { color: #ffaa00 !important; font-weight: bold; }
    .stApp { background-color: #1e1e1e; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        background-color: #2c2c2c;
        border-bottom: 1px solid #3a3a3a;
    }
    .stTabs [data-baseweb="tab"] {
        border: 1px solid #3a3a3a;
        border-radius: 4px 4px 0 0;
        padding: 6px 12px;
        background-color: #1e1e1e;
        color: #dddddd;
        font-weight: bold;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffaa00;
        color: #000000;
        border-bottom: 2px solid #ffaa00;
    }
    .stButton button {
        background-color: #3c3c3c;
        color: white;
        border: 1px solid #ffaa00;
        border-radius: 3px;
    }
    .stButton button:hover { background-color: #ffaa00; color: black; }
    .final-table { border-collapse: collapse; width: 100%; }
    .final-table th, .final-table td {
        border: 1px solid #666;
        padding: 6px;
        text-align: center;
    }
    .final-table th { background-color: #4a4a4a; color: white; }
    /* Tabla de opciones Q */
    .q-tabla { width:100%; border-collapse:collapse; margin-top:6px; }
    .q-tabla th {
        background-color:#3a3a3a; color:#ffaa00;
        padding:7px 10px; text-align:left;
        border:1px solid #555; font-size:13px;
    }
    .q-tabla td {
        padding:7px 10px; border:1px solid #444;
        color:#dddddd; vertical-align:middle; font-size:13px;
    }
    .q-tabla tr:hover td { background-color:#2e2e2e; }
</style>
""", unsafe_allow_html=True)

st.title("🪨 GeoCAD - Tensiones in situ y diseño de sostenimiento")
st.markdown("---")

# ================================================================
# FUNCIONES DE CÁLCULO
# ================================================================
def gamma_MN(g): return g * 0.00981
def sigma_v(g, z): return gamma_MN(g) * z
def sigma_h(k, sv): return k * sv

def eveling(alpha, La, g, sp):
    h = alpha * La
    st_ = g * h
    qt = st_ * sp
    Pt = alpha * La**2 * sp * g
    return h, st_, qt, Pt

def rmr_method(rmr, La, g):
    f = (100 - rmr) / 100.0
    return f * La, f * La * g

def q_barton(RQD, Jn, Jr, Ja, Jw, SRF):
    if Jn == 0 or Ja == 0 or SRF == 0: return None, None, None
    Q = (RQD / Jn) * (Jr / Ja) * (Jw / SRF)
    if Q < 0.01:   c = "Excepcionalmente mala"
    elif Q < 0.1:  c = "Extremadamente mala"
    elif Q < 1:    c = "Muy mala"
    elif Q < 4:    c = "Mala"
    elif Q < 10:   c = "Media"
    elif Q < 40:   c = "Buena"
    elif Q < 100:  c = "Muy buena"
    elif Q < 400:  c = "Extremadamente buena"
    else:          c = "Excepcionalmente buena"
    Pr = (2 * Q**(1/3)) / Jr if Jr != 0 else 0
    return Q, c, Pr

def alpha_from_rmr(rmr): return (100 - rmr) / 100.0

def elipsoide_martin(a, sci, s1, s2):
    sm = 3*s1 - s2
    if sci <= 0: return None, None, None, None
    ratio = 0.49 + 1.25 * (sm / sci)
    Rf = ratio * a
    return Rf, sm, ratio, Rf - a

# ================================================================
# GRÁFICOS
# ================================================================
def plot_cubo_2d(sv, sh, z):
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.set_facecolor('white'); fig.patch.set_facecolor('white')
    ax.add_patch(plt.Rectangle((-1,-1), 2, 2, fill=None, edgecolor='k', linewidth=2))
    ax.arrow(0,1.5,0,-0.7, head_width=0.12, head_length=0.12, fc='red', ec='red', lw=1.5)
    ax.text(0.2,1.2, f'σv={sv:.2f} MPa', color='red', fontsize=8, weight='bold')
    ax.arrow(1.5,0,-0.7,0, head_width=0.12, head_length=0.12, fc='blue', ec='blue', lw=1.5)
    ax.text(1.1,0.15, f'σh={sh:.2f} MPa', color='blue', fontsize=8, weight='bold')
    ax.set_xlim(-1.5,2.0); ax.set_ylim(-1.5,1.8)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(f'Esfuerzos a {z} m', fontsize=9, weight='bold')
    plt.tight_layout(); return fig

def set_mpl(): plt.rcParams['font.family']='Times New Roman'; plt.rcParams['font.size']=6

def plot_eveling_stress(La, th, alpha, g, sp, qt, h):
    set_mpl()
    a = La/2; wh = max(th-a, 0.1)
    rw = La*0.8/2; rb = a+0.3; rt = rb+h
    fig, ax = plt.subplots(figsize=(2.2,2.2))
    ax.set_facecolor('white'); fig.patch.set_facecolor('white')
    t = np.linspace(0,np.pi,100)
    ax.plot(a*np.cos(t), a*np.sin(t), 'k-', lw=1.2)
    ax.plot([-a,a],[-wh,-wh],'k-',lw=1.2)
    ax.plot([-a,-a],[-wh,0],'k-',lw=1.2)
    ax.plot([a,a],[-wh,0],'k-',lw=1.2)
    ax.fill([-rw,rw,rw,-rw,-rw],[rb,rb,rt,rt,rb], color='red', alpha=0.2, edgecolor='red', lw=0.8)
    for i in range(4):
        xf = -rw+(i+0.5)*(2*rw/4)
        ax.arrow(xf,rt-0.06,0,-h+0.12, head_width=0.03,head_length=0.03,fc='red',ec='red',alpha=0.8,lw=0.8)
    ax.text(0,(rb+rt)/2, f'$q_t={qt:.2f}$ ton/m', ha='center', va='center', fontsize=5.5,
            bbox=dict(boxstyle='round',facecolor='white',edgecolor='red'))
    ax.annotate('', xy=(-a,-wh), xytext=(a,-wh), arrowprops=dict(arrowstyle='<->',color='k',lw=0.8))
    ax.text(0,-wh-0.15,f'{La:.1f} m',ha='center',va='top',fontsize=6)
    ax.text(a*0.65,a*0.35,f'$h={h:.2f}$ m',fontsize=5.5,
            bbox=dict(boxstyle='round',facecolor='white',edgecolor='gray'))
    ax.set_xlim(-a-0.4,a+0.4); ax.set_ylim(-wh-0.4,rt+0.2)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title('Eveling - qt',fontsize=8)
    plt.tight_layout(); return fig

def plot_seccion_mina(La, th, Rf, s1, s2, sci, sexc, show_qt=False, alpha=0.5, g=2.7, sp=1.0):
    set_mpl()
    a = La/2; wh = max(th-a, 0.1)
    fig, ax = plt.subplots(figsize=(2.2,2.2))
    ax.set_facecolor('white'); fig.patch.set_facecolor('white')
    t = np.linspace(0,np.pi,100)
    ax.plot(a*np.cos(t), a*np.sin(t),'k-',lw=1.2)
    ax.plot([-a,a],[-wh,-wh],'k-',lw=1.2)
    ax.plot([-a,-a],[-wh,0],'k-',lw=1.2)
    ax.plot([a,a],[-wh,0],'k-',lw=1.2)
    ax.add_patch(Ellipse((0,0),width=2*a,height=2*Rf,
                         edgecolor='red',facecolor='none',linestyle='--',lw=1.5))
    ax.text(0,Rf+0.08,r'$Rf$',fontsize=5.5,ha='center',va='bottom')
    ax.annotate('',xy=(0,a),xytext=(0,Rf),arrowprops=dict(arrowstyle='<->',color='k',lw=0.6))
    ax.text(0.15,(a+Rf)/2,f'$Rf-a={sexc:.2f}$ m',ha='left',va='center',fontsize=5)
    al = a*0.45
    ax.arrow(0,0,al,0,head_width=0.06,head_length=0.06,fc='k',ec='k')
    ax.arrow(0,0,0,al,head_width=0.06,head_length=0.06,fc='k',ec='k')
    ax.text(al+0.08,0,r'$\sigma_1$',fontsize=7,ha='left',va='center')
    ax.text(0,al+0.08,r'$\sigma_2$',fontsize=7,ha='center',va='bottom')
    ax.annotate('',xy=(-a,-wh),xytext=(a,-wh),arrowprops=dict(arrowstyle='<->',color='k',lw=0.8))
    ax.text(0,-wh-0.15,f'{La:.1f} m',ha='center',va='top',fontsize=6)
    ax.text(a*0.65,a*0.35,f'$a={a:.1f}$ m',fontsize=5.5,
            bbox=dict(boxstyle='round',facecolor='white',edgecolor='gray'))
    if show_qt:
        h=alpha*La; qt=g*h*sp
        rw=La*0.8/2; rb=a+0.3; rt=rb+h
        ax.fill([-rw,rw,rw,-rw,-rw],[rb,rb,rt,rt,rb],color='blue',alpha=0.2,edgecolor='blue',lw=0.8)
        for i in range(4):
            xf=-rw+(i+0.5)*(2*rw/4)
            ax.arrow(xf,rt-0.06,0,-h+0.12,head_width=0.03,head_length=0.03,fc='blue',ec='blue',alpha=0.8)
        ax.text(0,(rb+rt)/2,f'$q_t={qt:.2f}$ ton/m',ha='center',va='center',fontsize=5.5,
                bbox=dict(boxstyle='round',facecolor='white',edgecolor='blue'))
    sm=3*s1-s2
    txt=(f'Martin:\n$R_f/a=0.49+1.25\\sigma_{{max}}/\\sigma_{{ci}}$\n'
         f'$\\sigma_{{max}}={sm:.1f}$MPa\n$\\sigma_{{ci}}={sci:.1f}$MPa\n$R_f/a={Rf/a:.3f}$')
    ax.text(0.97,0.03,txt,transform=ax.transAxes,fontsize=4.5,va='bottom',ha='right',
            bbox=dict(boxstyle='round',facecolor='#f9f9f9',edgecolor='gray',alpha=0.9))
    ymax = max(Rf,(a+0.3+alpha*La) if show_qt else a)+0.25
    ax.set_xlim(-max(a,a)-0.3,max(a,a)+0.3)
    ax.set_ylim(-wh-0.3,ymax)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title('Sección mina - Elipse',fontsize=8)
    plt.tight_layout(); return fig

def plot_hist_cdf(data, title, xlabel):
    fig, ax = plt.subplots(figsize=(4,2.5))
    ax.set_facecolor('white'); fig.patch.set_facecolor('white')
    ax.hist(data,bins=40,density=True,alpha=0.6,color='steelblue',edgecolor='black')
    ax2=ax.twinx()
    sd=np.sort(data); y=np.arange(1,len(sd)+1)/len(sd)
    ax2.plot(sd,y,'r-',lw=1.5,label='CDF')
    ax.set_xlabel(xlabel,fontsize=8); ax.set_ylabel('Densidad',fontsize=8)
    ax2.set_ylabel('Prob. acumulada',fontsize=8); ax.set_title(title,fontsize=9)
    ax2.legend(loc='lower right'); plt.tight_layout(); return fig

# ================================================================
# MONTE CARLO
# ================================================================
def monte_carlo(n=5000, z=500, g=2.7, k=0.5, rmr=55, La=4, a=2.0, sci=110, s1=32, s2=16):
    def tn(lo,hi,mu,sig): return truncnorm((lo-mu)/sig,(hi-mu)/sig,loc=mu,scale=sig).rvs(n)
    zs  = tn(0,3000,z,z*0.1)
    gs  = tn(2.0,3.2,g,g*0.1)
    ks  = tn(0.2,3.0,k,k*0.2)
    scis= tn(5,300,sci,sci*0.15)
    s1s = tn(5,200,s1,s1*0.2)
    s2s = tn(5,200,s2,s2*0.2)
    sv  = gs*0.00981*zs; sh=ks*sv
    ratio=0.49+1.25*(3*s1s-s2s)/scis
    Rf=ratio*a
    return {"σv (MPa)":sv,"σh (MPa)":sh,"Rf (m)":Rf,"Sexc (m)":Rf-a,"Rf/a":ratio}

# ================================================================
# SIDEBAR
# ================================================================
st.sidebar.header("⚙️ PARÁMETROS GENERALES")
depth     = st.sidebar.number_input("Profundidad Z (m)",0,3000,500,10)
g_ton     = st.sidebar.number_input("Peso específico γ (ton/m³)",2.0,3.5,2.7,0.05)
k_opt     = st.sidebar.radio("Relación K",["K < 1","K = 1","K > 1"])
if k_opt=="K < 1":   k=st.sidebar.slider("K",0.2,1.0,0.5,0.01)
elif k_opt=="K = 1": k=1.0
else:                k=st.sidebar.slider("K",1.0,3.0,1.5,0.01)
rmr_g  = st.sidebar.number_input("RMR (0-100)",0,100,55,1)
La_g   = st.sidebar.number_input("Ancho excavación La (m)",2.0,20.0,4.0,0.5)
th_g   = st.sidebar.number_input("Altura total (m)",2.0,10.0,4.0,0.1)
sci_g  = st.sidebar.number_input("σci (MPa)",1.0,300.0,110.0,5.0)
s1_g   = st.sidebar.number_input("σ1 (MPa)",0.0,200.0,32.0,1.0)
s2_g   = st.sidebar.number_input("σ2 (MPa)",0.0,200.0,16.0,1.0)

a_semi = La_g/2
wh_act = max(th_g-a_semi,0.1)
Rf_d,_,ratio_d,sexc_d = elipsoide_martin(a_semi,sci_g,s1_g,s2_g)
if Rf_d is None: Rf_d=a_semi+0.85; ratio_d=(a_semi+0.85)/a_semi; sexc_d=0.85
mc = monte_carlo(5000,depth,g_ton,k,rmr_g,La_g,a_semi,sci_g,s1_g,s2_g)
sv_a=sigma_v(g_ton,depth); sh_a=sigma_h(k,sv_a)

# ================================================================
# DATOS TABLAS ÍNDICE Q
# ================================================================
JN_OPTS = [
    ("A — Macizo rocoso, sin o con muy pocas juntas",         0.75),
    ("B — Un sistema de juntas",                              2.0),
    ("C — Un sistema de juntas + juntas aleatorias",          3.0),
    ("D — Dos sistemas de juntas",                            4.0),
    ("E — Dos sistemas de juntas + aleatorias",               6.0),
    ("F — Tres sistemas de juntas",                           9.0),
    ("G — Tres sistemas de juntas + aleatorias",             12.0),
    ("H — Cuatro o más sistemas, roca muy triturada",        15.0),
    ("I — Roca completamente triturada",                     20.0),
]
JR_OPTS = [
    ("a — Juntas discontinuas",                               4.0),
    ("b — Rugosas o irregulares, onduladas",                  3.0),
    ("c — Lisas, onduladas",                                  2.0),
    ("d — Pulidas, onduladas",                                1.5),
    ("e — Rugosas o irregulares, planas",                     1.5),
    ("f — Lisas, planas",                                     1.0),
    ("g — Pulidas, planas",                                   0.5),
]
JA_OPTS = [
    ("A — Contacto roca-roca, sin relleno",                   0.75),
    ("B — Revestimiento mineral duro (cuarzo, epidoto, etc)", 1.0),
    ("C — Ligera alteración, sin minerales blandos",          2.0),
    ("D — Relleno arcilloso arenoso sin arcilla blanda",      3.0),
    ("E — Relleno de arcilla blanda o engrosada",             4.0),
    ("F — Relleno de arcilla blanda/plástica moderado",       6.0),
    ("G — Relleno de arcilla expandible o clorítica",         8.0),
]
JW_OPTS = [
    ("A — Excavación seca o flujo muy pequeño (< 5 l/min)",   1.0),
    ("B — Flujo o presión media, lavado ocasional",           0.66),
    ("C — Flujo elevado o alta presión, juntas sin relleno",  0.5),
    ("D — Flujo elevado con lavado de rellenos",              0.33),
    ("E — Flujo excepcionalmente alto, condición transitoria",0.2),
    ("F — Flujo excepcionalmente alto, condición permanente", 0.1),
]
SRF_OPTS = [
    ("A — Zonas de cizallamiento débiles, esfuerzo moderado", 2.5),
    ("B — Zonas de cizallamiento débiles, esfuerzo severo",   5.0),
    ("C — Roca competente, esfuerzos muy altos (σ1/σci>0.5)", 7.5),
    ("D — Roca competente, esfuerzos altos, astillado leve",  5.0),
    ("E — Roca competente, esfuerzos medios, condición ok",   2.5),
    ("F — Roca competente, esfuerzos bajos, buenas cond.",    1.0),
    ("G — Fluencia o expansión leve en roca blanda",          5.0),
    ("H — Fluencia o expansión severa en roca blanda",       10.0),
    ("I — Hinchamiento suave",                                5.0),
    ("J — Hinchamiento severo",                              10.0),
]

PARAMS_Q = [
    dict(ss="jn",  label="Jn",  title="Número de familias de juntas",
         note="⚠ Para cruces de galerías o portales: duplicar o triplicar Jn.",
         mn=0.5,  mx=20.0, st=0.5,  df=0.75, opts=JN_OPTS),
    dict(ss="jr",  label="Jr",  title="Rugosidad de las juntas",
         note=None, mn=0.5, mx=4.0, st=0.5, df=3.0, opts=JR_OPTS),
    dict(ss="ja",  label="Ja",  title="Grado de alteración de las juntas",
         note=None, mn=0.5, mx=20.0, st=0.25, df=0.75, opts=JA_OPTS),
    dict(ss="jw",  label="Jw",  title="Factor de reducción por agua",
         note=None, mn=0.05, mx=1.0, st=0.05, df=1.0, opts=JW_OPTS),
    dict(ss="srf", label="SRF", title="Factor de reducción por esfuerzos",
         note=None, mn=0.5, mx=20.0, st=0.5, df=1.75, opts=SRF_OPTS),
]

# Inicializar session_state con defaults y flags de visibilidad
for p in PARAMS_Q:
    if f"q_{p['ss']}" not in st.session_state:
        st.session_state[f"q_{p['ss']}"] = p["df"]
    if f"show_{p['ss']}" not in st.session_state:
        st.session_state[f"show_{p['ss']}"] = False

# ================================================================
# PESTAÑAS PRINCIPALES
# ================================================================
tabs = st.tabs(["Tensiones","Eveling","RMR","Índice Q","Correlación","Elipsoide / Mina","Monte Carlo"])

# ----------------------------------------------------------------
# TAB 0 — TENSIONES
# ----------------------------------------------------------------
with tabs[0]:
    c1,c2=st.columns([1,1])
    with c1:
        st.metric("σv (MPa)",f"{sv_a:.3f}")
        st.metric("σh (MPa)",f"{sh_a:.3f}")
        st.metric("Relación K",f"{k:.3f}")
    with c2:
        fig=plot_cubo_2d(sv_a,sh_a,depth)
        st.pyplot(fig); plt.close(fig)

# ----------------------------------------------------------------
# TAB 1 — EVELING
# ----------------------------------------------------------------
with tabs[1]:
    use_rmr=st.checkbox("Usar α derivado de RMR",True)
    alpha_e=alpha_from_rmr(rmr_g) if use_rmr else st.slider("α directo",0.2,2.0,0.5,0.01)
    sp=st.number_input("Espaciamiento (m)",0.5,3.0,1.0,0.1)
    h_e,st_e,qt_e,Pt_e=eveling(alpha_e,La_g,g_ton,sp)
    c1,c2=st.columns([1,1])
    with c1:
        st.metric("h (m)",f"{h_e:.3f}"); st.metric("σt (ton/m²)",f"{st_e:.3f}")
        st.metric("qt (ton/m)",f"{qt_e:.3f}"); st.metric("Pt (ton)",f"{Pt_e:.2f}")
    with c2:
        st.caption(f"a = {a_semi:.2f} m, H_w = {wh_act:.2f} m")
        fig=plot_eveling_stress(La_g,th_g,alpha_e,g_ton,sp,qt_e,h_e)
        st.pyplot(fig); plt.close(fig)

# ----------------------------------------------------------------
# TAB 2 — RMR
# ----------------------------------------------------------------
with tabs[2]:
    ht,P=rmr_method(rmr_g,La_g,g_ton)
    st.metric("ht (m)",f"{ht:.3f}"); st.metric("P (ton/m²)",f"{P:.3f}")
    if rmr_g<21:   st.error("RMR muy bajo → sostenimiento pesado")
    elif rmr_g<41: st.warning("RMR bajo → riesgo moderado")
    elif rmr_g<61: st.info("RMR regular → sostenimiento sistemático")
    else:          st.success("RMR bueno → sostenimiento ligero")

# ----------------------------------------------------------------
# TAB 3 — ÍNDICE Q  (COMPLETAMENTE CORREGIDO)
# ----------------------------------------------------------------
with tabs[3]:
    st.markdown("#### Índice Q de Barton et al. (1974)")
    st.markdown(
        "Ingrese el valor directamente **o** pulse **📋 Ver opciones** para desplegar "
        "la tabla. Al pulsar **✔ Usar** el valor se carga y la tabla se cierra automáticamente."
    )
    st.markdown("---")

    # RQD
    RQD = st.number_input("RQD — Índice de calidad de roca (%)", 0.0, 100.0, 75.0, 5.0,
                          key="rqd_input")
    st.markdown("---")

    # ── Renderizar cada parámetro ──────────────────────────────
    for p in PARAMS_Q:
        ss_key   = f"q_{p['ss']}"      # valor numérico
        vis_key  = f"show_{p['ss']}"   # visibilidad tabla

        st.markdown(f"##### {p['label']} — {p['title']}")

        # Fila: campo numérico + botón toggle
        col_num, col_btn = st.columns([3, 1])

        with col_num:
            # Usamos el valor del session_state como valor del widget.
            # La clave cambia si el valor fue modificado externamente
            # para forzar la recreación del widget con el nuevo valor.
            current_val = float(st.session_state[ss_key])
            new_val = st.number_input(
                f"Valor de {p['label']}",
                min_value=float(p["mn"]),
                max_value=float(p["mx"]),
                value=current_val,
                step=float(p["st"]),
                format="%.2f",
                key=f"ni_{p['ss']}_{current_val}",   # key dinámico → fuerza refresh
            )
            # Actualizar session_state solo si el usuario cambió manualmente
            if new_val != current_val:
                st.session_state[ss_key] = new_val

        with col_btn:
            st.markdown("<div style='margin-top:28px'></div>", unsafe_allow_html=True)
            btn_txt = "🔼 Cerrar" if st.session_state[vis_key] else "📋 Ver opciones"
            if st.button(btn_txt, key=f"toggle_{p['ss']}"):
                st.session_state[vis_key] = not st.session_state[vis_key]
                st.rerun()

        # Tabla desplegable
        if st.session_state[vis_key]:
            if p["note"]:
                st.info(p["note"])

            # Cabecera de tabla
            hd1, hd2, hd3 = st.columns([6, 1, 1])
            hd1.markdown("**Descripción**")
            hd2.markdown("**Valor**")
            hd3.markdown("**Acción**")
            st.markdown("<hr style='margin:4px 0; border-color:#444'>", unsafe_allow_html=True)

            for i, (desc, val) in enumerate(p["opts"]):
                # Resaltar la fila actualmente seleccionada
                es_actual = abs(float(st.session_state[ss_key]) - val) < 0.001
                bg = "background-color:#3a3000; border-radius:4px; padding:2px 4px;" if es_actual else ""

                r1, r2, r3 = st.columns([6, 1, 1])
                r1.markdown(
                    f"<div style='{bg} color:#dddddd; font-size:13px; padding:4px 2px;'>"
                    f"{'✅ ' if es_actual else ''}{desc}</div>",
                    unsafe_allow_html=True
                )
                r2.markdown(
                    f"<div style='{bg} color:#ffaa00; font-weight:bold; font-size:13px; "
                    f"padding:4px 2px; text-align:center;'>{val}</div>",
                    unsafe_allow_html=True
                )
                # Botón: cada uno tiene key único garantizado
                if r3.button("✔ Usar", key=f"opt_{p['ss']}_{i}_{val}"):
                    st.session_state[ss_key]  = float(val)
                    st.session_state[vis_key] = False   # cerrar tabla
                    st.rerun()

        st.markdown("---")

    # ── Cálculo y resultado ───────────────────────────────────
    Jn  = float(st.session_state["q_jn"])
    Jr  = float(st.session_state["q_jr"])
    Ja  = float(st.session_state["q_ja"])
    Jw  = float(st.session_state["q_jw"])
    SRF = float(st.session_state["q_srf"])

    if Jn > 0 and Ja > 0 and SRF > 0:
        Q_val, clasif, Pr = q_barton(RQD, Jn, Jr, Ja, Jw, SRF)

        st.markdown("#### Resultado")
        cm1, cm2, cm3 = st.columns(3)
        cm1.metric("RQD / Jn",  f"{RQD/Jn:.4f}")
        cm2.metric("Jr / Ja",   f"{Jr/Ja:.4f}")
        cm3.metric("Jw / SRF",  f"{Jw/SRF:.4f}")

        st.success(f"**Índice Q = {Q_val:.4f}** → Clasificación: **{clasif}**")
        st.write(f"Presión de sostenimiento: **Pr = {Pr:.4f}** (adimensional)")

        RANGOS = [
            (0.001, 0.01,  "Excepcionalmente mala"),
            (0.01,  0.1,   "Extremadamente mala"),
            (0.1,   1,     "Muy mala"),
            (1,     4,     "Mala"),
            (4,     10,    "Media"),
            (10,    40,    "Buena"),
            (40,    100,   "Muy buena"),
            (100,   400,   "Extremadamente buena"),
            (400,   1000,  "Excepcionalmente buena"),
        ]
        st.markdown("##### Tabla de clasificación Q")
        html = '<table class="final-table"><tr><th>Rango Q</th><th>Clasificación</th><th></th></tr>'
        for lo, hi, nm in RANGOS:
            act = lo <= Q_val < hi
            rs = 'style="background-color:#7a5500;color:#fff;font-weight:bold;"' if act else ''
            mk = "◀ Actual" if act else ""
            html += (f'<tr {rs}>'
                     f'<td style="padding:6px;border:1px solid #666">{lo} – {hi}</td>'
                     f'<td style="padding:6px;border:1px solid #666">{nm}</td>'
                     f'<td style="padding:6px;border:1px solid #666;color:#ffaa00">{mk}</td>'
                     f'</tr>')
        html += '</table>'
        st.markdown(html, unsafe_allow_html=True)
    else:
        st.error("Jn, Ja y SRF deben ser mayores que cero.")

# ----------------------------------------------------------------
# TAB 4 — CORRELACIÓN
# ----------------------------------------------------------------
with tabs[4]:
    rmr_c=st.number_input("RMR",0,100,rmr_g,1)
    ac=alpha_from_rmr(rmr_c)
    st.metric("α = (100 - RMR) / 100",f"{ac:.4f}")
    if ac<0.25:   st.success("Roca buena (α < 0.25)")
    elif ac<0.6:  st.info("Roca regular (0.25 ≤ α < 0.6)")
    else:         st.warning("Roca mala (α ≥ 0.6)")

# ----------------------------------------------------------------
# TAB 5 — ELIPSOIDE / MINA
# ----------------------------------------------------------------
with tabs[5]:
    st.subheader("Elipsoide de deformación (Martin et al., 1998)")
    show_qt=st.checkbox("Mostrar carga qt (Eveling)",value=False)
    aq=0.5; sq=1.0
    if show_qt:
        aq=st.slider("α para qt",0.2,2.0,0.5,0.01)
        sq=st.number_input("Espaciamiento qt (m)",0.5,3.0,1.0,0.1)
    c1,c2=st.columns([1,1])
    with c1:
        st.write(f"**a = {a_semi:.2f} m**")
        st.write(f"**H_w = {wh_act:.2f} m**")
        st.write(f"**Altura total = {th_g:.2f} m**")
        st.write(f"**σmax = 3σ1−σ2 = {3*s1_g-s2_g:.2f} MPa**")
        st.write(f"**σci = {sci_g:.1f} MPa**")
        st.write(f"**Rf/a = {ratio_d:.4f} → Rf = {Rf_d:.3f} m**")
        st.write(f"**Sexc = {sexc_d:.3f} m**")
    with c2:
        fig=plot_seccion_mina(La_g,th_g,Rf_d,s1_g,s2_g,sci_g,sexc_d,
                              show_qt=show_qt,alpha=aq,g=g_ton,sp=sq)
        st.pyplot(fig); plt.close(fig)

# ----------------------------------------------------------------
# TAB 6 — MONTE CARLO
# ----------------------------------------------------------------
with tabs[6]:
    st.header("Análisis probabilístico (Monte Carlo)")
    st.write(f"**{len(mc['σv (MPa)'])} iteraciones**")
    keys=["σv (MPa)","σh (MPa)","Rf (m)","Sexc (m)","Rf/a"]
    stats={
        "Variable": keys,
        "Media":    [np.mean(mc[v]) for v in keys],
        "Desv.Est": [np.std(mc[v])  for v in keys],
        "P5":       [np.percentile(mc[v],5)  for v in keys],
        "P95":      [np.percentile(mc[v],95) for v in keys],
    }
    st.dataframe(stats)
    st.subheader("Distribuciones")
    c1,c2=st.columns(2)
    with c1:
        f1=plot_hist_cdf(mc["σv (MPa)"],"Tensión vertical σv","σv (MPa)")
        st.pyplot(f1); plt.close(f1)
        f2=plot_hist_cdf(mc["Sexc (m)"],"Sobreexcavación Sexc","Sexc (m)")
        st.pyplot(f2); plt.close(f2)
    with c2:
        f3=plot_hist_cdf(mc["Rf (m)"],"Radio de zona plástica Rf","Rf (m)")
        st.pyplot(f3); plt.close(f3)
    st.caption("5000 simulaciones con incertidumbre en z, γ, K, σci, σ1, σ2.")

st.sidebar.markdown("---")
st.sidebar.caption("GeoCAD v9.0 | Q-Barton: selector con cierre automático y refresh garantizado")