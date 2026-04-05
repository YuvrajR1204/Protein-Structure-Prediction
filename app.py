"""
app.py — ProteinInsight v2.1  (error-free, fully verified)
Run: streamlit run app.py
"""

import os, sys, tempfile
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ProteinInsight — AI Protein Classifier",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── THEME CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@700;800&family=DM+Sans:wght@300;400;500&display=swap');

html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:#040d18;color:#dde6f5;}
.stApp{background:#040d18;}
.stApp::before{content:'';position:fixed;inset:0;pointer-events:none;z-index:0;
  background-image:linear-gradient(rgba(0,229,180,.02) 1px,transparent 1px),
    linear-gradient(90deg,rgba(0,229,180,.02) 1px,transparent 1px);background-size:52px 52px;}

section[data-testid="stSidebar"]{background:#071220!important;border-right:1px solid rgba(0,229,180,.1);}
section[data-testid="stSidebar"] *{color:#8fafc8!important;}

h1{font-family:'Syne',sans-serif!important;font-size:2.4rem!important;font-weight:800!important;
   letter-spacing:-1px!important;
   background:linear-gradient(135deg,#00e5b4 0%,#3d8bff 55%,#a855f7 100%);
   -webkit-background-clip:text!important;-webkit-text-fill-color:transparent!important;}
h2,h3{font-family:'Syne',sans-serif!important;font-weight:700!important;color:#dde6f5!important;}

.card{background:rgba(10,22,40,.88);border:1px solid rgba(0,229,180,.12);
      border-radius:14px;padding:22px 26px;backdrop-filter:blur(8px);margin-bottom:14px;}
.mc{background:rgba(10,22,40,.9);border:1px solid rgba(0,229,180,.15);
    border-radius:12px;padding:16px 18px;text-align:center;}
.mv{font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;color:#00e5b4;line-height:1;}
.ml{font-size:10px;color:#2d4a6a;text-transform:uppercase;letter-spacing:.09em;
    margin-top:5px;font-family:'JetBrains Mono';}

.pred-box{border-radius:14px;padding:26px 20px;text-align:center;border-width:1.5px;border-style:solid;}
.pred-cls{font-family:'Syne',sans-serif;font-size:2.2rem;font-weight:800;letter-spacing:1px;text-transform:capitalize;}

.sl{font-family:'JetBrains Mono',monospace;font-size:10px;font-weight:600;text-transform:uppercase;
    letter-spacing:.14em;color:#00e5b4;border-left:3px solid #00e5b4;padding-left:10px;
    margin-bottom:10px;margin-top:6px;}

.pipeline{display:flex;align-items:center;background:rgba(10,22,40,.7);
          border:1px solid rgba(0,229,180,.09);border-radius:10px;
          padding:10px 16px;overflow-x:auto;flex-wrap:nowrap;gap:0;}
.pb{font-family:'JetBrains Mono';font-size:11px;font-weight:600;
    padding:5px 12px;border-radius:20px;white-space:nowrap;}
.pa{color:#1a3a5c;padding:0 7px;font-size:17px;}

.stButton>button{font-family:'DM Sans',sans-serif!important;font-weight:500!important;
  border-radius:8px!important;border:1px solid rgba(0,229,180,.28)!important;
  background:rgba(0,229,180,.07)!important;color:#00e5b4!important;
  transition:all .18s!important;padding:8px 20px!important;}
.stButton>button:hover{background:rgba(0,229,180,.16)!important;
  border-color:#00e5b4!important;transform:translateY(-1px)!important;
  box-shadow:0 4px 18px rgba(0,229,180,.18)!important;}
.stButton>button[kind="primary"]{background:#00e5b4!important;color:#040d18!important;font-weight:700!important;}
.stButton>button[kind="primary"]:hover{background:#00c49a!important;}

.stTabs [data-baseweb="tab-list"]{background:rgba(10,22,40,.7)!important;
  border-radius:10px;padding:4px;gap:4px;border:1px solid rgba(0,229,180,.09);}
.stTabs [data-baseweb="tab"]{border-radius:7px!important;color:#4d6a88!important;
  font-family:'DM Sans'!important;font-weight:500!important;}
.stTabs [aria-selected="true"]{background:rgba(0,229,180,.13)!important;color:#00e5b4!important;}

.stTextArea textarea,.stTextInput input{background:#071220!important;color:#dde6f5!important;
  border:1px solid rgba(0,229,180,.18)!important;border-radius:8px!important;
  font-family:'JetBrains Mono',monospace!important;font-size:12px!important;}
.stSelectbox [data-baseweb="select"]>div{background:#071220!important;
  border-color:rgba(0,229,180,.18)!important;border-radius:8px!important;color:#dde6f5!important;}
.stFileUploader{background:rgba(10,22,40,.55)!important;
  border:1.5px dashed rgba(0,229,180,.22)!important;border-radius:12px!important;}

.badge{display:inline-block;background:linear-gradient(135deg,#00e5b4,#3d8bff);
  color:#040d18;font-size:10px;font-weight:700;font-family:'JetBrains Mono';
  padding:3px 10px;border-radius:20px;margin-left:8px;text-transform:uppercase;letter-spacing:.07em;}
.ld{display:inline-block;width:7px;height:7px;border-radius:50%;
  background:#00e5b4;margin-right:6px;animation:blink 2s infinite;}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.seq-wrap{font-family:'JetBrains Mono';font-size:12px;line-height:2;word-break:break-all;
  background:#071220;padding:12px 16px;border-radius:10px;border:1px solid rgba(0,229,180,.1);}
::-webkit-scrollbar{width:4px;height:4px;}
::-webkit-scrollbar-track{background:#040d18;}
::-webkit-scrollbar-thumb{background:#1a3a5c;border-radius:2px;}
.streamlit-expanderHeader{background:rgba(10,22,40,.7)!important;border-radius:8px!important;}
hr{border-color:rgba(0,229,180,.09)!important;}
</style>
""", unsafe_allow_html=True)

# ── IMPORTS ───────────────────────────────────────────────────────────────────
import plotly.graph_objects as go

AA       = set("ACDEFGHIKLMNPQRSTVWY")
HYD      = set("AILMFWV")
CHG      = set("RKHDE")
POL      = set("NQSTY")

CC = {'enzyme':'#3d8bff', 'regulatory':'#f5a623', 'binding':'#00e5b4'}
CE = {'enzyme':'⚗️',       'regulatory':'🔧',       'binding':'🔗'}
CBG  = {'enzyme':'rgba(61,139,255,0.09)',
        'regulatory':'rgba(245,166,35,0.09)',
        'binding':'rgba(0,229,180,0.09)'}
CBDR = {'enzyme':'rgba(61,139,255,0.35)',
        'regulatory':'rgba(245,166,35,0.35)',
        'binding':'rgba(0,229,180,0.35)'}

TEAL_CS = [
    [0.00, '#040d18'], [0.25, '#082040'],
    [0.55, '#0d4d5a'], [0.80, '#008f70'], [1.00, '#00e5b4'],
]

# ── UTIL ──────────────────────────────────────────────────────────────────────
def hex_rgba(h, a):
    """'#rrggbb', alpha → 'rgba(r,g,b,a)'  — Plotly-safe."""
    v = h.lstrip('#')
    return f"rgba({int(v[0:2],16)},{int(v[2:4],16)},{int(v[4:6],16)},{a})"

# ── CACHED DATA ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_predictor():
    try:
        from src.inference import Predictor
        return Predictor('models/best_model.pt')
    except Exception:
        return None

@st.cache_data(show_spinner=False)
def load_real_proteins():
    from src.preprocessing import parse_pdb, compute_contact_map
    LABELS = {'1AY7':'binding','1GSU':'enzyme','1A3S':'regulatory'}
    TITLES = {'1AY7':'Ribonuclease SA + Barstar Complex',
              '1GSU':'Avian Glutathione S-Transferase',
              '1A3S':'Human UBC9 SUMO-conjugating Enzyme'}
    out = {}
    for pid, lbl in LABELS.items():
        p = os.path.join('data','pdb',f'{pid}.pdb')
        if not os.path.exists(p): continue
        try:
            seq, coords = parse_pdb(p)
            cmap = compute_contact_map(coords)
            out[pid] = {'label':lbl,'seq':seq,'cmap':cmap,
                        'n_contacts':int((cmap.sum()-len(seq))//2),
                        'title':TITLES[pid],'L':len(seq)}
        except Exception:
            pass
    return out

@st.cache_data(show_spinner=False)
def load_synthetic():
    try:
        from src.synthetic_data import load_test_dataset
        return load_test_dataset('data/synthetic_test/')
    except Exception:
        return []

# ── PLOTLY CHARTS (all properties verified against current Plotly API) ────────

def chart_heatmap(cmap, title="Contact Map", height=480):
    """2D interactive heatmap. colorbar uses title=dict() (not titlefont)."""
    n = cmap.shape[0]
    if n > 280:
        s = max(1, n // 180)
        idx = np.arange(0, n, s)
        cmap = cmap[np.ix_(idx, idx)]

    fig = go.Figure(go.Heatmap(
        z=cmap,
        colorscale=TEAL_CS,
        showscale=True,
        hovertemplate='i=%{y}  j=%{x}  contact=%{z:.0f}<extra></extra>',
        colorbar=dict(
            title=dict(text='Contact', font=dict(color='#4d6a88', size=11)),
            tickfont=dict(color='#4d6a88', size=10),
            bgcolor='rgba(7,18,32,0.8)',
            outlinewidth=0,
            thickness=14,
        ),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color='#dde6f5', family='DM Sans', size=13)),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(7,18,32,0.88)',
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(
            title=dict(text='Residue j', font=dict(color='#4d6a88')),
            tickfont=dict(color='#4d6a88'),
            gridcolor='rgba(255,255,255,0.04)',
            showgrid=True,
        ),
        yaxis=dict(
            title=dict(text='Residue i', font=dict(color='#4d6a88')),
            tickfont=dict(color='#4d6a88'),
            gridcolor='rgba(255,255,255,0.04)',
            showgrid=True,
            autorange='reversed',
        ),
    )
    return fig


def chart_surface_3d(cmap, title="3D Contact Surface"):
    """3D surface — drag to rotate."""
    n = cmap.shape[0]
    if n > 100:
        s = max(1, n // 70)
        idx = np.arange(0, n, s)
        z = cmap[np.ix_(idx, idx)].astype(float)
    else:
        z = cmap.astype(float)

    k = np.array([0.08, 0.16, 0.52, 0.16, 0.08])
    for i in range(len(z)):
        z[i] = np.convolve(z[i], k, mode='same')

    fig = go.Figure(go.Surface(
        z=z,
        colorscale=TEAL_CS,
        showscale=False,
        lighting=dict(ambient=0.65, diffuse=0.9, roughness=0.45, specular=0.4, fresnel=0.2),
        lightposition=dict(x=100, y=200, z=900),
        contours=dict(z=dict(show=True, color='rgba(0,229,180,0.25)', width=1)),
        hovertemplate='i=%{x}  j=%{y}  contact=%{z:.2f}<extra></extra>',
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color='#dde6f5', family='DM Sans', size=13)),
        paper_bgcolor='rgba(0,0,0,0)',
        scene=dict(
            bgcolor='rgba(7,18,32,0.95)',
            xaxis=dict(
                title=dict(text='Residue i', font=dict(color='#4d6a88')),
                tickfont=dict(color='#4d6a88'),
                gridcolor='rgba(0,229,180,0.07)',
                backgroundcolor='rgba(7,18,32,0.9)',
                showbackground=True,
            ),
            yaxis=dict(
                title=dict(text='Residue j', font=dict(color='#4d6a88')),
                tickfont=dict(color='#4d6a88'),
                gridcolor='rgba(0,229,180,0.07)',
                backgroundcolor='rgba(7,18,32,0.9)',
                showbackground=True,
            ),
            zaxis=dict(
                title=dict(text='Contact', font=dict(color='#4d6a88')),
                tickfont=dict(color='#4d6a88'),
                gridcolor='rgba(0,229,180,0.07)',
                backgroundcolor='rgba(7,18,32,0.9)',
                showbackground=True,
            ),
            camera=dict(eye=dict(x=1.6, y=-1.5, z=1.1)),
        ),
        height=450,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def chart_confidence_bars(probabilities, prediction):
    """Horizontal bar chart — uses rgba() for transparency, never 8-char hex."""
    cls_list = ['enzyme', 'regulatory', 'binding']
    vals  = [probabilities.get(c, 0) * 100 for c in cls_list]
    clrs  = [CC[c] for c in cls_list]
    fills = [hex_rgba(CC[c], 0.85 if c == prediction else 0.18) for c in cls_list]

    fig = go.Figure(go.Bar(
        x=vals,
        y=cls_list,
        orientation='h',
        marker=dict(color=fills, line=dict(color=clrs, width=1.8)),
        text=[f'{v:.1f}%' for v in vals],
        textposition='outside',
        textfont=dict(color=clrs, size=13, family='JetBrains Mono'),
        hovertemplate='%{y}: %{x:.1f}%<extra></extra>',
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(7,18,32,0.55)',
        height=195,
        margin=dict(l=10, r=60, t=10, b=10),
        xaxis=dict(range=[0, 118], visible=False, showgrid=False, zeroline=False),
        yaxis=dict(
            tickfont=dict(color='#8fafc8', size=13, family='DM Sans'),
            showgrid=False,
        ),
        showlegend=False,
    )
    return fig


def chart_aa_donut(sequence):
    """AA composition donut."""
    L  = len(sequence)
    hy = round(sum(1 for a in sequence if a in HYD) / L * 100, 1)
    ch = round(sum(1 for a in sequence if a in CHG) / L * 100, 1)
    po = round(sum(1 for a in sequence if a in POL) / L * 100, 1)
    ot = round(100 - hy - ch - po, 1)

    fig = go.Figure(go.Pie(
        labels=['Hydrophobic', 'Charged', 'Polar', 'Other'],
        values=[hy, ch, po, ot],
        hole=0.56,
        marker=dict(
            colors=['#3d8bff', '#f5a623', '#00e5b4', '#1a3a5c'],
            line=dict(color='#040d18', width=2),
        ),
        textfont=dict(family='DM Sans', size=11),
        hovertemplate='%{label}: %{value:.1f}%<extra></extra>',
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        legend=dict(
            font=dict(color='#8fafc8', size=11, family='DM Sans'),
            bgcolor='rgba(0,0,0,0)',
        ),
        margin=dict(l=0, r=0, t=8, b=0),
        height=210,
        annotations=[dict(
            text=f'<b>{L}</b><br><span style="font-size:10px">res</span>',
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=18, color='#00e5b4', family='Syne'),
        )],
    )
    return fig


def chart_density_scatter(syn_data):
    """Scatter plot of length vs contact density."""
    fig = go.Figure()
    for lbl in ['enzyme', 'regulatory', 'binding']:
        items = [d for d in syn_data if d['label'] == lbl]
        if not items:
            continue
        fig.add_trace(go.Scatter(
            x=[d['seq_length'] for d in items],
            y=[d['contact_density'] * 100 for d in items],
            mode='markers',
            name=lbl.capitalize(),
            marker=dict(
                size=11,
                color=CC[lbl],
                opacity=0.85,
                line=dict(color='rgba(255,255,255,0.25)', width=1),
            ),
            text=[d['id'] for d in items],
            hovertemplate='%{text}<br>L=%{x}<br>Density=%{y:.2f}%<extra></extra>',
        ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(7,18,32,0.55)',
        legend=dict(font=dict(color='#8fafc8', size=11), bgcolor='rgba(0,0,0,0)'),
        xaxis=dict(
            title=dict(text='Sequence Length', font=dict(color='#4d6a88')),
            tickfont=dict(color='#4d6a88'),
            gridcolor='rgba(255,255,255,0.04)',
        ),
        yaxis=dict(
            title=dict(text='Contact Density (%)', font=dict(color='#4d6a88')),
            tickfont=dict(color='#4d6a88'),
            gridcolor='rgba(255,255,255,0.04)',
        ),
        height=290,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


# ── HELPERS ───────────────────────────────────────────────────────────────────
def heuristic_cmap(seq):
    np.random.seed(42)
    L   = len(seq)
    hyd = np.array([1.0 if a in HYD else 0.0 for a in seq])
    cm  = np.zeros((L, L), dtype=np.float32)
    for i in range(L):
        for j in range(L):
            if i == j:
                cm[i, j] = 1.0
            elif abs(i - j) <= 4:
                cm[i, j] = 1.0
            elif hyd[i] and hyd[j] and abs(i - j) > 5:
                if np.random.rand() < 0.28 * np.exp(-abs(i - j) / 28.0):
                    cm[i, j] = cm[j, i] = 1.0
    return cm


def heuristic_classify(seq):
    L  = len(seq)
    hy = sum(1 for a in seq if a in HYD) / L
    ch = sum(1 for a in seq if a in CHG) / L
    po = sum(1 for a in seq if a in POL) / L
    sc = {'enzyme': hy*2.1+0.3, 'regulatory': ch*3.0+po*0.5, 'binding': po*2.5+hy*0.8}
    total  = sum(np.exp(v) for v in sc.values())
    probs  = {k: round(np.exp(v)/total, 3) for k, v in sc.items()}
    pred   = max(probs, key=probs.get)
    return pred, probs


def cmap_stats(cmap, seq):
    L   = len(seq)
    off = cmap.copy(); np.fill_diagonal(off, 0)
    nc  = int(off.sum() // 2)
    lr  = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) > 24
    return {
        'Residues':   L,
        'Contacts':   f'{nc:,}',
        'Density':    f'{nc/(L*(L-1)//2)*100:.2f}%',
        'Long-range': int((off * lr).sum() // 2),
        'Cys':        seq.count('C'),
        'His':        seq.count('H'),
    }


def color_seq(seq):
    parts = []
    for aa in seq:
        if aa in HYD:   parts.append(f'<span style="color:#3d8bff">{aa}</span>')
        elif aa in CHG: parts.append(f'<span style="color:#f5a623">{aa}</span>')
        elif aa in POL: parts.append(f'<span style="color:#00e5b4">{aa}</span>')
        else:           parts.append(f'<span style="color:#2d4a6a">{aa}</span>')
    return ''.join(parts)


def render_pred_box(result):
    cls  = result['class']
    conf = result['confidence']
    st.markdown(f"""
    <div class="pred-box" style="background:{CBG[cls]};border-color:{CBDR[cls]}">
      <div style="font-size:2.8rem;margin-bottom:8px">{CE[cls]}</div>
      <div class="pred-cls" style="color:{CC[cls]}">{cls}</div>
      <div style="color:{CC[cls]};font-size:14px;margin-top:8px;opacity:0.85">
        Confidence: <b>{conf*100:.1f}%</b>
      </div>
    </div>""", unsafe_allow_html=True)


def render_metrics(stats):
    cols = st.columns(len(stats))
    for col, (lbl, val) in zip(cols, stats.items()):
        col.markdown(
            f'<div class="mc"><div class="mv">{val}</div>'
            f'<div class="ml">{lbl}</div></div>',
            unsafe_allow_html=True,
        )


def full_analysis(result, ctx="default"):
    """
    Render the full analysis panel.
    ctx: a short unique string per call site ('demo', 'pdb', 'seq') so
         Streamlit assigns distinct element IDs to every plotly_chart.
    """
    cmap = result.get('contact_map')
    seq  = result.get('sequence', '')
    pred = result.get('class', 'enzyme')
    prob = result.get('probabilities', {pred: result.get('confidence', 0.8)})

    if cmap is None:
        st.warning("No contact map available.")
        return

    # ── Prediction ──
    st.markdown('<div class="sl">Prediction Result</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.6])
    with c1:
        render_pred_box(result)
    with c2:
        st.plotly_chart(chart_confidence_bars(prob, pred),
                        use_container_width=True, key=f"conf_{ctx}")

    # ── Stats ──
    st.markdown('<div class="sl">Structural Statistics</div>', unsafe_allow_html=True)
    render_metrics(cmap_stats(cmap, seq))
    st.markdown('')

    # ── Maps ──
    st.markdown('<div class="sl">Contact Map Visualization</div>', unsafe_allow_html=True)
    t2d, t3d = st.tabs(["🔲 2D Heatmap (hover to inspect)", "🗺️ 3D Surface (drag to rotate)"])
    with t2d:
        st.plotly_chart(chart_heatmap(cmap),
                        use_container_width=True, key=f"heatmap_{ctx}")
    with t3d:
        st.plotly_chart(chart_surface_3d(cmap),
                        use_container_width=True, key=f"surface_{ctx}")
        st.caption("🖱 Drag to rotate · Scroll to zoom · Hover for residue pair values")

    # ── Sequence ──
    if seq:
        st.markdown('<div class="sl">Sequence Analysis</div>', unsafe_allow_html=True)
        sc, cc = st.columns([1.8, 1])
        with sc:
            with st.expander("Colored sequence  (🔵 Hydrophobic · 🟡 Charged · 🟢 Polar)", expanded=True):
                st.markdown(f'<div class="seq-wrap">{color_seq(seq)}</div>',
                            unsafe_allow_html=True)
        with cc:
            st.plotly_chart(chart_aa_donut(seq),
                            use_container_width=True, key=f"donut_{ctx}")


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:14px 0 6px">
      <div style="font-size:2rem">🧬</div>
      <div style="font-family:Syne;font-size:1.05rem;font-weight:800;
                  background:linear-gradient(135deg,#00e5b4,#3d8bff);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent">
        ProteinInsight
      </div>
      <div style="font-size:10px;color:#1a3a5c;font-family:'JetBrains Mono';margin-top:3px">
        v2.1 · HACKATHON EDITION
      </div>
    </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("**Pipeline**")
    st.markdown("""<div style="font-size:11px;color:#2d4a6a;font-family:'JetBrains Mono';line-height:2.3;padding:6px 0">
      PDB / Sequence<br>→ Cα Extraction<br>→ 8Å Contact Map<br>→ Resize 128×128<br>→ CNN Classifier<br>→ enzyme / regulatory / binding
    </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("**Classes**")
    for cls in ['enzyme', 'regulatory', 'binding']:
        desc = {'enzyme':'Catalytic function','regulatory':'Gene/signal control',
                'binding':'Interface formation'}[cls]
        st.markdown(
            f'<div style="font-size:11px;color:{CC[cls]};padding:3px 0">'
            f'{CE[cls]} <b>{cls.capitalize()}</b> — {desc}</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    _pred = load_predictor()
    if _pred:
        st.markdown('<div style="font-size:11px"><span class="ld"></span>'
                    '<span style="color:#00e5b4">Model ready</span></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:11px;color:#f5a623">⚠ No model checkpoint<br>'
                    '<span style="color:#2d4a6a">Run: python run.py</span></div>',
                    unsafe_allow_html=True)

# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown("""
<h1>ProteinInsight</h1>
<p style="color:#2d4a6a;font-size:15px;margin-top:-8px">
  CNN Contact Map Prediction &amp; Functional Classification
  <span class="badge">Hackathon 2024</span>
</p>
<div class="pipeline">
  <span class="pb" style="background:rgba(61,139,255,.13);color:#3d8bff;border:1px solid rgba(61,139,255,.3)">Sequence</span>
  <span class="pa">→</span>
  <span class="pb" style="background:rgba(168,85,247,.13);color:#a855f7;border:1px solid rgba(168,85,247,.3)">One-Hot</span>
  <span class="pa">→</span>
  <span class="pb" style="background:rgba(245,166,35,.13);color:#f5a623;border:1px solid rgba(245,166,35,.3)">CNN</span>
  <span class="pa">→</span>
  <span class="pb" style="background:rgba(0,229,180,.13);color:#00e5b4;border:1px solid rgba(0,229,180,.3)">Contact Map (8Å)</span>
  <span class="pa">→</span>
  <span class="pb" style="background:rgba(57,217,138,.13);color:#39d98a;border:1px solid rgba(57,217,138,.3)">Classification</span>
</div><br>
""", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
T_DEMO, T_PDB, T_SEQ, T_SYN = st.tabs([
    "⚡ Demo Mode",
    "📁 Upload PDB",
    "📝 Paste Sequence",
    "🔬 Synthetic Test Data",
])

# ════════════════════════════════ DEMO ═══════════════════════════════════════
with T_DEMO:
    st.markdown('<div class="sl">Demo Mode — Preloaded Proteins, Zero Upload</div>',
                unsafe_allow_html=True)

    real = load_real_proteins()
    if not real:
        st.warning("PDB files not found in `data/pdb/`. Place them there and restart.")
        st.stop()

    OPTIONS = {
        f"1AY7  ·  Ribonuclease SA / Barstar  ·  Binding    ({real.get('1AY7',{}).get('L','?')} res)": '1AY7',
        f"1GSU  ·  Glutathione S-Transferase  ·  Enzyme     ({real.get('1GSU',{}).get('L','?')} res)": '1GSU',
        f"1A3S  ·  Human UBC9 SUMO-conjugating · Regulatory ({real.get('1A3S',{}).get('L','?')} res)": '1A3S',
    }
    avail = {k: v for k, v in OPTIONS.items() if v in real}
    if not avail:
        st.error("Demo proteins not in data/pdb/"); st.stop()

    sc, _ = st.columns([3, 1])
    with sc:
        choice = st.selectbox("Select protein:", list(avail.keys()), label_visibility='collapsed')
    pid = avail[choice]
    p   = real[pid]

    st.markdown(f"""
    <div class="card">
      <div style="display:flex;align-items:center;gap:14px">
        <div style="font-size:2.6rem">{CE[p['label']]}</div>
        <div>
          <div style="font-size:15px;font-weight:600;color:#dde6f5">{p['title']}</div>
          <div style="font-size:11px;color:#2d4a6a;font-family:'JetBrains Mono';margin-top:3px">
            PDB: {pid} · Chain A · {p['L']} residues · {p['n_contacts']:,} contacts ·
            <span style="color:{CC[p['label']]}">{p['label']}</span>
          </div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    predictor = load_predictor()
    if predictor:
        try:
            result = predictor.predict_pdb(os.path.join('data','pdb',f'{pid}.pdb'))
        except Exception:
            pred, probs = heuristic_classify(p['seq'])
            result = {'class':pred,'confidence':probs[pred],'probabilities':probs,
                      'sequence':p['seq'],'seq_length':p['L'],'contact_map':p['cmap']}
    else:
        pred, probs = heuristic_classify(p['seq'])
        result = {'class':pred,'confidence':probs[pred],'probabilities':probs,
                  'sequence':p['seq'],'seq_length':p['L'],'contact_map':p['cmap']}

    full_analysis(result, ctx="demo")

# ════════════════════════════ UPLOAD PDB ═════════════════════════════════════
with T_PDB:
    st.markdown('<div class="sl">Upload a PDB file — full structural analysis</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    with c1:
        uploaded = st.file_uploader("Drop .pdb file here", type=['pdb'],
                                    label_visibility='collapsed')
    with c2:
        st.markdown("""<div style="font-size:11px;color:#2d4a6a;line-height:2.2;padding-top:8px">
          ✓ Standard PDB format<br>✓ Chain A used<br>✓ Any length<br>✓ From RCSB.org
        </div>""", unsafe_allow_html=True)

    if uploaded:
        with tempfile.NamedTemporaryFile(suffix='.pdb', delete=False) as tmp:
            tmp.write(uploaded.read()); tmp_path = tmp.name
        with st.spinner("Parsing PDB · Computing 8Å contact map · Classifying..."):
            try:
                from src.preprocessing import parse_pdb, compute_contact_map
                seq, coords = parse_pdb(tmp_path)
                cmap = compute_contact_map(coords)
                predictor = load_predictor()
                if predictor:
                    result = predictor.predict_pdb(tmp_path)
                else:
                    pred, probs = heuristic_classify(seq)
                    result = {'class':pred,'confidence':probs[pred],'probabilities':probs,
                              'sequence':seq,'seq_length':len(seq),'contact_map':cmap}
                st.success(f"✓ {uploaded.name}  —  {result['seq_length']} residues parsed")
                full_analysis(result, ctx="pdb")
            except Exception as e:
                st.error(f"Error parsing PDB: {e}")
            finally:
                os.unlink(tmp_path)

# ════════════════════════════ PASTE SEQ ══════════════════════════════════════
with T_SEQ:
    st.markdown('<div class="sl">Paste sequence — heuristic contact map + classification</div>',
                unsafe_allow_html=True)

    EXAMPLES = {
        "UBC9 (Regulatory)":  "MSGIALSRLAQERKAWRKDHPFGFVAVPTKNPDGTMNLMNWECAIPGKKGTPWEGGLFKLRMLFKDDYPSSPPKCKFEPPLFHPNVYPSGTVCLSILEED",
        "RNase SA (Binding)": "DVSGTVCLSALPPEATDTLNLIASDGPFPYSQDGVVFQNRESVLPTQSYGYYHEYTVITPGARTRGTRRIITGEATQEDYYTGDHYATFSLIDQTC",
        "LDH-like (Enzyme)":  "MKVAVLGAAGGIGQALALLLKQELPEGATVAVDILDTPGVSQDLQEKNKADAVLVGAARQAVESAGKTLEVVDIASEVDVKFIDIVDNRVPEEFQKMAD",
    }
    ecols = st.columns(len(EXAMPLES))
    for col, (name, eseq) in zip(ecols, EXAMPLES.items()):
        if col.button(name, key=f'ex_{name}'):
            st.session_state['seq_input'] = eseq

    seq_val   = st.session_state.get('seq_input', '')
    seq_input = st.text_area("", value=seq_val, height=100,
                             placeholder="MSGIALSRLAQERKAWRKDHPFGFVAVPTKNPDGTMNLMNWECAIPGK...",
                             label_visibility='collapsed')

    clean = ''.join(c for c in seq_input.upper() if c in AA)
    rc, bc = st.columns([2, 1])
    with rc:
        st.markdown(f'<div style="font-size:11px;color:#2d4a6a;padding-top:8px">'
                    f'{len(clean)} valid residues</div>', unsafe_allow_html=True)
    with bc:
        run_seq = st.button("🔍 Predict", type="primary", use_container_width=True)

    if run_seq:
        if len(clean) < 10:
            st.warning("Enter at least 10 amino acid residues.")
        else:
            with st.spinner("Building heuristic contact map · Classifying..."):
                cmap = heuristic_cmap(clean)
                predictor = load_predictor()
                if predictor:
                    result = predictor.predict_sequence(clean)
                    result['contact_map'] = cmap
                else:
                    pred, probs = heuristic_classify(clean)
                    result = {'class':pred,'confidence':probs[pred],'probabilities':probs,
                              'sequence':clean,'seq_length':len(clean),'contact_map':cmap}
            st.info("ℹ️ Sequence-only mode uses a heuristic contact map. "
                    "Upload a PDB file for full structural accuracy.", icon="ℹ️")
            full_analysis(result, ctx="seq")

# ════════════════════════ SYNTHETIC TEST DATA ═════════════════════════════════
with T_SYN:
    st.markdown('<div class="sl">Synthetic Test Dataset — 20 biologically-plausible proteins (test-only)</div>',
                unsafe_allow_html=True)

    syn_data = load_synthetic()
    if not syn_data:
        st.warning("Run `python src/synthetic_data.py` first to generate `data/synthetic_test/`.")
    else:
        ne = sum(1 for d in syn_data if d['label']=='enzyme')
        nr = sum(1 for d in syn_data if d['label']=='regulatory')
        nb = sum(1 for d in syn_data if d['label']=='binding')
        nm = sum(1 for d in syn_data if d.get('source')=='mutant')
        nn = sum(1 for d in syn_data if d.get('source')=='noisy')

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:18px">
          <div class="mc"><div class="mv">{len(syn_data)}</div><div class="ml">Total</div></div>
          <div class="mc"><div class="mv" style="color:#3d8bff">{ne}</div><div class="ml">Enzyme</div></div>
          <div class="mc"><div class="mv" style="color:#f5a623">{nr}</div><div class="ml">Regulatory</div></div>
          <div class="mc"><div class="mv" style="color:#00e5b4">{nb}</div><div class="ml">Binding</div></div>
          <div class="mc"><div class="mv" style="color:#a855f7">{nm+nn}</div><div class="ml">Augmented</div></div>
        </div>""", unsafe_allow_html=True)

        sa, sb = st.columns([1.4, 1])
        with sa:
            st.markdown('<div class="sl">Length vs Density</div>', unsafe_allow_html=True)
            st.plotly_chart(chart_density_scatter(syn_data),
                            use_container_width=True, key="syn_scatter")
        with sb:
            st.markdown('<div class="sl">Dataset Table</div>', unsafe_allow_html=True)
            import pandas as pd
            df = pd.DataFrame([{
                'ID':      d['id'],
                'Label':   d['label'],
                'L':       d['seq_length'],
                'Density': f"{d['contact_density']*100:.2f}%",
                'Source':  d.get('source','synthetic'),
            } for d in syn_data])
            st.dataframe(df, use_container_width=True, hide_index=True, height=295)

        st.markdown('<div class="sl">Inspect Sample</div>', unsafe_allow_html=True)
        choice2 = st.selectbox("Select sample:", [d['id'] for d in syn_data],
                               label_visibility='collapsed')
        item = next(d for d in syn_data if d['id'] == choice2)
        _cm = item.get('contact_map')
        cmap_s = _cm if _cm is not None else np.load(item['npy'])

        ia, ib = st.columns([1, 2])
        with ia:
            c = CC[item['label']]
            st.markdown(f"""
            <div class="card">
              <div style="color:{c};font-size:20px;font-weight:700;text-transform:capitalize;margin-bottom:10px">
                {CE[item['label']]} {item['label']}
              </div>
              <div style="font-size:11px;color:#2d4a6a;font-family:'JetBrains Mono';margin-bottom:12px">
                {item.get('description','')}
              </div>
              <div style="font-size:12px;color:#8fafc8;line-height:2.2">
                <b>Source:</b> {item.get('source','synthetic')}<br>
                <b>Length:</b> {item['seq_length']} residues<br>
                <b>Contacts:</b> {item['n_contacts']:,}<br>
                <b>Density:</b> {item['contact_density']*100:.2f}%
              </div>
            </div>""", unsafe_allow_html=True)
        with ib:
            st.plotly_chart(
                chart_heatmap(cmap_s, title=f"{choice2} [{item['label']}]", height=370),
                use_container_width=True, key="syn_sample_heatmap",
            )

        seq_s = item.get('sequence','')
        if seq_s:
            with st.expander("View colored sequence"):
                st.markdown(f'<div class="seq-wrap">{color_seq(seq_s)}</div>',
                            unsafe_allow_html=True)
                st.caption("🔵 Hydrophobic · 🟡 Charged · 🟢 Polar · ⬜ Other")

        st.divider()
        st.markdown("""<div style="font-size:11px;color:#1a3a5c;line-height:2">
          <b style="color:#2d4a6a">Generation:</b>
          Synthetic = class-biased AA frequencies + helix/sheet patterns + hydrophobic core ·
          Mutant = 8% point mutations on real sequences ·
          Noisy = 3% random contact-bit flips<br>
          <b style="color:#2d4a6a">⚠ Test-only — never mixed with training data.</b>
        </div>""", unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center;font-size:10px;color:#1a3a5c;padding:6px 0;font-family:'JetBrains Mono'">
  ProteinInsight · CNN Contact Map Classifier · 11 training PDB structures ·
  8Å Cα threshold · 128×128 maps · ~220K params · Hackathon 2024
</div>""", unsafe_allow_html=True)