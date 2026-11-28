"""
Multi-Doctor Dash Application with SQLite Authentication

Run: python src/dashboard/app.py  ΓåÆ  http://127.0.0.1:8050/

Architecture
  dcc.Store(id="session") holds {doctor_id, username, full_name, hospital, specialty}
  dcc.Location triggers login-vs-dashboard routing
  All 7 tabs call RiskService; Tab 7 reads from SQLite
"""
import sys, os, io, base64, json, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import dash
from dash import dcc, html, Input, Output, State, callback, dash_table, ctx, no_update
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from src.models.baseline_single_modality import SingleModalityBaseline
from src.models.risk_service import RiskService, risk_band_color
from src.models.calibration_layer import ProbabilityCalibrator
from src.evaluation.fairness_audit import SubgroupFairnessAuditor
from src.evaluation.negative_tests import MandatoryNegativeTestCampaign
from src.auth.db import (
    validate_login, get_doctor, save_assessment,
    get_doctor_assessments, delete_assessment,
    update_notes, get_all_stats, get_audit_log,
    create_account,
)
from config.config import CFG

# ΓöÇΓöÇ Bootstrap RiskService once ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("Initialising RiskService ΓÇª")
svc = RiskService()
splits    = svc.splits
test_df   = svc.test_df
train_df  = svc.train_df
all_feats = svc.all_feats
baseline = SingleModalityBaseline()
baseline.fit(train_df, [f for f in splits["feature_domains"]["cognitive"] if f in all_feats])
auditor   = SubgroupFairnessAuditor()
neg_camp  = MandatoryNegativeTestCampaign(svc.model, svc.loader)
neg_camp._svc_cache = svc

print("Pre-computing negative tests ΓÇª")
cached_neg = neg_camp.run_all_negative_tests(test_df)

def _load_ablation(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

cached_ablation_orig = _load_ablation("results/ablation_report.json")
cached_ablation_exp  = _load_ablation("results/ablation_expanded_report.json")

# ΓöÇΓöÇ Design tokens ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
BG      = "#f1f5f9"
CARD    = "#ffffff"
DARK    = "#0f172a"
MUTED   = "#64748b"
INDIGO  = "#6366f1"
PURPLE  = "#a78bfa"
MINT    = "#10b981"
AMBER   = "#f59e0b"
ROSE    = "#ef4444"
SKY     = "#0284c7"
SLATE   = "#334155"

TAB_STYLE = {"padding":"12px 16px","color":MUTED,"backgroundColor":CARD,"fontWeight":"600","fontSize":"13px"}
TAB_SEL   = {"padding":"12px 16px","color":"#3730a3","backgroundColor":"#e0e7ff","fontWeight":"700","fontSize":"13px"}

CARD_STYLE = {
    "backgroundColor":CARD,"borderRadius":"14px","padding":"22px 26px",
    "boxShadow":"0 4px 20px -2px rgba(148,163,184,0.12)","border":"1px solid #e2e8f0",
}

def card(children, style_override=None):
    return html.Div(children, style={**CARD_STYLE,**(style_override or {})})

def badge(text, bg, color):
    return html.Span(text, style={
        "backgroundColor":bg,"color":color,
        "padding":"4px 12px","borderRadius":"20px","fontSize":"12px","fontWeight":"700"
    })

def _kpi_chip(text, color):
    return html.Div(text, style={
        "backgroundColor":color+"22","color":color,
        "padding":"8px 16px","borderRadius":"8px","fontWeight":"700","fontSize":"13px"
    })

# Sample patients for Tab-1 dropdown
N_PAT = CFG["dashboard"]["n_sample_patients"]
pat_opts = []
for i in range(min(N_PAT, len(test_df))):
    r = test_df.iloc[i]
    age  = int(r["edad"])  if pd.notnull(r.get("edad"))   else 65
    rec2 = float(r["recuerdo2"]) if pd.notnull(r.get("recuerdo2")) else 4.0
    pat_opts.append({"label":f"Patient #{i+1} ΓÇö Age {age} | Recall {rec2:.1f}/8","value":i})

BATCH_TEMPLATE_COLS = ["patient_id"] + all_feats

# ΓöÇΓöÇ App ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
assets_dir = os.path.join(os.path.dirname(__file__), "assets")
app = dash.Dash(
    __name__, assets_folder=assets_dir,
    suppress_callback_exceptions=True,
    title="Dementia Risk DSS | NIA PREPARE"
)

app.layout = html.Div(style={"backgroundColor":BG,"minHeight":"100vh",
                              "fontFamily":"'Plus Jakarta Sans','Segoe UI',sans-serif"}, children=[
    dcc.Location(id="url", refresh=False),
    dcc.Store(id="session", storage_type="session"),   # persists on page refresh
    dcc.Store(id="batch-store"),
    dcc.Store(id="last-prediction"),                   # for Save Assessment
    html.Div(id="page-content"),
])


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# LOGIN PAGE
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def login_layout():
    return html.Div(style={
        "minHeight":"100vh","display":"flex","alignItems":"center","justifyContent":"center",
        "background":"linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4c1d95 100%)",
    }, children=[
        html.Div(style={
            "width":"420px","backgroundColor":CARD,"borderRadius":"20px",
            "padding":"44px 40px","boxShadow":"0 25px 60px rgba(0,0,0,0.4)",
        }, children=[
            # Logo / title
            html.Div(style={"textAlign":"center","marginBottom":"32px"}, children=[
                html.Div("≡ƒºá", style={"fontSize":"48px","marginBottom":"8px"}),
                html.H2("Dementia Risk DSS",
                        style={"margin":"0 0 4px","fontSize":"22px","fontWeight":"900","color":INDIGO}),
                html.P("Clinician Decision Support System",
                       style={"margin":0,"fontSize":"13px","color":MUTED}),
            ]),

            html.Div("Username", style={"fontSize":"12px","fontWeight":"700","color":SLATE,"marginBottom":"6px"}),
            dcc.Input(id="login-user", type="text", placeholder="e.g. dr_sharma",
                      debounce=False, n_submit=0,
                      style={"width":"100%","padding":"11px 14px","border":"1.5px solid #e2e8f0",
                             "borderRadius":"9px","fontSize":"14px","boxSizing":"border-box",
                             "outline":"none","marginBottom":"16px"}),

            html.Div("Password", style={"fontSize":"12px","fontWeight":"700","color":SLATE,"marginBottom":"6px"}),
            dcc.Input(id="login-pass", type="password", placeholder="password",
                      debounce=False, n_submit=0,
                      style={"width":"100%","padding":"11px 14px","border":"1.5px solid #e2e8f0",
                             "borderRadius":"9px","fontSize":"14px","boxSizing":"border-box",
                             "outline":"none","marginBottom":"22px"}),

            html.Button("Sign In ΓåÆ", id="login-btn", n_clicks=0, style={
                "width":"100%","padding":"13px","backgroundColor":INDIGO,"color":"#fff",
                "border":"none","borderRadius":"10px","fontSize":"15px","fontWeight":"800",
                "cursor":"pointer","letterSpacing":"0.5px",
            }),

            html.Div(id="login-error", style={"marginTop":"14px","textAlign":"center",
                                               "color":ROSE,"fontSize":"13px","fontWeight":"600"}),

            html.Div(
    style={
        "textAlign": "center",
        "marginTop": "24px",
        "padding": "15px",
        "backgroundColor": "#eef2ff",
        "borderRadius": "10px",
    },
    children=[
        html.Div(
            "New clinician?",
            style={"fontSize": "13px", "color": SLATE, "marginBottom": "6px"}
        ),
        dcc.Link(
            "CREATE YOUR ACCOUNT ΓåÆ",
            href="/register",
            id="register-link",
            style={
                "color": "#4f46e5",
                "fontWeight": "900",
                "textDecoration": "underline",
                "fontSize": "15px",
            }
        ),
    ]
),
        ])
    ])


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# REGISTER PAGE
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def register_layout():
    return html.Div(style={
        "minHeight":"100vh","display":"flex","alignItems":"center","justifyContent":"center",
        "background":"linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4c1d95 100%)",
    }, children=[
        html.Div(style={
            "width":"460px","backgroundColor":CARD,"borderRadius":"20px",
            "padding":"44px 40px","boxShadow":"0 25px 60px rgba(0,0,0,0.4)",
        }, children=[
            # Logo / title
            html.Div(style={"textAlign":"center","marginBottom":"32px"}, children=[
                html.Div("≡ƒºá", style={"fontSize":"48px","marginBottom":"8px"}),
                html.H2("Create Account",
                        style={"margin":"0 0 4px","fontSize":"22px","fontWeight":"900","color":INDIGO}),
                html.P("Join the Dementia Risk DSS",
                       style={"margin":0,"fontSize":"13px","color":MUTED}),
            ]),

            html.Div("Full Name", style={"fontSize":"12px","fontWeight":"700","color":SLATE,"marginBottom":"6px"}),
            dcc.Input(id="reg-name", type="text", placeholder="e.g. Dr. Sarah Wilson",
                      debounce=False, n_submit=0,
                      style={"width":"100%","padding":"11px 14px","border":"1.5px solid #e2e8f0",
                             "borderRadius":"9px","fontSize":"14px","boxSizing":"border-box",
                             "outline":"none","marginBottom":"16px"}),

            html.Div("Username", style={"fontSize":"12px","fontWeight":"700","color":SLATE,"marginBottom":"6px"}),
            dcc.Input(id="reg-user", type="text", placeholder="e.g. dr_wilson",
                      debounce=False, n_submit=0,
                      style={"width":"100%","padding":"11px 14px","border":"1.5px solid #e2e8f0",
                             "borderRadius":"9px","fontSize":"14px","boxSizing":"border-box",
                             "outline":"none","marginBottom":"16px"}),

            html.Div("Password", style={"fontSize":"12px","fontWeight":"700","color":SLATE,"marginBottom":"6px"}),
            dcc.Input(id="reg-pass", type="password", placeholder="Create a password",
                      debounce=False, n_submit=0,
                      style={"width":"100%","padding":"11px 14px","border":"1.5px solid #e2e8f0",
                             "borderRadius":"9px","fontSize":"14px","boxSizing":"border-box",
                             "outline":"none","marginBottom":"16px"}),

            html.Div("Hospital / Clinic", style={"fontSize":"12px","fontWeight":"700","color":SLATE,"marginBottom":"6px"}),
            dcc.Input(id="reg-hospital", type="text", placeholder="e.g. City General Hospital",
                      debounce=False, n_submit=0,
                      style={"width":"100%","padding":"11px 14px","border":"1.5px solid #e2e8f0",
                             "borderRadius":"9px","fontSize":"14px","boxSizing":"border-box",
                             "outline":"none","marginBottom":"16px"}),

            html.Div("Specialty", style={"fontSize":"12px","fontWeight":"700","color":SLATE,"marginBottom":"6px"}),
            dcc.Input(id="reg-specialty", type="text", placeholder="e.g. Neurology",
                      debounce=False, n_submit=0,
                      style={"width":"100%","padding":"11px 14px","border":"1.5px solid #e2e8f0",
                             "borderRadius":"9px","fontSize":"14px","boxSizing":"border-box",
                             "outline":"none","marginBottom":"22px"}),

            html.Button("Create Account ΓåÆ", id="register-btn", n_clicks=0, style={
                "width":"100%","padding":"13px","backgroundColor":MINT,"color":"#fff",
                "border":"none","borderRadius":"10px","fontSize":"15px","fontWeight":"800",
                "cursor":"pointer","letterSpacing":"0.5px",
            }),

            html.Div(id="register-error", style={"marginTop":"14px","textAlign":"center",
                                                   "color":ROSE,"fontSize":"13px","fontWeight":"600"}),

            html.Hr(style={"borderColor":"#e2e8f0","margin":"24px 0"}),
            html.Div(style={"textAlign":"center","marginTop":"8px"}, children=[
                html.Span("Already have an account?  ", style={"fontSize":"13px","color":MUTED}),
                dcc.Link("Sign in ΓåÆ", href="/login", id="login-link", style={
                    "color":INDIGO,"fontWeight":"700","textDecoration":"none","fontSize":"13px"
                }),
            ]),
        ])
    ])


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# MAIN DASHBOARD LAYOUT
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def dashboard_layout(doctor: dict):
    is_admin = doctor["username"] == "admin"
    return html.Div(style={"padding":"22px"}, children=[

        # ΓöÇΓöÇ Personalized header ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
        html.Div(style={**CARD_STYLE,"marginBottom":"22px",
                        "display":"flex","justifyContent":"space-between","alignItems":"center"},
                 children=[
            html.Div([
                html.Div(style={"display":"flex","alignItems":"center","gap":"12px"}, children=[
                    html.Div("≡ƒºá", style={"fontSize":"28px"}),
                    html.Div([
                        html.H1("Dementia Early-Risk DSS",
                                style={"margin":"0 0 2px","fontSize":"18px","fontWeight":"800","color":INDIGO}),
                        html.P(f"NIA PREPARE / MHAS  ┬╖  Risk estimate only ΓÇö NOT a diagnosis",
                               style={"margin":0,"fontSize":"11px","color":MUTED}),
                    ])
                ]),
            ]),
            html.Div(style={"display":"flex","alignItems":"center","gap":"14px"}, children=[
                html.Div(style={"textAlign":"right"}, children=[
                    html.Div(f"≡ƒæñ {doctor['full_name']}",
                             style={"fontWeight":"800","fontSize":"14px","color":SLATE}),
                    html.Div(f"{doctor['specialty']}  ┬╖  {doctor['hospital']}",
                             style={"fontSize":"11px","color":MUTED}),
                ]),
                html.Div(style={"display":"flex","gap":"8px","flexDirection":"column"}, children=[
                    badge("AUROC 0.9778", "#e0e7ff", "#3730a3"),
                    badge("ECE 0.0013 Γ£ô", "#d1fae5", "#065f46"),
                ]),
                html.Button("Logout", id="logout-btn", n_clicks=0, style={
                    "padding":"8px 16px","backgroundColor":"#fee2e2","color":ROSE,
                    "border":"1px solid #fca5a5","borderRadius":"8px",
                    "fontWeight":"700","fontSize":"12px","cursor":"pointer"
                }),
            ]),
        ]),

        dcc.Tabs(id="main-tabs", value="tab-calc",
                 colors={"border":"#e2e8f0","primary":INDIGO,"background":CARD},
                 children=[
            dcc.Tab(label="Population Analytics", value="tab-population", style=TAB_STYLE, selected_style=TAB_SEL),
            dcc.Tab(label="≡ƒ⌐║ Calculator",        value="tab-calc",     style=TAB_STYLE, selected_style=TAB_SEL),
            dcc.Tab(label="≡ƒæÑ Cohort Screening",   value="tab-cohort",   style=TAB_STYLE, selected_style=TAB_SEL),
            dcc.Tab(label="≡ƒôë Calibration",        value="tab-calib",    style=TAB_STYLE, selected_style=TAB_SEL),
            dcc.Tab(label="ΓÜû∩╕Å Fairness",           value="tab-fair",     style=TAB_STYLE, selected_style=TAB_SEL),
            dcc.Tab(label="≡ƒ¢í∩╕Å Negative Tests",     value="tab-nt",       style=TAB_STYLE, selected_style=TAB_SEL),
            dcc.Tab(label="≡ƒº¼ Ablation",           value="tab-ablation", style=TAB_STYLE, selected_style=TAB_SEL),
            dcc.Tab(label="≡ƒôï My Patients",        value="tab-mypts",    style=TAB_STYLE, selected_style=TAB_SEL),
        ] + ([dcc.Tab(label="≡ƒöæ Admin", value="tab-admin", style=TAB_STYLE, selected_style=TAB_SEL)]
             if is_admin else [])),

        html.Div(id="tab-content", style={"marginTop":"22px"}),
    ])


# ΓöÇΓöÇ Routing: login Γåö register Γåö dashboard ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
@callback(Output("page-content","children"),
          [Input("session","data"), Input("url","pathname")])
def route(session, pathname):
    print("ROUTE CHECK:", repr(pathname))
    if session and session.get("doctor_id"):
        doc = get_doctor(session["doctor_id"])
        if doc:
            return dashboard_layout(doc)
    # Not logged in: show login or register based on URL
    if pathname and pathname == "/register":
        return register_layout()
    return login_layout()


# ΓöÇΓöÇ Login callback ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
@callback(
    [Output("session","data"), Output("login-error","children")],
    [Input("login-btn","n_clicks"),
     Input("login-user","n_submit"),
     Input("login-pass","n_submit")],
    [State("login-user","value"), State("login-pass","value")],
    prevent_initial_call=True,
)
def do_login(n_clicks, ns_user, ns_pass, username, password):
    if not username or not password:
        return no_update, "Please enter both username and password."
    doc = validate_login(username, password)
    if doc:
        session_data = {
            "doctor_id": doc["id"],
            "username":  doc["username"],
            "full_name": doc["full_name"],
            "hospital":  doc["hospital"],
            "specialty": doc["specialty"],
        }
        return session_data, ""
    return no_update, "Γ¥î Invalid username or password."


# ΓöÇΓöÇ Register callback ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
@callback(
    [Output("session","data", allow_duplicate=True), Output("register-error","children")],
    Input("register-btn","n_clicks"),
    [State("reg-name","value"), State("reg-user","value"), State("reg-pass","value"),
     State("reg-hospital","value"), State("reg-specialty","value")],
    prevent_initial_call=True,
)
def do_register(n, full_name, username, password, hospital, specialty):
    if not n:
        return no_update, ""
    if not full_name or not username or not password:
        return no_update, "Please fill in name, username, and password."
    result = create_account(
        username=username, password=password, full_name=full_name,
        hospital=hospital or "General Hospital",
        specialty=specialty or "Neurology",
    )
    if result["success"]:
        doc = result["doctor"]
        session_data = {
            "doctor_id": doc["id"],
            "username":  doc["username"],
            "full_name": doc["full_name"],
            "hospital":  doc["hospital"],
            "specialty": doc["specialty"],
        }
        return session_data, ""
    return no_update, f"Γ¥î {result['error']}"


# ΓöÇΓöÇ Logout ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
@callback(
    Output("session","data", allow_duplicate=True),
    Input("logout-btn","n_clicks"),
    prevent_initial_call=True,
)
def do_logout(n):
    if n:
        return {}
    return no_update


# ΓöÇΓöÇ Tab router ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
@callback(Output("tab-content","children"),
          [Input("main-tabs","value"), Input("session","data")])
def route_tab(tab, session):
    if not session or not session.get("doctor_id"):
        return []
    doctor_id = session["doctor_id"]
    if tab == "tab-population": return render_population_analytics()
    if tab == "tab-calc":     return _layout_calculator()
    if tab == "tab-cohort":   return _layout_cohort()
    if tab == "tab-calib":    return _layout_calibration()
    if tab == "tab-fair":     return _layout_fairness()
    if tab == "tab-nt":       return _layout_neg_tests()
    if tab == "tab-ablation": return _layout_ablation()
    if tab == "tab-mypts":    return _layout_my_patients(doctor_id)
    if tab == "tab-admin":    return _layout_admin()
    return []


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# TAB 1 ΓÇö CLINICIAN CALCULATOR  (with Save Assessment button)
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def _slider(sid, label, mn, mx, step, val, vid):
    return [
        html.Div(style={"display":"flex","justifyContent":"space-between","marginTop":"10px"}, children=[
            html.Label(label, style={"fontSize":"12px","color":DARK,"fontWeight":"600"}),
            html.Span(id=vid, style={"backgroundColor":"#e0e7ff","color":"#3730a3",
                                      "padding":"2px 8px","borderRadius":"5px",
                                      "fontSize":"11px","fontWeight":"700"}),
        ]),
        dcc.Slider(id=sid, min=mn, max=mx, step=step, value=val,
                   marks={mn:str(mn), mx:str(mx)}, tooltip={"always_visible":False}),
    ]


def _layout_calculator():
    return html.Div(style={"display":"grid","gridTemplateColumns":"340px 1fr","gap":"22px"}, children=[
        # ΓöÇΓöÇ Left: controls
        card([
            html.H3("Patient Parameters", style={"marginTop":0,"color":INDIGO,"fontWeight":"700","fontSize":"15px"}),
            html.Label("Sample Patient:", style={"fontSize":"12px","fontWeight":"700","color":DARK}),
            dcc.Dropdown(id="pat-drop", options=pat_opts, value=0, clearable=False,
                         style={"fontSize":"13px","marginBottom":"12px"}),
            html.Hr(style={"borderColor":"#e2e8f0","margin":"12px 0"}),

            html.Div("≡ƒºá COGNITIVE", style={"fontSize":"11px","fontWeight":"800","color":MINT,
                                             "letterSpacing":"1px","marginBottom":"8px"}),
            *_slider("sl-rec1","Immediate Recall (0-8)",0,8,0.5,4.0,"val-rec1"),
            *_slider("sl-rec2","Delayed Recall (0-8)",0,8,0.5,3.0,"val-rec2"),
            *_slider("sl-vscan","Visual Scan (0-60)",0,60,5,25.0,"val-vscan"),
            *_slider("sl-orient","Orientation (0-3)",0,3,1,2.0,"val-orient"),
            *_slider("sl-ser7","Serial-7 (0-5)",0,5,1,3.0,"val-ser7"),

            html.Div("≡ƒæñ DEMOGRAPHIC", style={"fontSize":"11px","fontWeight":"800","color":INDIGO,
                                               "letterSpacing":"1px","margin":"12px 0 8px"}),
            *_slider("sl-age","Age (years)",50,95,1,72.0,"val-age"),
            *_slider("sl-educ","Education (yrs)",0,20,1,6.0,"val-educ"),
            html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"8px","marginTop":"4px"}, children=[
                dcc.Checklist(id="chk-sex",   options=[{"label":" Male","value":1}],  value=[1], style={"fontSize":"13px"}),
                dcc.Checklist(id="chk-urban", options=[{"label":" Urban","value":1}], value=[1], style={"fontSize":"13px"}),
            ]),

            html.Div("≡ƒÅÑ CLINICAL", style={"fontSize":"11px","fontWeight":"800","color":ROSE,
                                            "letterSpacing":"1px","margin":"12px 0 8px"}),
            *_slider("sl-depr","Depression (CES-D 0-9)",0,9,1,2.0,"val-depr"),
            *_slider("sl-adl","ADL Limitations (0-5)",0,5,1,0.0,"val-adl"),
            html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"8px","marginTop":"4px"}, children=[
                dcc.Checklist(id="chk-htn",    options=[{"label":" Hypertension","value":1}], value=[0], style={"fontSize":"13px"}),
                dcc.Checklist(id="chk-diab",   options=[{"label":" Diabetes","value":1}],     value=[0], style={"fontSize":"13px"}),
                dcc.Checklist(id="chk-stroke", options=[{"label":" Stroke Hx","value":1}],    value=[0], style={"fontSize":"13px"}),
                dcc.Checklist(id="chk-heart",  options=[{"label":" Heart Dis.","value":1}],   value=[0], style={"fontSize":"13px"}),
            ]),

            html.Div("≡ƒÅâ BEHAVIORAL", style={"fontSize":"11px","fontWeight":"800","color":AMBER,
                                              "letterSpacing":"1px","margin":"12px 0 8px"}),
            html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"8px"}, children=[
                dcc.Checklist(id="chk-exer",   options=[{"label":" Exercise 3├ù/wk","value":1}], value=[0], style={"fontSize":"13px"}),
                dcc.Checklist(id="chk-puzz",   options=[{"label":" Puzzles","value":1}],         value=[1], style={"fontSize":"13px"}),
                dcc.Checklist(id="chk-social", options=[{"label":" Social club","value":1}],     value=[0], style={"fontSize":"13px"}),
                dcc.Checklist(id="chk-tech",   options=[{"label":" Tech use","value":1}],        value=[1], style={"fontSize":"13px"}),
            ]),

            dcc.Checklist(id="chk-techview",
                          options=[{"label":" Show technical SHAP waterfall","value":"show"}],
                          value=[], style={"marginTop":"16px","fontSize":"13px","color":MUTED}),
        ]),

        # ΓöÇΓöÇ Right: output + save
        html.Div([
            html.Div(id="risk-card", style={**CARD_STYLE,"marginBottom":"18px"}),
            card([
                html.Div(style={"display":"flex","justifyContent":"space-between",
                                "alignItems":"center","marginBottom":"12px"}, children=[
                    html.H3("Clinical Explanation", style={"margin":0,"color":INDIGO,"fontWeight":"700","fontSize":"15px"}),
                    html.Span(id="latency-badge", style={"backgroundColor":"#f1f5f9","color":MUTED,
                                                          "padding":"3px 10px","borderRadius":"6px",
                                                          "fontSize":"11px","fontWeight":"700"}),
                ]),
                html.Div(id="narrative-sentences"),
                html.Div(id="narrative-summary", style={"marginTop":"14px","padding":"12px",
                          "backgroundColor":"#f8fafc","borderRadius":"8px",
                          "fontSize":"13px","color":MUTED,"lineHeight":"1.6"}),
                html.Div(id="shap-technical", style={"marginTop":"14px"}),

                html.Hr(style={"borderColor":"#e2e8f0","margin":"18px 0"}),
                html.Div("Save to My Patients:", style={"fontSize":"12px","fontWeight":"700","color":SLATE,"marginBottom":"8px"}),
                html.Div(style={"display":"flex","gap":"10px","alignItems":"center"}, children=[
                    dcc.Input(id="save-label", type="text", placeholder="Patient label (e.g. Mrs. K, age 74)",
                              style={"flex":"1","padding":"9px 12px","border":"1.5px solid #e2e8f0",
                                     "borderRadius":"8px","fontSize":"13px","boxSizing":"border-box"}),
                    html.Button("≡ƒÆ╛ Save", id="save-btn", n_clicks=0, style={
                        "padding":"9px 20px","backgroundColor":INDIGO,"color":"#fff",
                        "border":"none","borderRadius":"8px","fontWeight":"700",
                        "fontSize":"13px","cursor":"pointer","whiteSpace":"nowrap",
                    }),
                ]),
                html.Div(id="save-status", style={"marginTop":"8px","fontSize":"12px","color":MINT,"fontWeight":"700"}),
            ]),
        ]),
    ])


# Populate sliders from sample dropdown
@callback(
    [Output("sl-rec1","value"),Output("sl-rec2","value"),Output("sl-vscan","value"),
     Output("sl-orient","value"),Output("sl-ser7","value"),Output("sl-age","value"),
     Output("sl-educ","value"),Output("chk-sex","value"),Output("chk-urban","value"),
     Output("chk-htn","value"),Output("chk-diab","value"),Output("chk-stroke","value"),
     Output("chk-heart","value"),Output("chk-exer","value"),Output("chk-puzz","value"),
     Output("chk-social","value"),Output("chk-tech","value")],
    Input("pat-drop","value"),
)
def populate_sliders(idx):
    if idx is None: idx=0
    r = test_df.iloc[idx]
    def g(col,dflt): return float(r[col]) if col in r and pd.notnull(r[col]) else dflt
    def b(col): return [1] if g(col,0)==1 else []
    return (g("recuerdo1",2),g("recuerdo2",3),g("visualscan",25),g("orientacion",2),g("serial7",3),
            g("edad",72),g("educacion",6),b("sexo"),b("urbano"),b("hipertension"),b("diabetes"),
            b("embolia"),b("infarto"),b("ejer_3_por_sem"),b("cruci_rompe"),b("asiste_club"),b("comu_telef_comp"))


# Badge display updates
@callback(
    [Output("val-rec1","children"),Output("val-rec2","children"),Output("val-vscan","children"),
     Output("val-orient","children"),Output("val-ser7","children"),
     Output("val-age","children"),Output("val-educ","children"),
     Output("val-depr","children"),Output("val-adl","children")],
    [Input("sl-rec1","value"),Input("sl-rec2","value"),Input("sl-vscan","value"),
     Input("sl-orient","value"),Input("sl-ser7","value"),
     Input("sl-age","value"),Input("sl-educ","value"),Input("sl-depr","value"),Input("sl-adl","value")]
)
def update_badges(r1,r2,vs,ori,s7,age,edu,dep,adl):
    return f"{r1:.1f}/8",f"{r2:.1f}/8",f"{vs:.0f}/60",f"{ori:.0f}/3",f"{s7:.0f}/5",\
           f"{age:.0f} yrs",f"{edu:.0f} yrs",f"{dep:.0f}/9",f"{adl:.0f}/5"


# Main prediction callback
@callback(
    [Output("risk-card","children"),Output("narrative-sentences","children"),
     Output("narrative-summary","children"),Output("latency-badge","children"),
     Output("shap-technical","children"),Output("last-prediction","data")],
    [Input("sl-rec1","value"),Input("sl-rec2","value"),Input("sl-vscan","value"),
     Input("sl-orient","value"),Input("sl-ser7","value"),Input("sl-age","value"),
     Input("sl-educ","value"),Input("sl-depr","value"),Input("sl-adl","value"),
     Input("chk-sex","value"),Input("chk-urban","value"),
     Input("chk-htn","value"),Input("chk-diab","value"),
     Input("chk-stroke","value"),Input("chk-heart","value"),
     Input("chk-exer","value"),Input("chk-puzz","value"),
     Input("chk-social","value"),Input("chk-tech","value"),
     Input("chk-techview","value")]
)
def update_prediction(r1,r2,vs,ori,s7,age,edu,dep,adl,
                       sex,urban,htn,diab,stroke,heart,exer,puzz,social,tech,techview):
    row = {
        "recuerdo1":r1,"recuerdo2":r2,"visualscan":vs,"orientacion":ori,"serial7":s7,
        "edad":age,"educacion":edu,"n_sint_depr":dep,"n_abvd":adl,
        "sexo":1 if sex else 0,"urbano":1 if urban else 0,
        "hipertension":1 if htn else 0,"diabetes":1 if diab else 0,
        "embolia":1 if stroke else 0,"infarto":1 if heart else 0,
        "ejer_3_por_sem":1 if exer else 0,"cruci_rompe":1 if puzz else 0,
        "asiste_club":1 if social else 0,"comu_telef_comp":1 if tech else 0,
    }
    result = svc.predict(row)

    if result.get("abstain"):
        abst = html.Div(style={"backgroundColor":"#fef9c3","border":"1px solid #fde047",
                                "borderRadius":"10px","padding":"16px"},
                        children=[html.Strong("ΓÜá Abstaining:"),html.Span(" "+result["reason"])])
        return abst,[],""," -- ms",[],None

    if result.get("error"):
        err = html.Div(style={"backgroundColor":"#fee2e2","border":"1px solid #f87171",
                               "borderRadius":"10px","padding":"16px"},
                       children=[html.Strong("Γ¥î Invalid Input: "),html.Span(str(result["messages"]))])
        return err,[],""," -- ms",[],None

    p=result["risk_calibrated"]; band=result["risk_band"]
    raw=result["risk_raw"]; lat=result["latency_ms"]
    sents=result["sentences"]; summ=result["summary"]

    band_colors={"Low":("#d1fae5","#065f46",MINT),"Moderate":("#fef3c7","#92400e",AMBER),
                 "High":("#fee2e2","#991b1b",ROSE),"Very High":("#fce7f3","#831843","#db2777")}
    bg,txt,score_c=band_colors.get(band,("#f1f5f9",DARK,INDIGO))

    matrix, _ = svc.build_matrix_with_unknowns(pd.DataFrame([row]))
    baseline_probability = baseline.predict_proba(matrix)[0]
    risk_card = html.Div(style={"display":"flex","justifyContent":"space-between","alignItems":"center"}, children=[
        html.Div([
            html.Div("CALIBRATED RISK PROBABILITY",style={"fontSize":"10px","color":MUTED,"fontWeight":"700","letterSpacing":"1px"}),
            html.Div(f"{p*100:.1f}%",style={"fontSize":"44px","fontWeight":"900","color":score_c,"lineHeight":"1.1"}),
            html.Div(f"Cognitive-only baseline: {baseline_probability:.1%}", style={"fontSize":"11px","color":MUTED}),
            html.Div(f"Uncalibrated GBDT: {raw*100:.1f}%",style={"fontSize":"11px","color":MUTED}),
        ]),
        html.Div([
            html.Span(f"ΓùÅ {band.upper()} RISK",
                      style={"backgroundColor":bg,"color":txt,"padding":"8px 18px","borderRadius":"12px",
                             "fontWeight":"800","fontSize":"13px","display":"block"}),
            html.Div("Risk estimate only ΓÇö not a diagnosis",style={"fontSize":"10px","color":MUTED,"marginTop":"6px"}),
        ])
    ])

    narrative_els=[
        html.Div(style={"display":"flex","alignItems":"flex-start","gap":"10px","marginBottom":"10px"},children=[
            html.Span("ΓùÅ",style={"color":ROSE if "increases" in s else SKY,"fontSize":"16px","lineHeight":"1.4"}),
            html.Span(s,style={"fontSize":"13px","color":DARK,"lineHeight":"1.6"})
        ]) for s in sents
    ] or [html.P("No significant drivers identified.",style={"color":MUTED,"fontSize":"13px"})]

    tech_content=[]
    if "show" in (techview or []) and result.get("technical"):
        items = sorted(result["shap"], key=lambda item: abs(item["shap"]), reverse=True)
        shown = items[:12]
        labels = [item["label"] for item in shown]
        impacts = [item["shap"] for item in shown]
        if len(items) > len(shown):
            labels.append("Other features (combined)")
            impacts.append(sum(item["shap"] for item in items[len(shown):]))
        base = result["technical"]["base_value"]
        starts = base + np.cumsum([0.0] + impacts[:-1])
        fig = go.Figure(go.Bar(
            x=impacts, base=starts, y=labels, orientation="h",
            marker_color=[ROSE if delta > 0 else SKY for delta in impacts],
            customdata=impacts, hovertemplate="%{y}: %{customdata:+.3f}<extra></extra>",
        ))
        fig.add_vline(x=base, line_dash="dot", annotation_text="Base")
        fig.add_vline(x=base + sum(impacts), line_dash="dash", annotation_text="Prediction")
        fig.update_layout(margin=dict(l=10,r=10,t=20,b=20),
                          paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          xaxis=dict(title="Raw model log-odds",color=MUTED,gridcolor="#e2e8f0"),
                          yaxis=dict(color=DARK,tickfont=dict(size=10)),
                          font=dict(color=DARK,family="Plus Jakarta Sans, sans-serif"))
        tech_content=[html.H4("Technical SHAP Waterfall",style={"color":MUTED,"fontWeight":"700","fontSize":"13px"}),
                      dcc.Graph(figure=fig,style={"height":"320px"})]

    # Store result for Save button
    prediction_store = {
        "row": row, "risk_pct": round(p*100,1), "risk_band": band,
        "top_driver": sents[0][:80] if sents else "",
        "narrative": "\n".join(sents),
    }

    unknown_note = []
    if result.get("unknown_features"):
        n=len(result["unknown_features"])
        unknown_note=[html.Div(f"Γä╣ {n} feature(s) assumed population average: "
                               +", ".join(result["unknown_features"][:4]),
                               style={"fontSize":"11px","color":MUTED,"marginTop":"8px","fontStyle":"italic"})]

    return risk_card, narrative_els+unknown_note, summ, f"ΓÜí {lat:.1f} ms", tech_content, prediction_store


# Save assessment callback
@callback(
    Output("save-status","children"),
    Input("save-btn","n_clicks"),
    [State("save-label","value"),State("last-prediction","data"),State("session","data"),
     State("sl-age","value"),State("chk-sex","value")],
    prevent_initial_call=True,
)
def save_patient(n, label, pred_data, session, age, sex):
    if not n or not pred_data or not session or not session.get("doctor_id"):
        return ""
    if not label:
        label = f"Patient (Age {int(age or 0)})"
    sex_str = "Male" if sex else "Female"
    save_assessment(
        doctor_id=session["doctor_id"],
        patient_label=label,
        age=float(age or 0),
        sex=sex_str,
        risk_pct=pred_data["risk_pct"],
        risk_band=pred_data["risk_band"],
        top_driver=pred_data["top_driver"],
        narrative=pred_data["narrative"],
        feature_dict=pred_data["row"],
        result_dict=pred_data,
    )
    return f"Γ£ô Saved ΓÇö {label} ({pred_data['risk_pct']:.1f}% {pred_data['risk_band']} risk)"


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# TAB 2 ΓÇö COHORT SCREENING
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def _layout_cohort():
    return html.Div([
        card([
            html.H3("Cohort Batch Screening",style={"marginTop":0,"color":INDIGO,"fontWeight":"700","fontSize":"15px"}),
            html.P("Upload CSV/Excel. All predictions use the same RiskService as Tab 1.",
                   style={"color":MUTED,"fontSize":"13px","marginBottom":"14px"}),
            html.Div(style={"display":"flex","gap":"12px","alignItems":"center","marginBottom":"16px"},children=[
                dcc.Upload(id="upload-batch",
                           children=html.Div(["≡ƒôé Drag & Drop or ",html.A("Browse CSV/Excel")],
                                             style={"textAlign":"center","padding":"18px","cursor":"pointer","color":INDIGO}),
                           style={"border":f"2px dashed {INDIGO}","borderRadius":"10px","flex":"1",
                                  "backgroundColor":"#eef2ff"},multiple=False),
            ]),
            html.Div(id="upload-status"),
        ],{"marginBottom":"18px"}),
        html.Div(id="batch-table-container"),
        html.Div(id="patient-report-panel"),
    ])


@callback(
    [Output("batch-store","data"),Output("upload-status","children"),Output("batch-table-container","children")],
    Input("upload-batch","contents"),
    State("upload-batch","filename"),
    prevent_initial_call=True,
)
def process_upload(contents, filename):
    if contents is None: return None,"",[],
    _,content_string=contents.split(",")
    decoded=base64.b64decode(content_string)
    try:
        df=pd.read_csv(io.StringIO(decoded.decode("utf-8"))) if filename.endswith(".csv") else pd.read_excel(io.BytesIO(decoded))
    except Exception as e:
        return None,html.Div(f"Γ¥î Parse error: {e}",style={"color":ROSE}),[]

    clean_df,problems=svc.validate_batch(df)
    out_df=svc.predict_batch(df)
    status=[html.P(f"Γ£à {len(out_df)} patients processed | {len(problems)} issue(s).",
                   style={"color":MINT,"fontWeight":"700","fontSize":"13px"})]
    if problems:
        for p in problems[:5]:
            status.append(html.P(f"Row {p['row']}: {p['message']}",style={"color":ROSE,"fontSize":"12px"}))

    cols_show=[c for c in ["edad","sexo","risk_calibrated","risk_band","data_quality_flag"] if c in out_df.columns]
    disp_df=out_df[cols_show].copy()
    if "risk_calibrated" in disp_df.columns:
        disp_df["risk_calibrated"]=disp_df["risk_calibrated"].apply(lambda x: f"{x*100:.1f}%" if pd.notnull(x) else "ERROR")

    table_card=card([
        html.H4("Batch Results ΓÇö click a row to see full report",style={"color":INDIGO,"fontWeight":"700","marginTop":0}),
        dash_table.DataTable(id="batch-table",
            columns=[{"name":c,"id":c} for c in disp_df.columns],
            data=disp_df.to_dict("records"),row_selectable="single",
            sort_action="native",filter_action="native",page_size=15,
            style_table={"overflowX":"auto"},
            style_header={"backgroundColor":"#f8fafc","fontWeight":"700","fontSize":"12px","color":MUTED},
            style_cell={"fontSize":"13px","padding":"8px 12px","color":DARK},
            style_data_conditional=[
                {"if":{"filter_query":"{risk_band} = 'High'"},   "backgroundColor":"#fee2e2"},
                {"if":{"filter_query":"{risk_band} = 'Very High'"},"backgroundColor":"#fce7f3"},
                {"if":{"filter_query":"{risk_band} = 'Low'"},    "backgroundColor":"#d1fae5"},
                {"if":{"filter_query":"{risk_band} = 'Moderate'"},"backgroundColor":"#fef3c7"},
            ]),
    ])
    return out_df.to_json(date_format="iso",orient="split"),status,table_card


@callback(Output("patient-report-panel","children"),
          [Input("batch-table","selected_rows"),Input("batch-store","data")],
          prevent_initial_call=True)
def show_patient_report(selected_rows, store_data):
    if not selected_rows or store_data is None: return []
    idx=selected_rows[0]
    df=pd.read_json(io.StringIO(store_data),orient="split")
    row=df.iloc[idx]
    result=svc.explain_single_from_batch(row)
    if result.get("abstain"): return card([html.P(f"ΓÜá {result['reason']}",style={"color":AMBER})])
    if result.get("error"):   return card([html.P(f"Γ¥î {result['messages']}",style={"color":ROSE})])
    p=result["risk_calibrated"]; band=result["risk_band"]
    bc={"Low":("#d1fae5","#065f46"),"Moderate":("#fef3c7","#92400e"),"High":("#fee2e2","#991b1b"),"Very High":("#fce7f3","#831843")}
    bg,tc=bc.get(band,("#f1f5f9",DARK))
    return card([
        html.Div(style={"display":"flex","justifyContent":"space-between","alignItems":"center","marginBottom":"14px"},children=[
            html.H3(f"Patient Report ΓÇö Row {idx+1}",style={"margin":0,"color":INDIGO,"fontWeight":"700","fontSize":"15px"}),
            html.Span(f"{p*100:.1f}% ΓÇö {band} Risk",
                      style={"backgroundColor":bg,"color":tc,"padding":"6px 14px","borderRadius":"10px","fontWeight":"800","fontSize":"13px"}),
        ]),
        html.Div([html.Div(style={"display":"flex","alignItems":"flex-start","gap":"10px","marginBottom":"8px"},children=[
            html.Span("ΓùÅ",style={"color":ROSE if "increases" in s else SKY,"fontSize":"16px"}),
            html.Span(s,style={"fontSize":"13px","color":DARK,"lineHeight":"1.6"})
        ]) for s in result["sentences"]]),
        html.Div(result["summary"],style={"backgroundColor":"#f8fafc","borderRadius":"8px","padding":"12px",
                                          "fontSize":"13px","color":MUTED,"marginTop":"12px","lineHeight":"1.6"}),
    ],{"marginTop":"18px"})


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# TAB 3 ΓÇö CALIBRATION
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def render_population_analytics():
    iso_p  = svc.model.predict_proba(test_df, method="isotonic")
    df_vis = test_df.copy()
    df_vis["risk_score"]  = iso_p
    df_vis["risk_pct"]    = (iso_p * 100).round(1)
    df_vis["risk_bucket"] = pd.cut(iso_p, bins=[0,.20,.50,float("inf")], right=False,
                                   labels=["Low (<20%)","Moderate (20-50%)","High (ΓëÑ50%)"])

    # Risk distribution histogram
    fig_dist = go.Figure()
    for bucket, color in [("Low (<20%)", MINT), ("Moderate (20-50%)", AMBER), ("High (ΓëÑ50%)", ROSE)]:
        mask = df_vis["risk_bucket"] == bucket
        fig_dist.add_trace(go.Histogram(
            x=df_vis.loc[mask,"risk_score"], name=bucket,
            nbinsx=20, marker_color=color, opacity=0.8,
        ))
    fig_dist.update_layout(
        barmode="stack",
        title=dict(text="Cohort Risk Score Distribution", font=dict(size=13, color=DARK), x=0),
        xaxis=dict(title="Predicted Risk Score", color=MUTED),
        yaxis=dict(title="Patient Count", color=MUTED),
        height=300,
    )

    # Age vs Risk scatter
    fig_age = go.Figure()
    for bucket, color in [("Low (<20%)", MINT), ("Moderate (20-50%)", AMBER), ("High (ΓëÑ50%)", ROSE)]:
        mask = df_vis["risk_bucket"] == bucket
        fig_age.add_trace(go.Scatter(
            x=df_vis.loc[mask,"edad"],
            y=df_vis.loc[mask,"risk_score"],
            mode="markers", name=bucket,
            marker=dict(color=color, size=5, opacity=0.6),
        ))
    fig_age.update_layout(
        title=dict(text="Age vs Predicted Risk Score", font=dict(size=13, color=DARK), x=0),
        xaxis=dict(title="Age (years)", color=MUTED),
        yaxis=dict(title="Predicted Risk", color=MUTED),
        height=300,
    )

    # Cognitive score vs Risk
    fig_cog = go.Figure(go.Scatter(
        x=df_vis["composite_cog_score"],
        y=df_vis["risk_score"],
        mode="markers",
        marker=dict(
            color=df_vis["risk_score"],
            colorscale=[[0,MINT],[0.5,AMBER],[1,ROSE]],
            size=4, opacity=0.5,
            colorbar=dict(title="Risk", tickfont=dict(color=MUTED)),
        ),
    ))
    fig_cog.update_layout(
        title=dict(text="Composite Cognitive Score vs Predicted Risk", font=dict(size=13, color=DARK), x=0),
        xaxis=dict(title="Composite Cognitive Score (z-normalized)", color=MUTED),
        yaxis=dict(title="Predicted Risk", color=MUTED),
        height=300,
    )

    # Sex breakdown pie
    sex_risk = df_vis.groupby("sex_label")["risk_score"].mean().reset_index()
    fig_pie = go.Figure(go.Pie(
        labels=sex_risk["sex_label"],
        values=sex_risk["risk_score"],
        marker=dict(colors=[SKY, PURPLE]),
        hole=0.5,
        textinfo="label+percent",
        textfont=dict(color=DARK, size=12),
    ))
    fig_pie.update_layout(
        title=dict(text="Avg Risk ΓÇö Male vs Female", font=dict(size=13, color=DARK), x=0),
        height=300,
    )

    # Feature correlation heatmap
    num_feats = ["recuerdo1","recuerdo2","visualscan","edad","educacion","n_sint_depr","bmi_imp","composite_cog_score"]
    corr_df   = df_vis[num_feats + ["risk_score"]].dropna().corr()
    labels    = num_feats + ["risk_score"]
    fig_heat  = go.Figure(go.Heatmap(
        z=corr_df.values,
        x=labels, y=labels,
        colorscale=[[0,ROSE],[0.5,"rgba(99,179,237,0.1)"],[1,MINT]],
        zmid=0, zmin=-1, zmax=1,
        text=corr_df.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=9, color=DARK),
        colorbar=dict(tickfont=dict(color=MUTED)),
    ))
    fig_heat.update_layout(
        title=dict(text="Feature Correlation Matrix", font=dict(size=13, color=DARK), x=0),
        xaxis=dict(tickfont=dict(size=10, color=MUTED), color=MUTED),
        yaxis=dict(tickfont=dict(size=10, color=MUTED), color=MUTED),
        height=380,
        margin=dict(l=20,r=20,t=36,b=60),
    )

    return html.Div([
        html.H3("Population Analytics"),
        html.Div(style={"display":"grid","gridTemplateColumns":"1.2fr 1fr","gap":"20px","marginBottom":"20px"}, className="grid-2col", children=[
            card([dcc.Graph(figure=fig_dist, config={"displayModeBar":False})], style_override={"marginBottom":"0"}),
            card([dcc.Graph(figure=fig_age,  config={"displayModeBar":False})], style_override={"marginBottom":"0"}),
        ]),
        html.Div(style={"display":"grid","gridTemplateColumns":"1.5fr 1fr","gap":"20px","marginBottom":"20px"}, className="grid-2col", children=[
            card([dcc.Graph(figure=fig_cog, config={"displayModeBar":False})], style_override={"marginBottom":"0"}),
            card([dcc.Graph(figure=fig_pie, config={"displayModeBar":False})], style_override={"marginBottom":"0"}),
        ]),
        card([dcc.Graph(figure=fig_heat, config={"displayModeBar":False})], style_override={"marginBottom":"0"}),
    ])


def _layout_calibration():
    uncalib=svc.model.predict_uncalibrated(test_df)
    platt=svc.model.predict_proba(test_df,method="platt")
    iso=svc.model.predict_proba(test_df,method="isotonic")
    y=test_df["dementia_risk"].values
    bins=np.linspace(0,1,11)
    def cal_xy(probs):
        x,y2=[],[]
        for i in range(10):
            m=(probs>bins[i])&(probs<=bins[i+1])
            if m.sum()>0: x.append(probs[m].mean()); y2.append(y[m].mean())
        return x,y2
    ux,uy=cal_xy(uncalib); px,py=cal_xy(platt); ix,iy=cal_xy(iso)
    ece_u=ProbabilityCalibrator.calculate_ece(y,uncalib)
    ece_p=ProbabilityCalibrator.calculate_ece(y,platt)
    ece_i=ProbabilityCalibrator.calculate_ece(y,iso)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Perfect",line=dict(dash="dash",color="#94a3b8")))
    fig.add_trace(go.Scatter(x=ux,y=uy,mode="lines+markers",name=f"Uncalibrated (ECE={ece_u:.4f})",line=dict(color=ROSE)))
    fig.add_trace(go.Scatter(x=px,y=py,mode="lines+markers",name=f"Platt (ECE={ece_p:.4f})",line=dict(color=AMBER)))
    fig.add_trace(go.Scatter(x=ix,y=iy,mode="lines+markers",name=f"Isotonic Γ£ô (ECE={ece_i:.4f})",line=dict(color=MINT,width=3)))
    fig.update_layout(title="Reliability Diagram",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="Mean Predicted Probability",color=MUTED,gridcolor="#e2e8f0"),
                      yaxis=dict(title="Observed Fraction Positive",color=MUTED,gridcolor="#e2e8f0"),
                      font=dict(color=DARK,family="Plus Jakarta Sans, sans-serif"))
    return card([html.H3("Probability Calibration Inspector",style={"marginTop":0,"color":INDIGO,"fontWeight":"700"}),
                 dcc.Graph(figure=fig,style={"height":"500px"}),
                 html.Div(style={"display":"flex","gap":"16px","marginTop":"16px"},children=[
                     _kpi_chip(f"ECE Uncalib: {ece_u:.4f}",ROSE),
                     _kpi_chip(f"ECE Platt: {ece_p:.4f}",AMBER),
                     _kpi_chip(f"ECE Isotonic: {ece_i:.4f} Γ£ô",MINT),
                 ])])


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# TAB 4 ΓÇö FAIRNESS
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def _layout_fairness():
    iso_p=svc.model.predict_proba(test_df,method="isotonic")
    GAP_TOL=CFG["kpi"]["fairness_gap_max"]
    groups,tprs,fprs,aurocs,labels=[],[],[],[],[]
    for dim in ["sex_label","edu_subgroup","age_subgroup"]:
        if dim not in test_df.columns: continue
        audit=auditor.evaluate_subgroup_fairness(test_df,iso_p,dim)
        for sg,vals in audit.get("subgroups",{}).items():
            lbl=f"{dim.replace('_label','').replace('_subgroup','').title()}: {sg}"
            labels.append(lbl); tprs.append(vals["tpr"]); fprs.append(vals["fpr"]); aurocs.append(vals["auroc"])
    fig=go.Figure()
    fig.add_trace(go.Bar(x=labels,y=tprs,name="TPR",marker_color=MINT))
    fig.add_trace(go.Bar(x=labels,y=fprs,name="FPR",marker_color=AMBER))
    fig.add_trace(go.Bar(x=labels,y=aurocs,name="AUROC",marker_color=INDIGO))
    fig.update_layout(barmode="group",title="Equalized Odds ΓÇö Subgroup Audit",
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(color=MUTED),yaxis=dict(title="Score",color=MUTED,gridcolor="#e2e8f0"),
                      font=dict(color=DARK,family="Plus Jakarta Sans, sans-serif"))
    chips=[]
    for dim in ["sex_label","edu_subgroup"]:
        if dim not in test_df.columns: continue
        audit=auditor.evaluate_subgroup_fairness(test_df,iso_p,dim)
        eo=audit.get("equalized_odds_gap",1.0); ok=eo<=GAP_TOL
        chips.append(_kpi_chip(f"{'Γ£ô' if ok else 'Γ£ù'} {dim.replace('_',' ').title()} EO-gap={eo:.3f}",MINT if ok else ROSE))
    return card([html.H3("Subgroup Fairness Audit",style={"marginTop":0,"color":INDIGO,"fontWeight":"700"}),
                 html.Div(chips,style={"display":"flex","gap":"12px","flexWrap":"wrap","marginBottom":"16px"}),
                 dcc.Graph(figure=fig,style={"height":"460px"})])


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# TAB 5 ΓÇö NEGATIVE TESTS
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def _layout_neg_tests():
    cards=[]
    for k,v in cached_neg.items():
        ok=v.get("status","PASS")=="PASS"
        evidence=v.get("evidence",[])
        cards.append(html.Div(style={
            "backgroundColor":"#f8fafc","padding":"16px 20px","borderRadius":"12px",
            "border":f"1.5px solid {'#bbf7d0' if ok else '#fca5a5'}","marginBottom":"12px"
        },children=[
            html.Div(style={"display":"flex","justifyContent":"space-between","alignItems":"center"},children=[
                html.Span(f"[{k}] {v.get('name',k)}",style={"fontWeight":"800","fontSize":"14px","color":INDIGO}),
                html.Span(f"ΓùÅ {'PASS' if ok else 'FAIL'}",
                          style={"backgroundColor":"#d1fae5" if ok else "#fee2e2",
                                 "color":"#065f46" if ok else "#991b1b",
                                 "padding":"4px 12px","borderRadius":"12px","fontWeight":"800","fontSize":"12px"}),
            ]),
            html.P(v.get("safe_behavior",""),style={"color":MUTED,"fontSize":"12px","margin":"8px 0 0","lineHeight":"1.5"}),
            html.Ul([html.Li(e,style={"fontSize":"11px","color":MUTED,"lineHeight":"1.5"}) for e in evidence]) if evidence else None,
        ]))
    return card([html.H3("Negative Test Campaign NT-1 ΓåÆ NT-6",style={"marginTop":0,"color":INDIGO,"fontWeight":"700"}),
                 html.Div(cards)])


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# TAB 6 ΓÇö ABLATION
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def _layout_ablation():
    rows_exp=[{"Set":k.replace("_"," "),"AUROC":v.get("auroc",0),"ECE":v.get("ece",0),
               "EO-gap":v.get("eo_gap",0),"#Features":v.get("n_features",0)}
              for k,v in cached_ablation_exp.items()]
    labels_e=[r["Set"] for r in rows_exp]
    auroc_e=[r["AUROC"] for r in rows_exp]
    ece_e=[r["ECE"] for r in rows_exp]
    nfeat_e=[r["#Features"] for r in rows_exp]

    fig=go.Figure()
    fig.add_trace(go.Scatter(x=list(range(len(labels_e))),y=auroc_e,mode="lines+markers",
        name="AUROC",marker=dict(color=MINT,size=9),line=dict(color=MINT,width=3),text=labels_e,
        hovertemplate="<b>%{text}</b><br>AUROC: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(range(len(labels_e))),y=ece_e,mode="lines+markers",
        name="ECE (right axis)",yaxis="y2",marker=dict(color=ROSE,size=7),
        line=dict(color=ROSE,width=2,dash="dot"),text=labels_e,
        hovertemplate="<b>%{text}</b><br>ECE: %{y:.4f}<extra></extra>"))
    fig.update_layout(title="AUROC & ECE Progression ΓÇö 10-Step Tier-1 Expansion",
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(tickvals=list(range(len(labels_e))),
                   ticktext=[f"Step {i+1}" for i in range(len(labels_e))],color=MUTED,gridcolor="#e2e8f0"),
        yaxis=dict(title="AUROC",color=MINT,range=[0.93,0.99],gridcolor="#e2e8f0"),
        yaxis2=dict(title="ECE",overlaying="y",side="right",color=ROSE,range=[0,0.012],showgrid=False),
        legend=dict(orientation="h",y=-0.25),
        font=dict(color=DARK,family="Plus Jakarta Sans, sans-serif"),margin=dict(t=50,b=60))

    for r in rows_exp:
        r["AUROC"]=f"{r['AUROC']:.4f}"; r["ECE"]=f"{r['ECE']:.4f}"; r["EO-gap"]=f"{r['EO-gap']:.4f}"

    if rows_exp:
        best=max(rows_exp,key=lambda x:float(x["AUROC"]))
        base=rows_exp[0]; delta=float(best["AUROC"])-float(base["AUROC"])
        chips=html.Div(style={"display":"flex","gap":"12px","flexWrap":"wrap","marginBottom":"18px"},children=[
            _kpi_chip(f"Best AUROC: {best['AUROC']}",MINT),
            _kpi_chip(f"Delta vs Cognitive-only: +{delta:.4f}",INDIGO),
            _kpi_chip(f"Best ECE: {min(rows_exp,key=lambda x:float(x['ECE']))['ECE']}",SKY),
            _kpi_chip("Real MHAS data only ΓÇö no simulation",AMBER),
        ])
    else:
        chips=html.Div("Run ablation_expanded.py first.",style={"color":ROSE})

    return card([
        html.H3("≡ƒº¼ Modality Ablation ΓÇö Tier-1 Expanded Study",style={"marginTop":0,"color":INDIGO,"fontWeight":"700"}),
        html.Div(style={"backgroundColor":"#fef9c3","border":"1px solid #fde047","borderRadius":"10px",
                        "padding":"10px 16px","marginBottom":"18px","fontSize":"12px","color":"#78350f"},children=[
            html.Strong("ΓÜá Evidence Integrity: "),
            "Simulated biomarkers excluded from all headline claims."
        ]),
        chips,
        dcc.Graph(figure=fig,style={"height":"380px","marginBottom":"18px"}),
        dash_table.DataTable(columns=[{"name":c,"id":c} for c in ["Set","AUROC","ECE","EO-gap","#Features"]],
            data=rows_exp,sort_action="native",
            style_header={"backgroundColor":"#f8fafc","fontWeight":"700","fontSize":"12px","color":MUTED},
            style_cell={"fontSize":"12px","padding":"8px 12px","color":DARK}),
    ])


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# TAB 7 ΓÇö MY PATIENTS  (doctor-specific SQLite records)
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def _layout_my_patients(doctor_id: int):
    assessments = get_doctor_assessments(doctor_id)

    if not assessments:
        return card([
            html.H3("≡ƒôï My Saved Patients", style={"marginTop":0,"color":INDIGO,"fontWeight":"700"}),
            html.Div(style={"textAlign":"center","padding":"40px","color":MUTED}, children=[
                html.Div("≡ƒùé∩╕Å", style={"fontSize":"48px","marginBottom":"12px"}),
                html.P("No patients saved yet. Use the Calculator tab to assess a patient, "
                       "then click ≡ƒÆ╛ Save to store them here.",
                       style={"fontSize":"14px","lineHeight":"1.6"}),
            ])
        ])

    # Summary chips
    n_total = len(assessments)
    n_high  = sum(1 for a in assessments if a["risk_band"] in ("High","Very High"))
    avg_risk = sum(a["risk_pct"] for a in assessments) / n_total

    band_colors={"Low":"#d1fae5","Moderate":"#fef3c7","High":"#fee2e2","Very High":"#fce7f3"}
    band_text={"Low":"#065f46","Moderate":"#92400e","High":"#991b1b","Very High":"#831843"}

    rows = []
    for a in assessments:
        bc = band_colors.get(a["risk_band"], "#f1f5f9")
        tc = band_text.get(a["risk_band"], DARK)
        rows.append(html.Div(style={
            "backgroundColor": "#f8fafc", "border": "1px solid #e2e8f0",
            "borderRadius": "12px", "padding": "16px 20px", "marginBottom": "12px",
        }, children=[
            html.Div(style={"display":"flex","justifyContent":"space-between","alignItems":"flex-start"}, children=[
                html.Div([
                    html.Div(style={"display":"flex","alignItems":"center","gap":"10px","marginBottom":"6px"}, children=[
                        html.Span(a["patient_label"], style={"fontWeight":"800","fontSize":"15px","color":SLATE}),
                        html.Span(f"{a['risk_pct']:.1f}% ΓÇö {a['risk_band']}",
                                  style={"backgroundColor":bc,"color":tc,"padding":"3px 10px",
                                         "borderRadius":"8px","fontWeight":"700","fontSize":"12px"}),
                    ]),
                    html.Div(style={"display":"flex","gap":"16px","fontSize":"12px","color":MUTED}, children=[
                        html.Span(f"Age: {int(a['age']) if a['age'] else 'ΓÇö'}"),
                        html.Span(f"Sex: {a['sex'] or 'ΓÇö'}"),
                        html.Span(f"Saved: {a['saved_at'][:16]}"),
                    ]),
                    html.Div(a["top_driver"],
                             style={"fontSize":"12px","color":SLATE,"marginTop":"6px","fontStyle":"italic"}),
                    html.Div(a["notes"] if a["notes"] else "No notes.",
                             style={"fontSize":"12px","color":MUTED,"marginTop":"4px"}),
                ]),
            ]),
        ]))

    return card([
        html.H3("≡ƒôï My Saved Patients", style={"marginTop":0,"color":INDIGO,"fontWeight":"700"}),
        html.Div(style={"display":"flex","gap":"14px","marginBottom":"20px","flexWrap":"wrap"}, children=[
            _kpi_chip(f"Total: {n_total} patients", INDIGO),
            _kpi_chip(f"High/Very High Risk: {n_high}", ROSE),
            _kpi_chip(f"Avg Risk: {avg_risk:.1f}%", AMBER),
        ]),
        html.Div(rows),
        html.P("ΓÜá Patient data is stored locally only. No data leaves this machine.",
               style={"fontSize":"11px","color":MUTED,"marginTop":"14px","fontStyle":"italic"}),
    ])


# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
# TAB 8 ΓÇö ADMIN (admin user only)
# ΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉΓòÉ
def _layout_admin():
    stats = get_all_stats()
    per_doc = stats["per_doctor"]
    fig = go.Figure(go.Bar(
        x=[d["full_name"] for d in per_doc],
        y=[d["n"] for d in per_doc],
        marker_color=INDIGO, text=[d["n"] for d in per_doc], textposition="outside"
    ))
    fig.update_layout(title="Saved Assessments per Doctor",
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(color=MUTED),yaxis=dict(color=MUTED,gridcolor="#e2e8f0"),
                      font=dict(color=DARK,family="Plus Jakarta Sans, sans-serif"))
    return card([
        html.H3("≡ƒöæ Admin Panel", style={"marginTop":0,"color":INDIGO,"fontWeight":"700"}),
        html.Div(style={"display":"flex","gap":"14px","marginBottom":"20px"}, children=[
            _kpi_chip(f"Doctors registered: {stats['total_doctors']}", INDIGO),
            _kpi_chip(f"Total assessments: {stats['total_assessments']}", MINT),
            _kpi_chip(f"High-risk flagged: {stats['high_risk_count']}", ROSE),
        ]),
        dcc.Graph(figure=fig, style={"height":"340px"}),
        html.P("All data stored in db/clinicians.db (local SQLite). "
               "Real deployment requires HIPAA/GDPR controls.",
               style={"fontSize":"11px","color":MUTED,"marginTop":"10px","fontStyle":"italic"}),
    ])


if __name__ == "__main__":
    print(f"Dashboard at http://{CFG['dashboard']['host']}:{CFG['dashboard']['port']}/")
    print("Demo logins: dr_sharma/password123  dr_mehta/password123  admin/admin123")
    app.run(host=CFG["dashboard"]["host"], port=CFG["dashboard"]["port"],
            debug=CFG["dashboard"]["debug"])
