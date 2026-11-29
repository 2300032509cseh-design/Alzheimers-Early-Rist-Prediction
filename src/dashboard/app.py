"""
Alzheimer's Early Risk Prediction Dashboard
============================================
Run:  python src/dashboard/app.py  →  http://127.0.0.1:8050/

Five tabs:
  1. Patient Calculator  — risk prediction + XAI panel (Waterfall / Top-5 / Protective / Imputed)
  2. Calibration Inspector
  3. Fairness Auditor
  4. Negative Tests
  5. Population Analytics
"""
import sys, os, io, base64, json, warnings, secrets, hmac
from datetime import timedelta
warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import dash
from dash import dcc, html, Input, Output, State, callback, no_update, ctx
from flask import request, session, redirect, url_for, make_response
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from src.models.baseline_single_modality import SingleModalityBaseline
from src.models.risk_service import RiskService, risk_band_color
from src.evaluation.evaluate_all import REPORT_PATH
from src.evaluation.fairness_audit import SubgroupFairnessAuditor
from src.evaluation.negative_tests import MandatoryNegativeTestCampaign
from src.models.explainability import ClinicianSHAPExplainer, FEATURE_CLINICAL_LABELS
from config.config import CFG
from src.auth import db as auth_db


def resolve_session_settings(environ=None):
    """Read required Flask session configuration without providing defaults for secrets."""
    environ = os.environ if environ is None else environ
    secret = environ.get("FLASK_SECRET_KEY", "")
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "FLASK_SECRET_KEY must be set to a stable secret of at least 32 bytes before startup."
        )
    local_http = environ.get("FLASK_LOCAL_HTTP", "").strip().lower() in {"1", "true", "yes"}
    return secret, not local_http


# Validate before loading the model pipeline or creating the Dash server.
FLASK_SECRET_KEY, SESSION_COOKIE_SECURE = resolve_session_settings()

# ── Bootstrap once ───────────────────────────────────────────────────────────
print("Initialising RiskService …")
REVIEW_MODE = "--review" in sys.argv
if REVIEW_MODE:
    from src.dashboard.review_demo import SyntheticReviewLoader
    svc = RiskService(loader=SyntheticReviewLoader())
else:
    svc = RiskService()
splits    = svc.splits
test_df   = svc.test_df
demo_patients = splits.get("demo_patients", test_df)
validation_examples = splits.get("validation_examples", test_df.iloc[1:2])
train_df  = svc.train_df
all_feats = svc.all_feats

cog_feats = [f for f in splits["feature_domains"]["cognitive"] if f in all_feats]
baseline  = SingleModalityBaseline()
baseline.fit(train_df, cog_feats)

auditor   = SubgroupFairnessAuditor()
neg_camp  = MandatoryNegativeTestCampaign(svc.model, svc.loader)
neg_camp._svc_cache = svc

print("Pre-computing negative tests …")
cached_neg = {} if REVIEW_MODE else neg_camp.run_all_negative_tests(test_df)

def evaluation_report():
    try:
        with REPORT_PATH.open(encoding="utf-8") as f:
            r = json.load(f)
        return r if isinstance(r, dict) and r.get("schema_version") == 2 else {}
    except (OSError, ValueError):
        return {}

def metric_text(v):
    return f"{v:.4f}" if isinstance(v, (float, int)) and np.isfinite(v) else "N/A"

def _load_ablation(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}

cached_ablation_orig = _load_ablation("results/ablation_report.json")
cached_ablation_exp  = _load_ablation("results/ablation_expanded_report.json")

# ── Design tokens (light mode) ───────────────────────────────────────────────
BG_BASE    = "#f0f4f8"
BG_SURFACE = "#ffffff"
BG_CARD    = "#ffffff"
BG_ELEVATED= "#f8fafc"

BORDER_SUBTLE  = "#e2e8f0"
BORDER_DEFAULT = "#cbd5e1"

INDIGO  = "#173953"
TEAL    = "#0d9488"
BLUE    = "#176e76"
GREEN   = "#087767"
AMBER   = "#925c13"
ROSE    = "#aa4633"
VIOLET  = "#355b71"
CYAN    = "#0891b2"

TEXT_PRIMARY   = "#0f172a"
TEXT_SECONDARY = "#334155"
TEXT_MUTED     = "#64748b"

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT_SECONDARY, family="Inter, system-ui, sans-serif", size=15),
    margin=dict(l=12, r=12, t=36, b=36),
    legend=dict(
        bgcolor="rgba(255,255,255,0.95)",
        bordercolor=BORDER_DEFAULT,
        borderwidth=1,
        font=dict(color=TEXT_SECONDARY, size=11),
    ),
)

TAB_STYLE = {
    "padding": "12px 20px",
    "color": TEXT_MUTED,
    "backgroundColor": BG_CARD,
    "fontWeight": "600",
    "fontSize": "13px",
    "borderBottom": f"2px solid {BORDER_SUBTLE}",
}
TAB_SEL = {
    "padding": "12px 20px",
    "color": INDIGO,
    "backgroundColor": BG_CARD,
    "fontWeight": "700",
    "fontSize": "13px",
    "borderBottom": f"2px solid {INDIGO}",
}
CARD_STYLE = {
    "backgroundColor": BG_CARD,
    "borderRadius": "12px",
    "padding": "20px 24px",
    "boxShadow": "0 2px 12px rgba(148,163,184,0.10)",
    "border": f"1px solid {BORDER_SUBTLE}",
}

def card(children, style_override=None):
    return html.Div(children, className="surface-card", style={**CARD_STYLE, **(style_override or {})})

def badge(text, bg, color="#fff"):
    return html.Span(text, style={
        "backgroundColor": bg, "color": color,
        "padding": "3px 10px", "borderRadius": "20px",
        "fontSize": "11px", "fontWeight": "700",
    })

def section_title(text, icon=""):
    return html.H3(f"{icon} {text}".strip(), style={
        "margin": "0 0 14px", "fontSize": "18px",
        "fontWeight": "700", "color": TEXT_PRIMARY,
        "letterSpacing": "0.3px",
    })

# ── Patient dropdown ──────────────────────────────────────────────────────────
pat_opts = []
patient_profiles = demo_patients if REVIEW_MODE else test_df
for i, (_, row) in enumerate(patient_profiles.iterrows()):
    age = int(row["edad"])
    recall = float(row["recuerdo2"])
    prefix = "Demo Patient" if REVIEW_MODE else "Patient"
    number = f"{i + 1:02d}" if REVIEW_MODE else str(i + 1)
    pat_opts.append({
        "label": f"{prefix} #{number} ? Age {age} | Recall {recall:.1f}/8",
        "value": i,
    })

SLIDER_FEATURES = [
    ("recuerdo2",   "Delayed Recall (0–8)",      0, 8,  0.5, 4.0),
    ("recuerdo1",   "Immediate Learning (0–8)",   0, 8,  0.5, 4.0),
    ("orientacion", "Orientation (0–3)",          0, 3,  1,   2.0),
    ("serial7",     "Serial-7 Score (0–5)",       0, 5,  1,   3.0),
    ("educacion",   "Education (years)",          0, 20, 1,   8.0),
    ("n_sint_depr", "Depressive Symptoms (0–9)",  0, 9,  1,   2.0),
]

# ── App ──────────────────────────────────────────────────────────────────────
assets_dir = os.path.join(os.path.dirname(__file__), "assets")
app = dash.Dash(
    __name__, assets_folder=assets_dir,
    suppress_callback_exceptions=True,
    title="Alzheimer's Risk DSS",
)
server = app.server
server.config.update(
    SECRET_KEY=FLASK_SECRET_KEY,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=SESSION_COOKIE_SECURE,
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
    SESSION_REFRESH_EACH_REQUEST=True,
)


def _login_page(csrf_token, error=""):
    error_block = (
        '<p class="login-error" role="alert">Invalid username or password.</p>'
        if error else ""
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clinician Login | Alzheimer's Risk DSS</title>
<link rel="stylesheet" href="/assets/custom.css"></head>
<body class="login-page"><main class="login-shell">
  <section class="login-card" aria-labelledby="login-title">
    <div class="login-mark" aria-hidden="true">+</div>
    <p class="login-eyebrow">CLINICIAN ACCESS</p>
    <h1 id="login-title">Explainable Early-Risk Prediction for Alzheimer's and Related Dementias</h1>
    <p class="login-subtitle">Sign in to the research demonstration dashboard.</p>
    {error_block}
    <form method="post" action="/login" id="clinician-login-form">
      <input type="hidden" name="csrf_token" value="{csrf_token}">
      <label for="username">Username</label>
      <input id="username" name="username" type="text" autocomplete="username" required autofocus>
      <label for="password">Password</label>
      <div class="login-password-wrap">
        <input id="password" name="password" type="password" autocomplete="current-password" required>
        <button class="password-toggle" type="button" id="password-toggle" aria-pressed="false">Show</button>
      </div>
      <button class="login-submit" id="login-submit" type="submit">Sign in</button>
    </form>
    <p class="login-disclaimer">Research demonstration only — not for clinical diagnosis.</p>
  </section>
</main>
<script>
  const passwordField = document.getElementById('password');
  const toggle = document.getElementById('password-toggle');
  toggle.addEventListener('click', () => {{
    const reveal = passwordField.type === 'password';
    passwordField.type = reveal ? 'text' : 'password';
    toggle.textContent = reveal ? 'Hide' : 'Show';
    toggle.setAttribute('aria-pressed', String(reveal));
  }});
  document.getElementById('clinician-login-form').addEventListener('submit', () => {{
    const submit = document.getElementById('login-submit');
    submit.disabled = true;
    submit.textContent = 'Signing in…';
  }});
</script></body></html>"""
    response = make_response(page)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@server.before_request
def require_clinician_session():
    path = request.path
    if path in {"/login", "/logout"} or path.startswith("/assets/") or path == "/favicon.ico":
        return None

    doctor_id = session.get("clinician_id")
    doctor = auth_db.get_doctor(doctor_id) if isinstance(doctor_id, int) else None
    if doctor is None:
        session.clear()
        if path == "/":
            return redirect(url_for("clinician_login"))
        return make_response("Authentication required", 401)
    return None


@server.route("/login", methods=["GET", "POST"])
def clinician_login():
    if request.method == "GET":
        token = session.setdefault("login_csrf", secrets.token_urlsafe(32))
        return _login_page(token)

    submitted_token = request.form.get("csrf_token", "")
    expected_token = session.get("login_csrf", "")
    if not expected_token or not hmac.compare_digest(submitted_token, expected_token):
        session.clear()
        return make_response("Invalid login request. Reload the login page and try again.", 400)

    clinician = auth_db.validate_login(
        request.form.get("username", ""), request.form.get("password", "")
    )
    session.clear()
    if clinician is None:
        token = secrets.token_urlsafe(32)
        session["login_csrf"] = token
        return _login_page(token, error=True), 401

    session.permanent = True
    session["clinician_id"] = int(clinician["id"])
    return redirect("/")


@server.route("/logout", methods=["GET", "POST"])
def clinician_logout():
    session.clear()
    return redirect(url_for("clinician_login"))


# ── Layout ───────────────────────────────────────────────────────────────────
TAB_DETAILS = {
    "patient-calculator": ("Patient Calculator", "Explore fabricated cases or enter synthetic scores for an individual assessment."
                           if REVIEW_MODE else "Explore the model response to changes in patient features."),
    "calibration-tab": ("Calibration Inspector", "Compare predicted probabilities with observed proxy frequencies in the saved historical evaluation."),
    "fairness-tab": ("Fairness Auditor", "Compare subgroup gaps in the saved historical evaluation."
                     if REVIEW_MODE else "Compare model performance across demographic groups."),
    "negative-tests-tab": ("Negative Tests", "Inspect the recorded outcomes of the historical safety checks."
                           if REVIEW_MODE else "Inspect the outcomes of the safety checks."),
    "population-tab": ("Population Analytics", "Population charts require cohort observations, which review mode excludes."
                       if REVIEW_MODE else "Explore score distributions and associations across the population."),
}

app.layout = html.Div(className="dashboard", children=[
    html.Header(className="masthead", children=[
        html.Div(className="masthead-inner", children=[
            html.Div([html.H1("Alzheimer’s Risk DSS"), html.Span("Same-record proxy explorer")]),
            html.Strong("Synthetic inputs and model | Research demo" if REVIEW_MODE else "Research model | Research only",
                        className="mode-label"),
            html.A("Log out", href="/logout", className="logout-link"),
        ]),
    ]),
    html.Main(className="workspace", children=[
        dcc.Tabs(id="main-tabs", value="patient-calculator", children=[
            dcc.Tab(label=title, value=key, style=TAB_STYLE, selected_style=TAB_SEL)
            for key, (title, _) in TAB_DETAILS.items()
        ]),
        html.Div(id="tab-content"),
    ]),
    html.Footer("Research and education only · No diagnostic use", className="research-footer"),
])


# ── Tab router ───────────────────────────────────────────────────────────────
@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab):
    if tab not in TAB_DETAILS:
        return html.P("Select a tab above.")
    title, description = TAB_DETAILS[tab]
    return html.Section([
        html.Div([html.H2(title), html.P(description)], className="section-intro"),
        render_tab_body(tab),
    ])


def render_tab_body(tab):
    if REVIEW_MODE and tab == "fairness-tab":
        return render_historical_fairness()
    if REVIEW_MODE and tab == "population-tab":
        return card([html.P("Population analytics requires cohort observations and is unavailable in the synthetic review.")])
    if tab == "patient-calculator":   return render_patient_calculator()
    if tab == "calibration-tab":      return render_calibration_inspector()
    if tab == "fairness-tab":         return render_fairness_auditor()
    if tab == "negative-tests-tab":   return render_negative_tests()
    if tab == "population-tab":       return render_population_analytics()
    return html.P("Select a tab above.")


# ════════════════════════════════════════════════════════════════════
#  TAB 1 — PATIENT CALCULATOR
# ════════════════════════════════════════════════════════════════════
def render_patient_calculator():
    if not REVIEW_MODE:
        return render_example_calculator()
    return html.Div([
        dcc.RadioItems(
            id="calculator-mode",
            options=[{"label": "Patient Examples", "value": "examples"},
                     {"label": "Manual Patient Entry", "value": "manual"}],
            value="examples", inline=True, className="mode-switch",
        ),
        html.Div(id="calculator-body", style={"marginTop": "16px"}),
    ])


MANUAL_FIELDS = (
    # Key, label, inclusive minimum and maximum, whole numbers only
    ("recuerdo1", "Immediate verbal learning", 0, 8, False),
    ("recuerdo2", "Delayed verbal recall", 0, 8, False),
    ("orientacion", "Orientation", 0, 3, True),
    ("serial7", "Serial sevens", 0, 5, True),
    ("visualscan", "Visual scanning", 0, 60, True),
    ("edad", "Age in years", 50, 90, True),
    ("educacion", "Education in years", 0, 20, True),
    ("n_sint_depr", "Depressive symptoms", 0, 9, True),
)


def render_manual_form():
    fields = []
    for key, label, low, high, whole in MANUAL_FIELDS:
        field_id = f"manual-{key}"
        fields.append(html.Div([
            html.Label(f"{label} ({low} to {high})", htmlFor=field_id),
            # A text control keeps malformed entries distinguishable from blanks.
            dcc.Input(id=field_id, type="text", inputMode="numeric" if whole else "decimal",
                      autoComplete="off", style={"display": "block", "width": "100%"}),
        ]))
    return card([
        section_title("Manual Patient Entry"),
        html.P("Enter at least four of the five cognitive scores. Leave unknown values blank. "
               "Age 50 to 90 matches the synthetic examples. Use synthetic details only."),
        html.Div(fields, style={"display": "grid", "gap": "12px",
                                "gridTemplateColumns": "repeat(auto-fit, minmax(min(200px, 100%), 1fr))"}),
        html.Button("Analyse Patient", id="manual-submit", n_clicks=0, style={"marginTop": "16px"}),
        html.Div(id="manual-result", **{"aria-live": "polite"}),
    ])


def analyse_manual_patient(clicks, *values):
    if not REVIEW_MODE or not clicks:
        return None
    row, errors, submitted = {}, [], []
    for (key, label, low, high, whole), value in zip(MANUAL_FIELDS, values, strict=True):
        raw = "" if value is None else str(value).strip()
        submitted.append(html.Tr([html.Th(label), html.Td(raw if raw else "Not provided")]))
        if not raw:
            continue
        try:
            number = float(raw)
        except ValueError:
            errors.append(f"{label} requires a number.")
            continue
        if not np.isfinite(number) or not low <= number <= high or (whole and not number.is_integer()):
            kind = "a whole number" if whole else "a finite number"
            errors.append(f"{label} requires {kind} from {low} to {high}.")
            continue
        row[key] = number

    output = [html.H4("Last submitted patient"), html.Table(html.Tbody(submitted))]
    if errors:
        output.append(html.P("Prediction withheld. " + " ".join(errors)))
        return html.Div(output)
    try:
        result = svc.predict(row)
    except Exception:
        return html.Div(output + [html.P("Assessment unavailable. No estimate was generated.")])
    if result.get("abstain") or result.get("error"):
        return html.Div(output + [html.P(result.get("reason") or " ".join(result["messages"]))])

    items = result["shap"]
    chart_items = [{"feature_code": item["feature"], "shap_impact": item["shap"]} for item in items]
    base = result["technical"]["base_value"]
    final = base + sum(result["technical"]["shap_values"])
    output.extend([
        html.H4("Synthetic research demonstration"),
        html.P("This model illustrates a synthetic outcome and has no diagnostic use."),
        _kpi_card("Calibrated synthetic estimate · Multimodal", f"{result['risk_calibrated'] * 100:.1f}%",
                  result["risk_band"], INDIGO),
        waterfall_guide(),
        _waterfall_chart(chart_items, base, final),
    ])
    for increasing in (True, False):
        candidates = [i for i in items if (i["shap"] > 0 if increasing else i["shap"] < 0)]
        direction = "increase" if increasing else "decrease"
        if candidates:
            driver = max(candidates, key=lambda i: abs(i["shap"]))
            source = " (imputed)" if driver["is_unknown"] else ""
            output.append(html.P(f"Largest {direction}: {driver['label']}{source} "
                                 f"({driver['shap']:+.4f} log-odds)."))
        else:
            output.append(html.P(f"No feature contributed an {direction}." if increasing else
                                 "No feature contributed a decrease."))
    if result["unknown_features"]:
        names = [label for key, label, *_ in MANUAL_FIELDS if key in result["unknown_features"]]
        output.append(html.P("Filled with synthetic training medians: " + ", ".join(names)))
    return html.Div(output)


if REVIEW_MODE:
    @app.callback(Output("calculator-body", "children"), Input("calculator-mode", "value"))
    def select_calculator_mode(mode):
        return render_manual_form() if mode == "manual" else render_example_calculator()

    app.callback(
        Output("manual-result", "children"), Input("manual-submit", "n_clicks"),
        *[State(f"manual-{key}", "value") for key, *_ in MANUAL_FIELDS],
        prevent_initial_call=True,
    )(analyse_manual_patient)


def render_example_calculator():
    return html.Div([
        # Controls row
        html.Div(className="example-grid", children=[
            card([
                html.Div([
                    section_title("Patient example"),
                    html.Span("Synthetic demo patients — not real clinical records",
                              className="demo-patient-label"),
                ], className="card-heading"),
                dcc.Dropdown(
                    id="patient-selector", options=pat_opts, value=0, clearable=False,
                    style={"fontSize": "15px"},
                ),
                html.Dl([
                    html.Dt("Demo patients"), html.Dd("Adjust scores to explore the synthetic demonstration."),
                    html.Dt("Validation example"), html.Dd("An invalid visual scan triggers abstention."),
                ], className="case-guide") if REVIEW_MODE else None,
            ]),
            card([
                html.Div([section_title("Feature overrides"),
                          html.Button("Reset overrides", id="reset-overrides", n_clicks=0)],
                         className="card-heading"),
                html.Div(id="slider-panel", children=_build_sliders(patient_profiles.iloc[0])),
            ]),
        ]),

        # Risk cards row
        html.Div(id="risk-score-card", style={"marginBottom": "20px"}),

        # XAI panel
        card([
            section_title("Synthetic model explanation" if REVIEW_MODE else "Model explanation"),
            dcc.Tabs(
                id="xai-tabs", value="xai-waterfall",
                style={"borderBottom": f"1px solid {BORDER_SUBTLE}", "marginBottom": "16px"},
                children=[
                    dcc.Tab(label="Waterfall",        value="xai-waterfall",
                            style=TAB_STYLE, selected_style=TAB_SEL),
                    dcc.Tab(label="Top increases", value="xai-top5-risk",
                            style=TAB_STYLE, selected_style=TAB_SEL),
                    dcc.Tab(label="Top decreases", value="xai-top5-prot",
                            style=TAB_STYLE, selected_style=TAB_SEL),
                    dcc.Tab(label="Missing / imputed",  value="xai-imputed",
                            style=TAB_STYLE, selected_style=TAB_SEL),
                ],
            ),
            html.Div(id="xai-panel-content"),
            html.Div(id="waterfall-guide"),
            html.Div(id="xai-narrative", style={
                "marginTop": "16px", "padding": "14px 18px",
                "backgroundColor": INDIGO + "0a",
                "border": f"1px solid {INDIGO}30",
                "borderRadius": "8px",
                "fontSize": "13px", "color": TEXT_SECONDARY,
                "lineHeight": "1.7",
            }),
        ]),
    ])


def _slider_value(row, feature, default):
    try:
        value = float(row.get(feature, default))
    except (ValueError, TypeError):
        return default
    return value if np.isfinite(value) else default


def _build_sliders(row):
    children = []
    for feat, label, lo, hi, step, default in SLIDER_FEATURES:
        val = _slider_value(row, feat, default)
        children.append(html.Div(style={"marginBottom": "12px"}, children=[
            html.Div(style={"display": "flex", "justifyContent": "space-between"}, children=[
                html.Span(label, style={"fontSize": "12px", "color": TEXT_SECONDARY, "fontWeight": "600"}),
                html.Span(id={"type": "slider-val", "feat": feat},
                          children=str(val),
                          style={"fontSize": "12px", "color": INDIGO, "fontWeight": "700"}),
            ]),
            dcc.Slider(id={"type": "feat-slider", "feat": feat},
                       min=lo, max=hi, step=step, value=val,
                       marks=None, tooltip={"always_visible": False},
                       className="feature-slider"),
        ]))
    return children


@app.callback(
    [Output({"type": "feat-slider", "feat": feat}, "value") for feat, *_ in SLIDER_FEATURES],
    Input("reset-overrides", "n_clicks"), State("patient-selector", "value"),
    prevent_initial_call=True,
)
def reset_overrides(clicks, index):
    if not clicks:
        raise dash.exceptions.PreventUpdate
    row = patient_profiles.iloc[index or 0]
    return [_slider_value(row, feature, default) for feature, *_, default in SLIDER_FEATURES]


# Update slider value labels
@app.callback(
    Output({"type": "slider-val", "feat": dash.MATCH}, "children"),
    Input({"type": "feat-slider", "feat": dash.MATCH}, "value"),
)
def update_slider_label(val):
    return f"{val:.1f}" if val is not None else "—"


# ── Main prediction callback ──────────────────────────────────────────────────
@app.callback(Output("slider-panel", "children"), Input("patient-selector", "value"))
def sliders_for_patient(index):
    return _build_sliders(patient_profiles.iloc[index or 0])


@app.callback(
    Output("risk-score-card",   "children"),
    Output("xai-panel-content", "children"),
    Output("xai-narrative",     "children"),
    Input("patient-selector",   "value"),
    Input({"type": "feat-slider", "feat": "recuerdo2"},   "value"),
    Input({"type": "feat-slider", "feat": "recuerdo1"},   "value"),
    Input({"type": "feat-slider", "feat": "orientacion"}, "value"),
    Input({"type": "feat-slider", "feat": "serial7"},     "value"),
    Input({"type": "feat-slider", "feat": "educacion"},   "value"),
    Input({"type": "feat-slider", "feat": "n_sint_depr"}, "value"),
    Input("xai-tabs", "value"),
)
def update_patient_view(pat_idx, s_rec2, s_rec1, s_ori, s_ser7, s_edu, s_dep, xai_tab):
    # The legacy validation callback passes index 1 with no slider overrides.
    # Keep that pathway on the original two-row test collection while normal
    # selector callbacks resolve against the 50 valid demo profiles.
    legacy_validation = (
        REVIEW_MODE and pat_idx == 1
        and all(value is None for value in
                (s_rec2, s_rec1, s_ori, s_ser7, s_edu, s_dep))
    )
    source = test_df if legacy_validation else patient_profiles
    base_row = source.iloc[pat_idx].copy() if pat_idx is not None else source.iloc[0].copy()
    p_df     = pd.DataFrame([base_row])

    overrides = {
        "recuerdo2": s_rec2, "recuerdo1": s_rec1,
        "orientacion": s_ori, "serial7": s_ser7,
        "educacion": s_edu, "n_sint_depr": s_dep,
    }
    for feat, val in overrides.items():
        if val is not None and feat in p_df.columns:
            p_df.at[p_df.index[0], feat] = float(val)

    # --- Predict ---
    try:
        result = svc.predict(p_df.iloc[0].to_dict())
        if result.get("abstain") or result.get("error"):
            reason = result.get("reason") or " ".join(result.get("messages", []))
            return html.P(reason), None, None
        prob = float(result["risk_calibrated"])
        band = result["risk_band"]
    except Exception as exc:
        return html.P(f"Assessment unavailable: {exc}"), None, None

    # Baseline (cognitive-only)
    try:
        base_p = float(baseline.predict_proba(p_df)[0])
    except Exception:
        base_p = None

    # --- XAI ---
    waterfall_data = [
        {"feature_code": item["feature"], "clinical_label": item["label"],
         "shap_impact": item["shap"], "patient_val": item["value"],
         "is_imputed": item["is_unknown"]}
        for item in result["shap"]
    ]
    top5_risk = [item for item in waterfall_data if item["shap_impact"] > 0][:5]
    top5_prot = [item for item in waterfall_data if item["shap_impact"] < 0][:5]
    imputed = [item for item in waterfall_data if item["is_imputed"]]
    base_val = result["technical"]["base_value"]
    final_lo = base_val + sum(result["technical"]["shap_values"])
    narrative_text = result["summary"]

    # --- Risk score cards ---
    risk_color  = {
        "Low": GREEN, "Moderate": AMBER,
        "High": ROSE, "Very High": ROSE,
    }.get(band, TEXT_MUTED)

    score_cards = html.Div(
        className="result-grid",
        children=[
            _kpi_card("Synthetic multimodal estimate" if REVIEW_MODE else "Multimodal estimate", f"{prob*100:.1f}%", "Isotonic-calibrated probability", risk_color),
            _kpi_card("Synthetic risk band" if REVIEW_MODE else "Risk band",    band,  "Classification", risk_color),
            _kpi_card("Synthetic cognitive-only comparison" if REVIEW_MODE else "Cognitive-only comparison",
                      f"{base_p*100:.1f}%" if base_p is not None else "N/A",
                      "Baseline probability", BLUE),
            _kpi_card("Synthetic SHAP base" if REVIEW_MODE else "SHAP base", f"{base_val:+.3f}",
                      f"Final raw log-odds {final_lo:+.3f}", VIOLET),
            html.P("Synthetic demonstration outputs · No diagnostic use" if REVIEW_MODE else
                   "Research outputs · No diagnostic use", className="result-note"),
        ],
    )

    # --- XAI panel ---
    xai_content = _render_xai_panel(xai_tab, waterfall_data, top5_risk, top5_prot, imputed, base_val, final_lo)

    return score_cards, xai_content, narrative_text


def _kpi_card(title, value, sub, color):
    return html.Div(className="score-tile", style={"borderTopColor": color}, children=[
        html.Div(title, style={"fontSize": "11px", "color": TEXT_MUTED,
                               "fontWeight": "600", "textTransform": "uppercase",
                               "letterSpacing": "0.5px", "marginBottom": "8px"}),
        html.Div(value, style={"fontSize": "26px", "fontWeight": "900",
                               "color": color, "lineHeight": "1"}),
        html.Div(sub, style={"fontSize": "11px", "color": TEXT_MUTED, "marginTop": "6px"}),
    ])


def _render_xai_panel(tab, waterfall_data, top5_risk, top5_prot, imputed, base_val, final_lo):
    if tab == "xai-waterfall":
        return _waterfall_chart(waterfall_data, base_val, final_lo)
    if tab == "xai-top5-risk":
        return _top5_table(top5_risk, "Risk-Increasing Features", ROSE)
    if tab == "xai-top5-prot":
        return _top5_table(top5_prot, "Protective Factors", GREEN)
    if tab == "xai-imputed":
        return _imputed_table(imputed)
    return html.P("Select an XAI sub-tab.")


def waterfall_guide():
    return html.Div([
        html.P("Starting at the base log-odds, add each feature contribution to reach the final raw score. "
               "Calibration converts the model probability to the displayed multimodal estimate."),
        html.Div([html.Span("+  Increases", className="legend-up"),
                  html.Span("−  Decreases", className="legend-down"),
                  html.Span("Base and final totals", className="legend-total")], className="shap-key"),
    ], className="waterfall-guide")


@app.callback(Output("waterfall-guide", "children"),
              Input("xai-panel-content", "children"))
def example_waterfall_guide(panel):
    if isinstance(panel, dict) and panel.get("type") == "Graph":
        return waterfall_guide()
    return None


def _waterfall_chart(wf_items, base_val, final_lo):
    if not wf_items:
        return html.P("No SHAP data available.", style={"color": TEXT_MUTED})

    labels = [FEATURE_CLINICAL_LABELS.get(e["feature_code"], e["feature_code"])
              for e in wf_items]
    values = [e["shap_impact"] for e in wf_items]

    # Build waterfall
    measure = ["absolute"] + ["relative"] * len(values) + ["total"]
    x       = ["Base log-odds"] + labels + ["Final raw log-odds"]
    y       = [base_val] + values + [final_lo]

    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=measure,
        x=y,
        y=x,
        connector={"line": {"color": BORDER_DEFAULT, "width": 1}},
        decreasing={"marker": {"color": GREEN}},
        increasing={"marker": {"color": ROSE}},
        totals={"marker": {"color": INDIGO}},
        text=[f"{v:+.3f}" for v in y],
        textposition="outside",
    ))
    fig.update_yaxes(autorange="reversed", automargin=True, tickfont=dict(size=14))
    fig.update_xaxes(title_text="Raw model log-odds", automargin=True, tickfont=dict(size=14))
    fig.add_vline(x=base_val, line_dash="dot",
                  line_color=TEXT_MUTED,
                  annotation_text=f"Base {base_val:+.3f}",
                  annotation_position="top")
    pl = {k: v for k, v in PLOT_LAYOUT.items() if k != "margin"}
    fig.update_layout(**pl, margin=dict(l=12, r=44, t=46, b=58),
                      height=max(380, 38 * len(wf_items) + 120),
                      title="SHAP waterfall")
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def _top5_table(items, title, accent):
    if not items:
        return html.P(f"No {title.lower()} found.", style={"color": TEXT_MUTED})

    rows = []
    for rank, e in enumerate(items, 1):
        is_imp  = e.get("is_imputed", False)
        imp_badge = html.Span(" ⚠ imputed", style={
            "backgroundColor": AMBER + "20", "color": AMBER,
            "fontSize": "10px", "padding": "2px 6px", "borderRadius": "4px",
            "fontWeight": "700", "marginLeft": "6px",
        }) if is_imp else ""

        shap_v = e["shap_impact"]
        bar_w  = min(100, abs(shap_v) / 0.5 * 100)   # scale: 0.5 log-odds = full bar

        rows.append(html.Tr([
            html.Td(f"#{rank}", style={"color": TEXT_MUTED, "fontSize": "12px", "padding": "10px 8px"}),
            html.Td([
                html.Span(e.get("clinical_label", e["feature_code"]),
                          style={"fontWeight": "600", "color": TEXT_PRIMARY, "fontSize": "13px"}),
                imp_badge,
                html.Div(e.get("range_note", ""), style={
                    "fontSize": "11px", "color": TEXT_MUTED, "marginTop": "2px"
                }),
            ], style={"padding": "10px 8px"}),
            html.Td(e.get("display_val", str(e.get("patient_val", "—"))),
                    style={"fontSize": "13px", "color": TEXT_SECONDARY, "padding": "10px 8px"}),
            html.Td([
                html.Div(style={
                    "height": "8px", "borderRadius": "4px",
                    "backgroundColor": accent, "opacity": "0.85",
                    "width": f"{bar_w:.0f}%", "minWidth": "4px",
                }),
                html.Div(f"{shap_v:+.4f} log-odds",
                         style={"fontSize": "10px", "color": TEXT_MUTED, "marginTop": "2px"}),
            ], style={"padding": "10px 8px", "minWidth": "120px"}),
            html.Td(e.get("narrative", "")[:120],
                    style={"fontSize": "12px", "color": TEXT_SECONDARY,
                           "maxWidth": "260px", "lineHeight": "1.5", "padding": "10px 8px"}),
        ]))

    return html.Div([
        html.H4(title, style={"margin": "0 0 12px", "color": accent, "fontSize": "14px"}),
        html.Table(
            [
                html.Thead(html.Tr([
                    html.Th("#", style={"width": "32px"}),
                    html.Th("Feature"),
                    html.Th("Value"),
                    html.Th("SHAP Impact"),
                    html.Th("Clinical Note"),
                ], style={"fontSize": "11px", "color": TEXT_MUTED,
                          "textTransform": "uppercase", "fontWeight": "700"})),
                html.Tbody(rows),
            ],
            style={
                "width": "100%", "borderCollapse": "collapse",
                "fontSize": "13px",
            },
        ),
    ])


def _imputed_table(imputed):
    if not imputed:
        return html.Div([
            html.Span("✅", style={"fontSize": "24px"}),
            html.P("No imputed or missing features detected for this patient.",
                   style={"color": TEXT_MUTED, "marginTop": "8px"}),
        ], style={"textAlign": "center", "padding": "24px"})

    rows = []
    for e in imputed:
        rows.append(html.Tr([
            html.Td([
                html.Span("⚠", style={"color": AMBER, "marginRight": "6px"}),
                html.Span(e.get("clinical_label", e["feature_code"]),
                          style={"fontWeight": "600", "color": TEXT_PRIMARY}),
            ], style={"padding": "10px 8px"}),
            html.Td(e.get("display_val", "—"),
                    style={"fontSize": "13px", "color": TEXT_SECONDARY, "padding": "10px 8px"}),
            html.Td(f"{e['shap_impact']:+.4f}",
                    style={"fontSize": "13px",
                           "color": ROSE if e["shap_impact"] > 0 else GREEN,
                           "fontWeight": "700", "padding": "10px 8px"}),
            html.Td("Population-median imputation",
                    style={"fontSize": "12px", "color": TEXT_MUTED, "padding": "10px 8px"}),
        ]))

    return html.Div([
        html.Div(style={
            "backgroundColor": AMBER + "15", "border": f"1px solid {AMBER}50",
            "borderRadius": "8px", "padding": "10px 14px", "marginBottom": "14px",
        }, children=[
            html.Span("⚠ ", style={"color": AMBER, "fontWeight": "700"}),
            html.Span(f"{len(imputed)} feature(s) may have been imputed with population medians. "
                      "Their SHAP contributions should be interpreted cautiously.",
                      style={"fontSize": "13px", "color": TEXT_SECONDARY}),
        ]),
        html.Table(
            [
                html.Thead(html.Tr([
                    html.Th("Feature"),
                    html.Th("Imputed Value"),
                    html.Th("SHAP Impact"),
                    html.Th("Imputation Method"),
                ], style={"fontSize": "11px", "color": TEXT_MUTED,
                          "textTransform": "uppercase", "fontWeight": "700"})),
                html.Tbody(rows),
            ],
            style={"width": "100%", "borderCollapse": "collapse"},
        ),
    ])


# ════════════════════════════════════════════════════════════════════
#  TAB 2 — CALIBRATION INSPECTOR
# ════════════════════════════════════════════════════════════════════
def render_calibration_inspector():
    report  = evaluation_report()
    mm_iso  = report.get("multimodal_calibrated", {}).get("isotonic", {})
    mm_plat = report.get("multimodal_calibrated", {}).get("platt",    {})

    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration"))
    for method, bins in report.get("reliability_bins", {}).items():
        fig_cal.add_trace(go.Scatter(x=[b["predicted"] for b in bins],
                                     y=[b["observed"] for b in bins],
                                     mode="lines+markers", name=method.title()))
    fig_cal.update_layout(**PLOT_LAYOUT, title="Historical held-out reliability" if report else "Historical report unavailable",
                          xaxis_title="Mean predicted probability", yaxis_title="Observed proxy fraction")

    # Metric table rows
    def _row(name, iso_v, plat_v):
        return html.Tr([
            html.Td(name, style={"padding": "8px 12px", "fontWeight": "600",
                                 "color": TEXT_PRIMARY, "fontSize": "13px"}),
            html.Td(metric_text(iso_v), style={"padding": "8px 12px",
                                                "color": TEAL, "fontWeight": "700"}),
            html.Td(metric_text(plat_v), style={"padding": "8px 12px",
                                                 "color": VIOLET, "fontWeight": "700"}),
        ])

    metric_rows = [
        _row("AUROC",   mm_iso.get("auroc"), mm_plat.get("auroc")),
        _row("Brier",   mm_iso.get("brier_score"), mm_plat.get("brier_score")),
        _row("ECE",     mm_iso.get("ece"),   mm_plat.get("ece")),
        _row("F1",      mm_iso.get("f1"),    mm_plat.get("f1")),
        _row("Accuracy",mm_iso.get("accuracy"), mm_plat.get("accuracy")),
    ]

    return html.Div([
        html.Div(className="report-grid", children=[
            card([dcc.Graph(figure=fig_cal, config={"displayModeBar": False})]),
            card([
                section_title("Historical held-out metrics", "📊"),
                html.Table([
                    html.Thead(html.Tr([
                        html.Th("Metric"),
                        html.Th("Isotonic", style={"color": TEAL}),
                        html.Th("Platt",    style={"color": VIOLET}),
                    ], style={"fontSize": "11px", "textTransform": "uppercase",
                               "color": TEXT_MUTED, "fontWeight": "700"})),
                    html.Tbody(metric_rows),
                ], style={"width": "100%", "borderCollapse": "collapse"}),
            ]),
        ]),
    ])


# ════════════════════════════════════════════════════════════════════
#  TAB 3 — FAIRNESS AUDITOR
# ════════════════════════════════════════════════════════════════════
def render_historical_fairness():
    fairness = evaluation_report().get("fairness", {})
    rows = []
    for key, label in (("sex_label", "Sex"), ("age_subgroup", "Age"), ("edu_subgroup", "Education")):
        if key in fairness:
            cells = [html.Td(label)]
            for method in ("baseline", "isotonic"):
                gap = fairness[key].get(method, {}).get("equalized_odds_gap")
                cells.append(html.Td("Unavailable" if gap is None else str(gap)))
            rows.append(html.Tr(cells))
    return card([
        section_title("Historical held-out equalized-odds gaps"),
        html.Table([
            html.Thead(html.Tr([html.Th("Grouping"), html.Th("Baseline"), html.Th("Isotonic")])),
            html.Tbody(rows),
        ]) if rows else html.P("Historical fairness metrics unavailable."),
        html.P("Education disparity investigation blocked pending original prepared labels. "
               "See Negative Tests for the historical NT-1 result."),
    ])


def render_fairness_auditor():
    try:
        probs  = svc.model.predict_proba(test_df)
        y_true = test_df["dementia_risk"].values
    except Exception:
        return card([html.P("Could not compute predictions.", style={"color": ROSE})])

    subgroup_cols = ["sex_label", "age_subgroup", "edu_subgroup"]
    figs = []
    for col in subgroup_cols:
        if col not in test_df.columns:
            continue
        try:
            audit = auditor.evaluate_subgroup_fairness(test_df, probs, col)
            groups = audit.get("subgroups", {})
            if not groups:
                continue
            g_names = list(groups.keys())
            tprs    = [groups[g].get("tpr") or 0 for g in g_names]
            fprs    = [groups[g].get("fpr") or 0 for g in g_names]

            fig = go.Figure()
            fig.add_trace(go.Bar(name="TPR", x=g_names, y=tprs,
                                 marker_color=TEAL, opacity=0.85))
            fig.add_trace(go.Bar(name="FPR", x=g_names, y=fprs,
                                 marker_color=ROSE, opacity=0.85))
            tpr_gap = audit.get("tpr_gap")
            title_note = f" | TPR gap: {tpr_gap:.3f}" if tpr_gap is not None else ""
            fig.update_layout(**PLOT_LAYOUT, barmode="group",
                              title=f"Subgroup Fairness — {col}{title_note}",
                              yaxis_title="Rate")
            figs.append(card([dcc.Graph(figure=fig, config={"displayModeBar": False})]))
        except Exception as e:
            figs.append(card([html.P(f"Error for {col}: {e}", style={"color": ROSE})]))

    return html.Div(figs if figs else [
        card([html.P("No subgroup columns found in test set.", style={"color": TEXT_MUTED})])
    ])


# ════════════════════════════════════════════════════════════════════
#  TAB 4 — NEGATIVE TESTS
# ════════════════════════════════════════════════════════════════════
def render_negative_tests():
    results = evaluation_report().get("negative_tests", {}) if REVIEW_MODE else cached_neg
    if not results:
        return card([html.P("No negative test results cached.", style={"color": ROSE})])

    rows = []
    pass_count = sum(r.get("status") == "PASS" for r in results.values())
    for name, r in results.items():
        status_color = GREEN if r.get("status") == "PASS" else ROSE
        status_icon  = "✅" if r.get("status") == "PASS" else "❌"
        rows.append(html.Tr([
            html.Td(f"{status_icon}", style={"fontSize": "16px", "padding": "10px 12px"}),
            html.Td(name, style={"fontWeight": "600", "color": TEXT_PRIMARY,
                                 "fontSize": "13px", "padding": "10px 12px"}),
            html.Td(r.get("safe_behavior", ""), style={"fontSize": "12px",
                                                   "color": TEXT_SECONDARY, "padding": "10px 12px"}),
            html.Td(badge(r.get("status", "UNAVAILABLE"),
                          status_color + "20", status_color),
                    style={"padding": "10px 12px"}),
        ]))

    return card([
        section_title(f"{'Historical held-out' if REVIEW_MODE else 'Current'} negative tests — {pass_count}/{len(results)} passing", "🧪"),
        html.Table([
            html.Thead(html.Tr([
                html.Th("", style={"width": "36px"}),
                html.Th("Test Name"),
                html.Th("Details"),
                html.Th("Status"),
            ], style={"fontSize": "11px", "color": TEXT_MUTED,
                       "textTransform": "uppercase", "fontWeight": "700"})),
            html.Tbody(rows),
        ], style={"width": "100%", "borderCollapse": "collapse"}),
    ])


# ════════════════════════════════════════════════════════════════════
#  TAB 5 — POPULATION ANALYTICS
# ════════════════════════════════════════════════════════════════════
def render_population_analytics():
    # Risk distribution
    try:
        probs  = svc.model.predict_proba(test_df)
        y_true = test_df["dementia_risk"].values

        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(x=probs[y_true == 0], name="No Dementia",
                                        marker_color=TEAL, opacity=0.75,
                                        nbinsx=30, histnorm="probability density"))
        fig_dist.add_trace(go.Histogram(x=probs[y_true == 1], name="Dementia",
                                        marker_color=ROSE, opacity=0.75,
                                        nbinsx=30, histnorm="probability density"))
        fig_dist.update_layout(**PLOT_LAYOUT, barmode="overlay",
                               title="Risk Score Distribution by True Label",
                               xaxis_title="Predicted Probability",
                               yaxis_title="Density")
    except Exception as e:
        fig_dist = go.Figure()
        fig_dist.add_annotation(text=str(e), showarrow=False)

    # Feature-risk correlation heatmap (top 12 features)
    try:
        top_feats = all_feats[:12]
        corr_data = test_df[top_feats + ["dementia_risk"]].corr()
        risk_corr = corr_data["dementia_risk"].drop("dementia_risk")

        fig_bar = go.Figure(go.Bar(
            x=risk_corr.values,
            y=[FEATURE_CLINICAL_LABELS.get(f, f) for f in risk_corr.index],
            orientation="h",
            marker_color=[ROSE if v > 0 else TEAL for v in risk_corr.values],
            opacity=0.85,
        ))
        # Separate margin override (not duplicate with PLOT_LAYOUT)
        pl_no_margin = {k: v for k, v in PLOT_LAYOUT.items() if k != "margin"}
        fig_bar.update_layout(**pl_no_margin,
                              margin=dict(l=200, r=30, t=36, b=36),
                              title="Feature–Risk Correlation (Pearson)",
                              xaxis_title="Correlation with Dementia Risk",
                              height=400)
    except Exception as e:
        fig_bar = go.Figure()
        fig_bar.add_annotation(text=str(e), showarrow=False)

    # Prevalence by age group
    try:
        if "age_subgroup" in test_df.columns:
            age_prev = (test_df.groupby("age_subgroup", observed=False)["dementia_risk"]
                        .mean().reset_index())
            fig_age = go.Figure(go.Bar(
                x=age_prev["age_subgroup"],
                y=age_prev["dementia_risk"],
                marker_color=INDIGO, opacity=0.85,
            ))
            fig_age.update_layout(**PLOT_LAYOUT,
                                  title="Dementia Prevalence by Age Group",
                                  yaxis_title="Prevalence",
                                  yaxis_tickformat=".0%")
        else:
            fig_age = go.Figure()
            fig_age.add_annotation(text="age_subgroup column not found", showarrow=False)
    except Exception as e:
        fig_age = go.Figure()
        fig_age.add_annotation(text=str(e), showarrow=False)

    return html.Div([
        html.Div(className="example-grid", children=[
            card([dcc.Graph(figure=fig_dist, config={"displayModeBar": False})]),
            card([dcc.Graph(figure=fig_age,  config={"displayModeBar": False})]),
        ]),
        card([dcc.Graph(figure=fig_bar, config={"displayModeBar": False})]),
    ])


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.auth.db import init_db
    init_db()
    app.run(debug=False, host="127.0.0.1", port=8050)
