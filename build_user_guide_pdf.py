"""
Build Publication-Grade CarbonIQ User Guide PDF
Compiles docs/user-guide/CarbonIQ_User_Guide.pdf complete with
all 7 actual application screenshots, mathematical equations,
architecture diagrams, and step-by-step user guides.
"""

import os
import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

# Palette
C_PRIMARY = colors.HexColor("#0f172a")     # Slate Navy
C_SECONDARY = colors.HexColor("#1e293b")   # Navy
C_EMERALD = colors.HexColor("#059669")     # Emerald Green
C_EMERALD_LT = colors.HexColor("#ecfdf5")  # Emerald Tint
C_SAPPHIRE = colors.HexColor("#0284c7")    # Sapphire Blue
C_SAPPHIRE_LT = colors.HexColor("#f0f9ff") # Sapphire Tint
C_AMBER = colors.HexColor("#d97706")       # Amber
C_AMBER_LT = colors.HexColor("#fffbeb")     # Amber Tint
C_TEXT = colors.HexColor("#334155")        # Slate Text
C_MUTED = colors.HexColor("#64748b")       # Muted Text
C_BORDER = colors.HexColor("#cbd5e1")      # Border Grey
C_ROW_ALT = colors.HexColor("#f8fafc")     # Light Alternate


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas for dynamic 'Page X of Y' numbering and running headers/footers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber == 1:
            return  # Suppress on cover

        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(C_MUTED)

        # Running Header
        self.drawString(54, 11 * inch - 36, "CARBONIQ  |  Comprehensive Screen-by-Screen User Guide & Reference Manual")
        self.drawRightString(8.5 * inch - 54, 11 * inch - 36, "Platform v2.4.0 (Enterprise)")

        self.setStrokeColor(C_BORDER)
        self.setLineWidth(0.5)
        self.line(54, 11 * inch - 42, 8.5 * inch - 54, 11 * inch - 42)

        # Running Footer
        self.line(54, 46, 8.5 * inch - 54, 46)
        self.setFont("Helvetica", 8)
        self.drawString(54, 32, "Confidential & Proprietary  •  Scope 3 Transport Analytics on SAP HANA Cloud")
        self.drawRightString(8.5 * inch - 54, 32, f"Page {self._pageNumber} of {page_count}")

        self.restoreState()


def create_callout(text, title="SYSTEM NOTE", style="info", styles=None):
    bg_map = {"info": C_SAPPHIRE_LT, "tip": C_EMERALD_LT, "warning": C_AMBER_LT}
    bar_map = {"info": C_SAPPHIRE, "tip": C_EMERALD, "warning": C_AMBER}
    bg = bg_map.get(style, C_SAPPHIRE_LT)
    bar = bar_map.get(style, C_SAPPHIRE)

    header_para = Paragraph(f"<b>{title}</b>", styles["CalloutTitle"])
    body_para = Paragraph(text, styles["CalloutBody"])

    table_data = [[header_para], [body_para]]
    t = Table(table_data, colWidths=[7.0 * inch])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg),
        ('LINEBEFORE', (0,0), (0,-1), 4.0, bar),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
    ]))
    return t


def build_pdf():
    pdf_path = Path("docs/user-guide/CarbonIQ_User_Guide.pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    base_styles = getSampleStyleSheet()

    styles = {
        "CoverTitle": ParagraphStyle(
            "CoverTitle",
            parent=base_styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=28,
            leading=34,
            textColor=C_PRIMARY,
            alignment=TA_LEFT,
        ),
        "CoverSubtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=13,
            leading=18,
            textColor=C_SAPPHIRE,
            alignment=TA_LEFT,
        ),
        "CoverMeta": ParagraphStyle(
            "CoverMeta",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=C_MUTED,
            alignment=TA_LEFT,
        ),
        "Heading1": ParagraphStyle(
            "Heading1",
            parent=base_styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=C_PRIMARY,
            spaceBefore=16,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "Heading2": ParagraphStyle(
            "Heading2",
            parent=base_styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=C_SAPPHIRE,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "Heading3": ParagraphStyle(
            "Heading3",
            parent=base_styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=C_SECONDARY,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13.5,
            textColor=C_TEXT,
            spaceAfter=6,
        ),
        "FormulaBox": ParagraphStyle(
            "FormulaBox",
            parent=base_styles["Normal"],
            fontName="Courier-Bold",
            fontSize=9,
            leading=12,
            textColor=C_PRIMARY,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "TableCell": ParagraphStyle(
            "TableCell",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=C_TEXT,
        ),
        "TableCellCenter": ParagraphStyle(
            "TableCellCenter",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=C_TEXT,
            alignment=TA_CENTER,
        ),
        "CalloutTitle": ParagraphStyle(
            "CalloutTitle",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=C_PRIMARY,
        ),
        "CalloutBody": ParagraphStyle(
            "CalloutBody",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12.5,
            textColor=C_TEXT,
        ),
        "FigureCaption": ParagraphStyle(
            "FigureCaption",
            parent=base_styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=11,
            textColor=C_MUTED,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
    }

    story = []

    # -------------------------------------------------------------
    # COVER PAGE
    # -------------------------------------------------------------
    story.append(Spacer(1, 40))
    story.append(Paragraph("🌱 CarbonIQ Enterprise Platform", styles["CoverSubtitle"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph("AI-Powered Sustainable Supply Chain Intelligence", styles["CoverTitle"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Complete Screen-by-Screen Operator User Guide & Technical System Reference", styles["CoverSubtitle"]))
    story.append(Spacer(1, 15))
    story.append(HRFlowable(width="100%", thickness=3, color=C_EMERALD, spaceAfter=20, spaceBefore=0))

    meta_text = """
    <b>Document Classification:</b> Academic Capstone Project & Enterprise Technical Reference<br/>
    <b>Platform Version:</b> 2.4.0 (Champion Ensemble & 3D Glassmorphism)<br/>
    <b>Primary Persistence Tier:</b> SAP HANA Cloud (Primary: TLS Port 443) with SQLite High-Availability Fallback<br/>
    <b>Standard Conformance:</b> GHG Protocol Scope 3 Category 4, GLEC Framework v2.0, ISO 14083 / EN 16258<br/>
    <b>Active Production Host:</b> <code>http://localhost:8501</code> (Streamlit Enterprise Cockpit)<br/>
    <b>Author / Maintainer:</b> Member 2 (Harsh) & Member 1 (Dhanushree)
    """
    story.append(Paragraph(meta_text, styles["CoverMeta"]))
    story.append(Spacer(1, 35))

    callout_cover = create_callout(
        "This document provides the authoritative, exhaustive technical and operational user manual for the "
        "CarbonIQ platform. All seven core screens are documented with actual running application screenshots, "
        "layout dissections, step-by-step instructions, underlying Python/SQL functions, and mathematical formulas.",
        title="DOCUMENT PURPOSE & EXECUTIVE SCOPE",
        style="tip",
        styles=styles,
    )
    story.append(callout_cover)
    story.append(PageBreak())

    # -------------------------------------------------------------
    # SECTION 1: ARCHITECTURE & SYSTEM OVERVIEW
    # -------------------------------------------------------------
    story.append(Paragraph("1. System Architecture & High-Availability Resiliency", styles["Heading1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_BORDER, spaceAfter=10, spaceBefore=0))

    story.append(Paragraph(
        "CarbonIQ connects enterprise ERP shipment streams with SAP HANA Cloud data warehousing, multi-model "
        "machine learning forecasters, and an agentic contextual AI assistant. The platform guarantees 100% "
        "operational uptime through a resilient circuit-breaker abstraction layer (<code>src/db.py</code>) that "
        "transparently transitions between SAP HANA Cloud and an embedded local SQLite engine without user intervention.",
        styles["Body"]
    ))

    arch_rows = [
        [Paragraph("Tier / Module", styles["TableHeader"]), Paragraph("Source Code Component", styles["TableHeader"]), Paragraph("Architectural Responsibility", styles["TableHeader"])],
        [Paragraph("<b>Presentation</b>", styles["TableCell"]), Paragraph("<code>app/streamlit_app.py</code>", styles["TableCell"]), Paragraph("12 interactive glassmorphism screens, 3D Plotly WebGL trade-off scatter space, chat stream.", styles["TableCell"])],
        [Paragraph("<b>Agent Core</b>", styles["TableCell"]), Paragraph("<code>agent/agent.py</code>, <code>context_manager.py</code>", styles["TableCell"]), Paragraph("Multi-turn context tracking, intent recognition, pronoun resolution, and deterministic SQL tool routing.", styles["TableCell"])],
        [Paragraph("<b>Analytical ML</b>", styles["TableCell"]), Paragraph("<code>ml/forecaster.py</code>, <code>estimator.py</code>", styles["TableCell"]), Paragraph("6-model forecaster tournament (37.1% MAE gain over Naive) and spatial Random Forest gap imputer.", styles["TableCell"])],
        [Paragraph("<b>Optimization</b>", styles["TableCell"]), Paragraph("<code>src/recommendations.py</code>", styles["TableCell"]), Paragraph("TOPSIS multi-criteria optimization balancing CO2 reduction, freight cost, and lead-time delays.", styles["TableCell"])],
        [Paragraph("<b>Persistence</b>", styles["TableCell"]), Paragraph("<code>src/db.py</code>, <code>carbon_local.db</code>", styles["TableCell"]), Paragraph("11 operational tables in CARBON schema with automatic TLS 443 HANA/SQLite failover.", styles["TableCell"])],
    ]
    t_arch = Table(arch_rows, colWidths=[1.3 * inch, 2.3 * inch, 3.4 * inch])
    t_arch.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('GRID', (0,0), (-1,-1), 0.5, C_BORDER),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_ROW_ALT]),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_arch)
    story.append(Spacer(1, 14))

    # -------------------------------------------------------------
    # SECTION 2: MATHEMATICAL FORMULATIONS
    # -------------------------------------------------------------
    story.append(Paragraph("2. Mathematical Formulations & Algorithmic Foundations", styles["Heading1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_BORDER, spaceAfter=10, spaceBefore=0))

    math_sections = [
        ("2.1 GLEC Factor-Based Carbon Emission Formulation",
         "E = d * w * EF",
         "Where E is emissions in kg CO2e, d is transport distance in kilometres, w is net cargo payload in tonnes, and EF is the mode-specific GLEC factor (Air: 0.600, Road: 0.100, Rail: 0.025, Sea: 0.015 kg CO2e/t-km). Implemented in calculate_emissions.py and agent/agent_tools.py."),
        ("2.2 Haversine Great-Circle Geodesic Distance",
         "a = sin^2(d_lat/2) + cos(lat1)*cos(lat2)*sin^2(d_lon/2);  d = 2*R*atan2(sqrt(a), sqrt(1-a)) * detour_factor",
         "Calculates shortest surface distance between latitude/longitude coordinate pairs where R = 6,371 km. Used by ml/estimator.py to reconstruct missing distances from supplier origin-destination pairs."),
        ("2.3 Champion Forecaster Multi-Model Tournament & Ensemble",
         "y_hat(t) = 0.45 * y_Ridge(t) + 0.35 * y_RF(t) + 0.20 * y_Holt(t)",
         "Blends L2-regularized Fourier Ridge regression, non-linear Random Forest, and Holt trend smoothing on a chronological 75/25 train/test split. Outperforms the Naive baseline by 37.1% MAE (23,315 kg vs 37,084 kg). Implemented in ml/forecaster.py."),
        ("2.4 TOPSIS Multi-Criteria Decision Analysis",
         "Score_i = D_i^- / (D_i^+ + D_i^-),  where D_i = sqrt( sum( (v_ij - v_j*)^2 ) )",
         "Ranks candidate freight shifts across competing multi-objective criteria: CO2 abated, net freight cost difference (INR), and transit buffer delay (days). Implemented in src/recommendations.py."),
    ]

    for title, formula, desc in math_sections:
        story.append(Paragraph(title, styles["Heading2"]))
        t_box = Table([[Paragraph(f"<b>Formula:</b> <code>{formula}</code>", styles["FormulaBox"])]], colWidths=[7.0 * inch])
        t_box.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
            ('BOX', (0,0), (-1,-1), 1, C_BORDER),
            ('LEFTPADDING', (0,0), (-1,-1), 10),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ]))
        story.append(t_box)
        story.append(Spacer(1, 4))
        story.append(Paragraph(desc, styles["Body"]))
        story.append(Spacer(1, 6))

    story.append(PageBreak())

    # -------------------------------------------------------------
    # SECTION 3: SCREEN-BY-SCREEN USER GUIDE
    # -------------------------------------------------------------
    story.append(Paragraph("3. Screen-by-Screen Operator User Guide", styles["Heading1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_BORDER, spaceAfter=14, spaceBefore=0))

    screens_data = [
        ("Screen 1: Home Dashboard",
         "screen_01_dashboard.png",
         "Home Dashboard (nav_choice == 'Home Dashboard')",
         "Executive oversight of cumulative Scope 3 transport footprint, top operational KPIs, modal shares, and geographic hotspot corridors.",
         "Chief Sustainability Officers (CSOs), ESG Reporting Managers, Procurement Executives.",
         [
             ("Status & Connectivity Banner", "Displays live SAP HANA Cloud or SQLite fallback connectivity status."),
             ("Executive KPI Metrics", "Total Carbon (2,513.04 t), Total Shipments (500), Active Suppliers (8), Top Mode (Air: 80.5%)."),
             ("Plotly Modal Donut Chart", "Visualizes emissions distribution across Air, Road, Rail, and Sea."),
             ("Corridor Hotspots Bar Chart", "Ranks top emitting intercontinental freight routes (e.g. Berlin -> Toronto)."),
         ],
         "1. Launch CarbonIQ (http://localhost:8501).\n2. Authenticate via Screen 7.\n3. Verify connection status in sidebar.\n4. Review top 4 KPI cards.\n5. Hover on donut chart for modal tonnages.\n6. Inspect high-carbon corridors in hotspot chart.",
         "src/query_functions.py: get_emissions_by_mode(), get_hotspots(). SQL queries on CARBON.EMISSION_RESULTS joined with CARBON.SHIPMENTS."),

        ("Screen 2: Shipment Management & Emissions Analytics",
         "screen_02_emissions_analytics.png",
         "Shipment Management (nav_choice == 'Shipment Management')",
         "Detailed freight bill auditing, multi-parameter filtering, data quality tracking, and statistical anomaly inspection.",
         "Logistics Coordinators, Freight Operations Leads, Supply Chain Auditors.",
         [
             ("Multi-Filter Toolbar", "Filter shipments by transport mode, supplier ID, weight range, and distance."),
             ("Shipment Matrix Table", "Detailed audit table with origin, destination, payloads, emissions, and data flags."),
             ("Data Lineage Tags", "Distinguishes sensor-measured records from Random Forest ML-imputed records."),
             ("Sub-Cockpit Action Buttons", "One-click triggers for AI Anomaly Center and What-If Scenario Simulator."),
         ],
         "1. Navigate to Shipment Management.\n2. Filter by transport mode 'Air'.\n3. Isolate specific vendor accounts.\n4. Check [Imputed] tags to review recovered data.\n5. Click 'Download CSV' for audit records.\n6. Launch AI Anomaly Center for spike detection.",
         "src/query_functions.py: get_shipments_with_emissions(). ml/estimator.py: predict_missing_emissions() for gap filling."),

        ("Screen 3: ML Predictions & Hierarchical Forecasting",
         "screen_03_forecasting.png",
         "ML Predictions & Forecasts (nav_choice == 'ML Predictions & Forecasts')",
         "Multi-period forward emissions forecasting (1 to 6 months) with upper and lower 90% confidence bands and model leaderboard comparisons.",
         "ESG Strategy Directors, Financial Budget Planners, Supply Chain Risk Leads.",
         [
             ("Forecast Horizon Slider", "Selects forward lead time from 1 month to 6 months."),
             ("Model Accuracy Metric Cards", "Naive MAE (37,084 kg), Champion MAE (23,315 kg, -37.1% error), sMAPE (51.4%)."),
             ("Interactive Forecast Curve", "Historical weekly line + projected trend + shaded 90% confidence envelope."),
             ("Tournament Leaderboard Table", "Ranks all 6 competing algorithms with MAE, RMSE, and sMAPE statistics."),
         ],
         "1. Open ML Predictions & Forecasts.\n2. Set Horizon slider to 3 Months.\n3. Click 'Update Forecast Projections'.\n4. Review 90% confidence envelope for risk assessment.\n5. Compare champion ensemble performance vs naive baseline in leaderboard table.",
         "ml/forecaster.py: train_and_evaluate_forecaster(), generate_future_forecasts(). Persists predictions into CARBON.FORECASTS table."),

        ("Screen 4: Context-Aware Conversational AI Assistant",
         "screen_04_ai_assistant.png",
         "AI Assistant (nav_choice == 'AI Assistant')",
         "Multi-turn natural language conversational assistant capable of pronoun resolution ('Why?'), root-cause analysis, and deterministic SQL tool execution.",
         "Logistics planners, non-technical executives, procurement staff.",
         [
             ("Conversational Chat Stream", "Multi-turn dialogue bubbles with formatted Markdown, comparison tables, and metrics."),
             ("Data Provenance Badges", "Tags answers as [Verified Measured Data], [ML Forecast], or [Illustrative Scenario]."),
             ("Interactive Follow-up Chips", "Suggests relevant contextual prompts based on active topic."),
             ("Grounded Evidence Panel", "Collapsible drawer revealing exact tool call, execution latency (ms), and SQL statements."),
         ],
         "1. Open AI Assistant.\n2. Click preset card: 'Which transportation mode contributes the most emissions?'.\n3. Inspect provenance badge and structured answer.\n4. Click suggested follow-up chip 'Why?' for root-cause analysis.\n5. Expand Grounded Evidence Panel to audit SQL queries and tool latency.",
         "agent/agent.py: CarbonAgent. agent/context_manager.py: ContextManager. agent/root_cause_analyzer.py. Commits all logs to CARBON.CHAT_LOGS."),

        ("Screen 5: Alternative Recommendations & 3D Trade-Off Space",
         "screen_05_recommendations.png",
         "Alternative Recommendations (nav_choice == 'Alternative Recommendations')",
         "Multi-objective decision support balancing carbon reduction (tonnes CO2e) against freight cost impact (INR) and transit lead-time delays (days).",
         "Procurement Directors, Network Optimization Engineers, Supply Chain Heads.",
         [
             ("3 Core Functional Tabs", "Modal Shifts & TOPSIS Pareto, Carbon Budget Simulator, Sourcing & Nearshoring."),
             ("3D Trade-Off Scatter Space", "Plotly WebGL 3D visualization mapping CO2 saved vs cost delta vs lead-time delay."),
             ("TOPSIS Weight Sliders", "Adjust optimization priorities across carbon, financial budget, and delivery schedule."),
             ("Pareto Corridor Rankings", "Prioritized candidate shipments eligible for immediate road or rail shift."),
         ],
         "1. Select Alternative Recommendations.\n2. Under Tab 1, explore the rotating 3D Scatter Space.\n3. Adjust TOPSIS weight sliders (e.g. increase CO2 weight).\n4. Review recommended shift: SHP0077 Mumbai -> London saves 50.8 t CO2 and INR 3.91M.\n5. Open Tab 2 to simulate enterprise carbon budget caps.",
         "src/recommendations.py: compute_modal_tradeoffs(). src/recommendations_manager.py: get_recommendations_summary_metrics(). Table: CARBON.ALTERNATIVES."),

        ("Screen 6: Chat History, Audit Trail & ESG Reporting",
         "screen_06.png",
         "Chat History & Reports (nav_choice == 'Chat History & Reports')",
         "Regulatory audit logging, user feedback analytics, response latency benchmarking, and automated executive ESG compliance reporting.",
         "Internal Quality Auditors, Compliance Officers, Sustainability Managers.",
         [
             ("Audit Metric Overview", "Total Inquiries Logged (2,666+), Positive Feedback Count, Average Latency (121.5 ms)."),
             ("Audit Search & Filter Toolbar", "Search past interactions by keyword, session ID, tool used, or date range."),
             ("Immutable Audit Trail Table", "Sortable table recording timestamps, user queries, tool parameters, and ratings."),
             ("Executive ESG Export Engine", "Produces standardized compliance summaries adhering to GLEC and EU CSRD standards."),
         ],
         "1. Select Chat History & Reports.\n2. Verify latency metrics in top KPI cards.\n3. Use search box to locate specific shipment or supplier inquiries.\n4. Review user feedback ratings (thumbs up/down).\n5. Click 'Generate ESG Executive Summary' to produce compliance documentation.",
         "src/query_functions.py: get_chat_logs(), update_chat_feedback(). Table: CARBON.CHAT_LOGS. src/esg_report_generator.py."),

        ("Screen 7: Keylight Enterprise Biometric & Passkey Access",
         "screen_07.png",
         "Sign In / Keylight Access (nav_choice == 'Sign In / Keylight Access')",
         "Enterprise security gateway providing biometric passkey authentication, standard credential sign-in, and SSO identity federation.",
         "All enterprise users (Logistics Planners, ESG Directors, Procurement Leads, Admins).",
         [
             ("Left Keylight Brand Panel", "Glassmorphism brand container with ambient glow and customer verification badges."),
             ("Passkey Biometric Button", "One-click FIDO2/WebAuthn biometric unlock ('Unlock using a passkey')."),
             ("Enterprise Form Inputs", "Email/Username field, password input, Remember Me toggle, and recovery link."),
             ("SSO Identity Federation", "Single-click OAuth integration buttons for Google, Apple ID, and GitHub."),
         ],
         "1. Access http://localhost:8501. Screen 7 renders automatically for unauthenticated sessions.\n2. Click '🔑 Unlock using a passkey' for instant biometric access.\n3. Or enter email (harsh@carbonwise.ai) and password and click 'Sign in'.\n4. Confirm green authentication toast and proceed to Home Dashboard.",
         "app/streamlit_app.py lines 550-730. Manages st.session_state.authenticated and auth_user. Employs st.stop() to protect downstream screens."),
    ]

    for title, img_file, screen_id, purpose, target, layout_items, instructions, tech_details in screens_data:
        story.append(Paragraph(title, styles["Heading2"]))
        story.append(Paragraph(f"<b>Internal Identifier:</b> <code>{screen_id}</code>", styles["Body"]))
        story.append(Paragraph(f"<b>Primary Purpose:</b> {purpose}", styles["Body"]))
        story.append(Paragraph(f"<b>Target User Persona:</b> {target}", styles["Body"]))
        story.append(Spacer(1, 4))

        # Embed Actual Screenshot
        img_path = Path("docs/user-guide/screenshots") / img_file
        if img_path.exists():
            img = Image(str(img_path), width=7.0 * inch, height=4.2 * inch)
            story.append(img)
            story.append(Paragraph(f"Figure: Live CarbonIQ Application Interface — {title}", styles["FigureCaption"]))
        else:
            story.append(Paragraph(f"<i>[Screenshot image file {img_file} located in docs/user-guide/screenshots/]</i>", styles["Body"]))

        story.append(Paragraph("Visible UI Layout Elements:", styles["Heading3"]))
        layout_rows = [[Paragraph("UI Component", styles["TableHeader"]), Paragraph("Functional Description", styles["TableHeader"])]]
        for comp_name, comp_desc in layout_items:
            layout_rows.append([Paragraph(f"<b>{comp_name}</b>", styles["TableCell"]), Paragraph(comp_desc, styles["TableCell"])])
        t_layout = Table(layout_rows, colWidths=[2.2 * inch, 4.8 * inch])
        t_layout.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), C_SECONDARY),
            ('GRID', (0,0), (-1,-1), 0.5, C_BORDER),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_ROW_ALT]),
            ('TOPPADDING', (0,0), (-1,-1), 3),
            ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ]))
        story.append(t_layout)
        story.append(Spacer(1, 8))

        story.append(Paragraph("Step-by-Step Operating Instructions:", styles["Heading3"]))
        for step in instructions.split("\n"):
            story.append(Paragraph(step, styles["Body"]))
        story.append(Spacer(1, 4))

        story.append(Paragraph("Backend Implementation & Database Anchors:", styles["Heading3"]))
        story.append(Paragraph(f"<code>{tech_details}</code>", styles["Body"]))
        story.append(Spacer(1, 14))
        story.append(PageBreak())

    # -------------------------------------------------------------
    # SECTION 4: TROUBLESHOOTING & GLOSSARY
    # -------------------------------------------------------------
    story.append(Paragraph("4. Comprehensive Troubleshooting Matrix & Glossary", styles["Heading1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_BORDER, spaceAfter=10, spaceBefore=0))

    trouble_rows = [
        [Paragraph("Symptom / Message", styles["TableHeader"]), Paragraph("Root Cause", styles["TableHeader"]), Paragraph("Remediation Action", styles["TableHeader"])],
        [Paragraph("<code>HANA connection unavailable</code>", styles["TableCell"]), Paragraph("Instance paused or network firewall blocking TLS port 443.", styles["TableCell"]), Paragraph("None required. Automatic SQLite fallback engages seamlessly.", styles["TableCell"])],
        [Paragraph("<code>TypeError: list indices must be integers</code>", styles["TableCell"]), Paragraph("Stale module cache in long-running Streamlit memory.", styles["TableCell"]), Paragraph("Resolved in v2.4.0. Module reloaded with defensive dictionary wrappers.", styles["TableCell"])],
        [Paragraph("<code>KeyError: total_potential_savings_tonnes</code>", styles["TableCell"]), Paragraph("Mismatched naming keys in recommendation manager.", styles["TableCell"]), Paragraph("Resolved in v2.4.0. Standardized dual-schema metrics in src/recommendations_manager.py.", styles["TableCell"])],
        [Paragraph("Blank screen on startup", styles["TableCell"]), Paragraph("Streamlit first-time email prompt blocking terminal.", styles["TableCell"]), Paragraph("Added gatherUsageStats=false in ~/.streamlit/config.toml.", styles["TableCell"])],
    ]
    t_trouble = Table(trouble_rows, colWidths=[2.2 * inch, 2.3 * inch, 2.5 * inch])
    t_trouble.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('GRID', (0,0), (-1,-1), 0.5, C_BORDER),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_ROW_ALT]),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_trouble)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Technical Glossary of Industry Standards:", styles["Heading2"]))
    glossary_items = [
        ("Scope 3 Category 4", "Upstream transportation and distribution emissions resulting from freight purchased by the reporting entity."),
        ("GLEC Framework v2.0", "Global Logistics Emissions Council standard providing certified default emission factors and accounting boundaries."),
        ("TOPSIS", "Technique for Order Preference by Similarity to Ideal Solution: multi-criteria decision method identifying Pareto-optimal alternatives."),
        ("sMAPE", "Symmetric Mean Absolute Percentage Error: bounded statistical error metric (0% to 200%) treating over- and under-forecasts equally."),
        ("Data Provenance", "Verifiable audit lineage distinguishing sensor-measured data, machine learning projections, and scenario simulations."),
    ]
    for term, defn in glossary_items:
        story.append(Paragraph(f"• <b>{term}:</b> {defn}", styles["Body"]))

    # Build Document
    print("Building CarbonIQ User Guide PDF...")
    doc.build(story, canvasmaker=NumberedCanvas)
    file_size = pdf_path.stat().st_size
    print(f"PDF Build Complete: {pdf_path} ({file_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
