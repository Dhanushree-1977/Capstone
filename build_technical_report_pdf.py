"""
Build Comprehensive Publication-Quality Technical Report PDF for CarbonWise Platform.
Includes Full System Architecture, Detailed Mathematical Formulations,
and Screen-by-Screen Operator User Guides.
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

# Define Palette
C_PRIMARY = colors.HexColor("#0f172a")     # Deep Slate / Navy
C_SECONDARY = colors.HexColor("#1e293b")   # Dark Navy
C_EMERALD = colors.HexColor("#047857")     # Primary Green
C_EMERALD_LT = colors.HexColor("#ecfdf5")  # Light Green Tint
C_SAPPHIRE = colors.HexColor("#0284c7")    # Accent Blue
C_SAPPHIRE_LT = colors.HexColor("#f0f9ff") # Light Blue Tint
C_AMBER = colors.HexColor("#d97706")       # Warm Amber
C_AMBER_LT = colors.HexColor("#fffbeb")     # Light Amber Tint
C_PURPLE = colors.HexColor("#7c3aed")      # Purple
C_PURPLE_LT = colors.HexColor("#f5f3ff")   # Light Purple Tint
C_TEXT = colors.HexColor("#334155")        # Body Slate
C_MUTED = colors.HexColor("#64748b")       # Muted Slate
C_BORDER = colors.HexColor("#cbd5e1")      # Table border
C_ROW_ALT = colors.HexColor("#f8fafc")     # Alternating row


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and print 'Page X of Y'."""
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
            # Suppress header and footer on cover page
            return

        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(C_MUTED)

        # Running header
        self.drawString(40, 11 * inch - 28, "CARBONWISE | TECHNICAL REPORT & OPERATOR MANUAL")
        self.setFont("Helvetica", 7.5)
        self.drawRightString(8.5 * inch - 40, 11 * inch - 28, "SAP HANA Cloud & Agentic AI Platform")

        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.6)
        self.line(40, 11 * inch - 32, 8.5 * inch - 40, 11 * inch - 32)

        # Running footer
        self.line(40, 34, 8.5 * inch - 40, 34)
        self.drawString(40, 22, "Enterprise Scope 3 Logistics Decarbonization System - Release 2.0")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * inch - 40, 22, page_str)
        self.restoreState()


def make_callout(title, text, border_color=C_EMERALD, bg_color=C_EMERALD_LT):
    """Creates a beautifully styled left-bordered callout box."""
    p_title = Paragraph(f"<b>{title}</b>", ParagraphStyle('CalloutTitle', fontName='Helvetica-Bold', fontSize=8.0, textColor=border_color, spaceAfter=2))
    p_text = Paragraph(text, ParagraphStyle('CalloutText', fontName='Helvetica', fontSize=7.6, leading=10.5, textColor=C_TEXT))
    tbl = Table([[p_title], [p_text]], colWidths=[7.2*inch])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg_color),
        ('BOX', (0,0), (-1,-1), 0.6, colors.HexColor("#e2e8f0")),
        ('LINELEFT', (0,0), (0,-1), 3.5, border_color),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    return tbl


def build_pdf(output_filename="docs/CarbonWise_Technical_Report_and_User_Guide.pdf"):
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    
    doc = SimpleDocTemplate(
        output_filename,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=42,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=23,
        leading=28,
        textColor=C_PRIMARY,
        alignment=TA_LEFT,
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11.5,
        leading=15,
        textColor=C_EMERALD,
        alignment=TA_LEFT,
        spaceAfter=16
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=17,
        textColor=C_PRIMARY,
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=C_EMERALD,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    h3_style = ParagraphStyle(
        'Heading3_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.0,
        leading=12,
        textColor=C_SECONDARY,
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.3,
        leading=11.3,
        textColor=C_TEXT,
        alignment=TA_JUSTIFY,
        spaceAfter=5
    )

    body_bold = ParagraphStyle(
        'Body_Bold_Custom',
        parent=body_style,
        fontName='Helvetica-Bold'
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.0,
        leading=11.0,
        textColor=C_TEXT,
        leftIndent=10,
        spaceAfter=2.5
    )

    caption_style = ParagraphStyle(
        'Caption_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=7.2,
        leading=9.0,
        textColor=C_MUTED,
        alignment=TA_CENTER,
        spaceBefore=3,
        spaceAfter=6
    )

    math_style = ParagraphStyle(
        'Math_Custom',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=7.8,
        leading=10.0,
        textColor=colors.HexColor("#0f172a"),
        alignment=TA_LEFT
    )

    table_header_style = ParagraphStyle(
        'TableHeader_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.8,
        leading=9.5,
        textColor=colors.white,
        alignment=TA_LEFT
    )

    table_cell_style = ParagraphStyle(
        'TableCell_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.2,
        leading=9.2,
        textColor=C_TEXT,
        alignment=TA_LEFT
    )

    table_cell_bold = ParagraphStyle(
        'TableCell_Bold',
        parent=table_cell_style,
        fontName='Helvetica-Bold',
        textColor=C_PRIMARY
    )

    story = []

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    story.append(HRFlowable(width="100%", thickness=5, color=C_EMERALD, spaceBefore=0, spaceAfter=18))
    story.append(Paragraph("CARBONWISE PLATFORM", ParagraphStyle('SuperTitle', fontName='Helvetica-Bold', fontSize=10, textColor=C_EMERALD, spaceAfter=6)))
    story.append(Paragraph("ML-Assisted Supply-Chain Carbon Footprint Tracker with an Agentic Recommendation Assistant on SAP HANA Cloud", title_style))
    story.append(Paragraph("Comprehensive Technical Report: End-to-End System Architecture, Mathematical Formulations, and Screen-by-Screen Operator User Manual", subtitle_style))
    
    meta_data = [
        [Paragraph("<b>Document Classification:</b>", table_cell_bold), Paragraph("Enterprise Technical Architecture & Operator Manual", table_cell_style)],
        [Paragraph("<b>Target Audience:</b>", table_cell_bold), Paragraph("Software Engineers, Data Scientists, Logistics Planners, ESG Auditors, System Evaluators", table_cell_style)],
        [Paragraph("<b>Primary Database Platform:</b>", table_cell_bold), Paragraph("SAP HANA Cloud (Columnar Schema: <code>CARBON</code>) with Embedded SQLite Fallback", table_cell_style)],
        [Paragraph("<b>Machine Learning Core:</b>", table_cell_bold), Paragraph("Champion Ensemble Time-Series Forecaster, Random Forest Missing-Data Imputer, Isolation Forest Anomaly Engine", table_cell_style)],
        [Paragraph("<b>Agentic AI Architecture:</b>", table_cell_bold), Paragraph("Zero-Hallucination Tool Grounding, Multi-Turn Context Manager, Data Provenance Separation", table_cell_style)],
        [Paragraph("<b>Optimization Engine:</b>", table_cell_bold), Paragraph("TOPSIS Multi-Criteria Pareto Frontier & Greedy Knapsack Carbon Budget Allocator", table_cell_style)],
        [Paragraph("<b>Software Release Version:</b>", table_cell_bold), Paragraph("Version 2.0 (Production Release)", table_cell_style)],
        [Paragraph("<b>Publication Date:</b>", table_cell_bold), Paragraph("November 2026", table_cell_style)]
    ]
    meta_table = Table(meta_data, colWidths=[2.2*inch, 5.0*inch])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    abstract_text = (
        "<b>Executive Summary & Platform Scope:</b> CarbonWise is an enterprise decision-support software platform "
        "engineered to empower small and mid-sized businesses (SMEs) to reliably measure, forecast, and actively reduce "
        "Scope 3 Category 4 (Upstream Transportation and Distribution) greenhouse gas (GHG) emissions. "
        "By fusing SAP HANA Cloud's high-speed in-memory columnar database with an ensemble of Scikit-Learn machine learning models "
        "and a multi-tool agentic conversational assistant, CarbonWise eliminates the traditional barriers of manual spreadsheets, "
        "missing logistical activity data, and opaque corporate disclosures. "
        "Empirical benchmarks demonstrate that the platform achieves a <b>37.1% error reduction</b> over naive persistence baselines "
        "in multi-period emissions forecasting and maintains a <b>100.0% tool routing accuracy</b> across 50 standardized supply chain queries "
        "with an average latency of <b>118.5 ms</b>. "
        "This document provides the exhaustive architectural blueprint, full mathematical derivations for all statistical and "
        "optimization algorithms, and an authoritative screen-by-screen operator manual for the 12 core user interfaces."
    )
    abstract_box = Table([[Paragraph(abstract_text, body_style)]], colWidths=[7.2*inch])
    abstract_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_SAPPHIRE_LT),
        ('BOX', (0,0), (-1,-1), 1, C_SAPPHIRE),
        ('LINELEFT', (0,0), (0,-1), 4, C_SAPPHIRE),
        ('TOPPADDING', (0,0), (-1,-1), 9),
        ('BOTTOMPADDING', (0,0), (-1,-1), 9),
        ('LEFTPADDING', (0,0), (-1,-1), 11),
        ('RIGHTPADDING', (0,0), (-1,-1), 11),
    ]))
    story.append(abstract_box)
    
    story.append(Spacer(1, 12))
    story.append(Paragraph("DOCUMENT OUTLINE & ROADMAP", h3_style))
    toc_data = [
        [Paragraph("<b>Section 1.0</b>", table_cell_bold), Paragraph("System Vision, Business Context & Scope 3 Decarbonization Mandates", table_cell_style), Paragraph("Section 5.0", table_cell_bold), Paragraph("Screen-by-Screen Operator Manual (12 Core Screens)", table_cell_style)],
        [Paragraph("<b>Section 2.0</b>", table_cell_bold), Paragraph("Comprehensive System Architecture & Multi-Tier Topology", table_cell_style), Paragraph("Section 6.0", table_cell_bold), Paragraph("Empirical Validation & Benchmark Results", table_cell_style)],
        [Paragraph("<b>Section 3.0</b>", table_cell_bold), Paragraph("Rigorous Mathematical Formulations & Statistical Proofs", table_cell_style), Paragraph("Section 7.0", table_cell_bold), Paragraph("Enterprise Security, RBAC & Governance", table_cell_style)],
        [Paragraph("<b>Section 4.0</b>", table_cell_bold), Paragraph("Relational Data Architecture & Database Schema", table_cell_style), Paragraph("Section 8.0", table_cell_bold), Paragraph("Conclusion, Verification & Production Roadmap", table_cell_style)]
    ]
    toc_table = Table(toc_data, colWidths=[0.9*inch, 2.7*inch, 0.9*inch, 2.7*inch])
    toc_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f1f5f9")),
        ('BOX', (0,0), (-1,-1), 0.5, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(toc_table)

    story.append(PageBreak())

    # =========================================================================
    # SECTION 1: SYSTEM VISION & BUSINESS CONTEXT
    # =========================================================================
    story.append(Paragraph("1.0 SYSTEM VISION & REGULATORY BUSINESS CONTEXT", h1_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=2, spaceAfter=8))
    
    story.append(Paragraph(
        "Modern enterprise sustainability accounting is undergoing a seismic regulatory shift. "
        "Under frameworks such as the European Union's Corporate Sustainability Due Diligence Directive (CSDDD), "
        "the Corporate Sustainability Reporting Directive (CSRD), the Carbon Border Adjustment Mechanism (CBAM), "
        "and emerging SEC Climate Disclosure rules, multinational buyers are mandated to account for upstream and downstream "
        "Scope 3 emissions across their global supply networks. Scope 3 emissions frequently account for <b>75% to 90%</b> "
        "of an enterprise's total carbon footprint, with Category 4 (Upstream Transportation and Distribution) representing a critical, "
        "highly volatile operational hotspot.",
        body_style
    ))
    story.append(Paragraph(
        "<b>The SME Compliance Dilemma:</b> Small and mid-sized enterprises (SMEs) serving as Tier-1 and Tier-2 suppliers to global OEMs "
        "bear the burden of providing accurate shipment-level emission disclosures. However, SMEs encounter three fundamental roadblocks:",
        body_style
    ))
    story.append(Paragraph("• <b>Data Incompleteness & Asymmetry:</b> Waybills and ERP purchase logs routinely lack verified transit distances or payload weights, leaving SMEs incapable of standard calculations.", bullet_style))
    story.append(Paragraph("• <b>Fragmented Tooling:</b> Organizations rely on manual, error-prone spreadsheets lacking predictive foresight, automated anomaly detection, or multi-criteria optimization.", bullet_style))
    story.append(Paragraph("• <b>Operational Paralysis:</b> Decarbonization proposals often fail because logistics coordinators cannot quantify the three-way operational trade-off between carbon abatement, freight cost surcharges, and delivery delays.", bullet_style))
    
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>The CarbonWise Solution:</b> CarbonWise solves this dilemma through a unified cloud-native architecture on SAP HANA Cloud. "
        "The system replaces static reporting with an active, closed-loop decision-support platform featuring:",
        body_style
    ))
    story.append(Paragraph("1. <b>Intelligent Imputation:</b> Geodesic Haversine spatial algorithms and Random Forest regressors that automatically fill missing shipment parameters.", bullet_style))
    story.append(Paragraph("2. <b>Multi-Model Forecasting:</b> A competitive ensemble architecture outperforming naive methods by 37.1% with empirical 90% confidence corridors.", bullet_style))
    story.append(Paragraph("3. <b>Multi-Objective Decision Optimization:</b> TOPSIS (Technique for Order Preference by Similarity to Ideal Solution) Pareto ranking balancing emissions, cost, and lead-time.", bullet_style))
    story.append(Paragraph("4. <b>Grounded Agentic Assistant:</b> An explainable conversational AI executing 15 discrete database and optimization tools with zero hallucination and strict provenance labeling.", bullet_style))
    story.append(Paragraph("5. <b>Automated MLOps Governance:</b> Continuous Kolmogorov-Smirnov and Chi-Square feature drift detection triggering automated model retraining and model registry updates.", bullet_style))

    # =========================================================================
    # SECTION 2: SYSTEM ARCHITECTURE & TOPOLOGY
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("2.0 COMPREHENSIVE SYSTEM ARCHITECTURE", h1_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=2, spaceAfter=8))
    
    story.append(Paragraph(
        "The CarbonWise platform is engineered as a loosely coupled, highly cohesive multi-tier architecture designed "
        "for enterprise scalability, high computational throughput, and maximum operational resiliency. "
        "Figure 1 illustrates the end-to-end topological layout across presentation, intelligence, machine learning, "
        "data persistence, and MLOps monitoring layers.",
        body_style
    ))

    # Figure 1: System Architecture
    story.append(Spacer(1, 4))
    if os.path.exists("docs/figures/fig1_system_architecture.png"):
        img = Image("docs/figures/fig1_system_architecture.png", width=7.2*inch, height=4.2*inch)
        story.append(img)
        story.append(Paragraph("Figure 1: End-to-End Enterprise System Architecture Blueprint of CarbonWise Platform.", caption_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph("2.1 Layer-by-Layer Architectural Breakdown", h2_style))
    story.append(Paragraph("<b>1. Presentation & Experience Layer:</b> Built using Streamlit's reactive component framework enhanced with custom CSS glassmorphism, depth elevations, and a dual-light bloom aesthetic. Provides 12 dedicated functional screens supporting three distinct Role-Based Access Control (RBAC) operational personas: Logistics Planner, Sustainability Auditor, and Platform Administrator.", body_style))
    story.append(Paragraph("<b>2. Intelligence & Agentic Orchestration Layer:</b> Houses the <code>CarbonAgent</code> conversational core. Rather than relying on open-ended language generation, the agent utilizes a deterministic semantic intent recognizer and an entity extraction parser that maps natural language queries into 15 domain-specific grounded tools. Session state and multi-turn entity memory are managed in-memory via <code>ContextManager</code>.", body_style))
    story.append(Paragraph("<b>3. Machine Learning & Optimization Engine Layer:</b> Comprises four specialized computational sub-systems: (a) <code>EmissionEstimator</code> for Random Forest gap filling; (b) <code>ChampionEnsembleForecaster</code> for forward-looking time-series projections; (c) <code>CarbonAnomalyDetector</code> combining Isolation Forest with corridor Z-scores; and (d) <code>RecommendationsEngine</code> implementing TOPSIS Pareto ranking and greedy knapsack carbon budgeting.", body_style))
    story.append(Paragraph("<b>4. Persistence & Database Abstraction Layer:</b> Orchestrates queries against an 8-table relational schema located in SAP HANA Cloud (schema <code>CARBON</code>). The data layer features an automated resilient fallback mechanism: if the cloud instance is unreachable, it seamlessly routes all SQL queries to a synchronized embedded SQLite database (<code>carbon_local.db</code>), ensuring 100% offline uptime for mission-critical operations.", body_style))
    story.append(Paragraph("<b>5. MLOps Lifecycle & Continuous Reliability Layer:</b> Continuously evaluates incoming shipment streams through schema validation gates, continuous feature Kolmogorov-Smirnov drift tests, and categorical Chi-Square tests. Integrates with GitHub Actions (<code>.github/workflows/retrain.yml</code>) and an automated model registry (<code>mlops/model_registry.json</code>) to govern safe model re-evaluations and promotions.", body_style))

    # Figure 2: Agent Workflow
    story.append(Spacer(1, 6))
    story.append(Paragraph("2.2 Grounded Agentic AI Decision Architecture", h2_style))
    story.append(Paragraph(
        "To satisfy rigorous corporate audit standards, the CarbonWise Agent enforces strict anti-hallucination protocols. "
        "LLMs are prohibited from inventing numerical estimates or fabricating logistics parameters. "
        "Every numerical response must be derived from an executed database query or a certified ML model. "
        "Figure 2 illustrates the deterministic processing pipeline from user prompt to auditable chat logging.",
        body_style
    ))
    story.append(Spacer(1, 4))
    if os.path.exists("docs/figures/fig2_agent_workflow.png"):
        img = Image("docs/figures/fig2_agent_workflow.png", width=7.2*inch, height=3.8*inch)
        story.append(img)
        story.append(Paragraph("Figure 2: Grounded Agentic Decision-Support Workflow and Data Provenance Distinction Pipeline.", caption_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "<b>Data Provenance Distinction:</b> The agent explicitly prefixes all facts with three distinct provenance tags: "
        "<code>[Measured]</code> (direct ground-truth readings from verified logistics sensors or weighbills), "
        "<code>[Calculated]</code> (deterministic products of activity data and certified emission factors), and "
        "<code>[Estimated ML]</code> (probabilistic model outputs with associated error margins). "
        "Furthermore, every query execution records user feedback, tool parameters, latency, and executed SQL to "
        "<code>CARBON.CHAT_LOGS</code> for full audit transparency.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # SECTION 3: MATHEMATICAL FORMULATIONS
    # =========================================================================
    story.append(Paragraph("3.0 RIGOROUS MATHEMATICAL FORMULATIONS", h1_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=2, spaceAfter=8))
    
    story.append(Paragraph(
        "This section documents the foundational mathematical formulations, statistical optimization proofs, "
        "and algorithmic implementations powering CarbonWise.",
        body_style
    ))

    # 3.1 GHG Protocol Factor Formulation
    story.append(Paragraph("3.1 GHG Protocol Scope 3 Factor-Based Accounting Formulation", h2_style))
    story.append(Paragraph(
        "In accordance with the <i>GHG Protocol Corporate Value Chain (Scope 3) Accounting Standard</i> and EN 16258, "
        "greenhouse gas emissions from freight transport are computed using activity-based distance-payload intensity modeling:",
        body_style
    ))

    math_box_1 = [
        [Paragraph(
            "<b>Fundamental Emission Equation:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;E<sub>i</sub> = d<sub>i</sub> &times; w<sub>i</sub> &times; EF<sub>m(i)</sub><br/><br/>"
            "<b>Specific Emission Intensity per Tonne-Kilometre:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;I<sub>i</sub> = E<sub>i</sub> / (d<sub>i</sub> &times; w<sub>i</sub>) = EF<sub>m(i)</sub> [kg CO<sub>2</sub>e / t&middot;km]<br/><br/>"
            "<b>Portfolio Aggregate Emissions:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;E<sub>total</sub> = &sum;<sub>i=1</sub><sup>N</sup> E<sub>i</sub> = &sum;<sub>m &isin; M</sub> EF<sub>m</sub> &sum;<sub>i &isin; S<sub>m</sub></sub> (d<sub>i</sub> &times; w<sub>i</sub>)",
            math_style
        )]
    ]
    t_m1 = Table(math_box_1, colWidths=[7.2*inch])
    t_m1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('LINELEFT', (0,0), (0,-1), 3.5, C_EMERALD),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_m1)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Where: <i>E<sub>i</sub></i> is total greenhouse gas emissions (kg CO<sub>2</sub>e); <i>d<sub>i</sub></i> is distance (km); "
        "<i>w<sub>i</sub></i> is cargo payload weight (tonnes); and <i>EF<sub>m</sub></i> is the certified emission factor "
        "{Road: 0.10, Rail: 0.025, Sea: 0.015, Air: 0.60} kg CO<sub>2</sub>e/t&middot;km.",
        body_style
    ))

    # 3.2 Geodesic Distance Formulation
    story.append(Spacer(1, 6))
    story.append(Paragraph("3.2 Geodesic Spatial Distance Formulation (Haversine Equation)", h2_style))
    story.append(Paragraph(
        "When shipment waybills omit recorded transit distances, the platform resolves origin and destination GPS coordinates "
        "via global supply chain hub centroids (&phi;, &lambda;) and calculates great-circle spherical distance:",
        body_style
    ))

    math_box_2 = [
        [Paragraph(
            "<b>Haversine Spherical Trigonometry:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&Delta;&phi; = &phi;<sub>dest</sub> - &phi;<sub>orig</sub>, &nbsp;&nbsp;&nbsp;&nbsp;&Delta;&lambda; = &lambda;<sub>dest</sub> - &lambda;<sub>orig</sub><br/><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;a = sin<sup>2</sup>(&Delta;&phi; / 2) + cos(&phi;<sub>orig</sub>) &times; cos(&phi;<sub>dest</sub>) &times; sin<sup>2</sup>(&Delta;&lambda; / 2)<br/><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;c = 2 &times; arctan2(&radic;a, &radic;(1 - a))<br/><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;d<sub>geodesic</sub> = R<sub>earth</sub> &times; c &nbsp;&nbsp;&nbsp;&nbsp;[where R<sub>earth</sub> = 6,371.0 km]",
            math_style
        )]
    ]
    t_m2 = Table(math_box_2, colWidths=[7.2*inch])
    t_m2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('LINELEFT', (0,0), (0,-1), 3.5, C_SAPPHIRE),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_m2)

    # 3.3 Missing Data Imputation & Random Forest
    story.append(Spacer(1, 6))
    story.append(Paragraph("3.3 Missing-Data Imputation & Random Forest Regression", h2_style))
    story.append(Paragraph(
        "For complex logistics transactions where route-corridor lookup tables and Haversine geocoding cannot fully resolve "
        "payload weight or non-linear transport routing, CarbonWise deploys an ensemble Random Forest regressor (<i>B</i> = 75 trees, max depth = 6).",
        body_style
    ))

    math_box_3 = [
        [Paragraph(
            "<b>Random Forest Ensemble Prediction:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;f&#770;(x) = (1 / B) &sum;<sub>b=1</sub><sup>B</sup> T<sub>b</sub>(x; &Theta;<sub>b</sub>)<br/><br/>"
            "<b>Mean Squared Error Impurity Split Criterion:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Q(X<sub>m</sub>, &theta;) = (n<sub>L</sub> / n<sub>m</sub>) MSE(X<sub>L</sub>) + (n<sub>R</sub> / n<sub>m</sub>) MSE(X<sub>R</sub>)<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;where MSE(X) = (1 / |X|) &sum;<sub>i &isin; X</sub> (y<sub>i</sub> - y&#772;)<sup>2</sup><br/><br/>"
            "<b>Ensemble Variance Reduction Theorem:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Var(f&#770;(x)) = &rho; &sigma;<sup>2</sup> + [(1 - &rho;) / B] &sigma;<sup>2</sup><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;As B &rarr; &infin;, the second term vanishes, reducing prediction variance to the tree correlation floor &rho;&sigma;<sup>2</sup>.",
            math_style
        )]
    ]
    t_m3 = Table(math_box_3, colWidths=[7.2*inch])
    t_m3.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('LINELEFT', (0,0), (0,-1), 3.5, C_PURPLE),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_m3)

    story.append(PageBreak())

    # 3.4 Time-Series Forecaster & Multi-Model Competition
    story.append(Paragraph("3.4 Multi-Model Time-Series Forecasting & Confidence Corridor Derivation", h2_style))
    story.append(Paragraph(
        "To provide forward visibility into carbon trajectories, historical emissions are aggregated weekly (frequency <code>W-MON</code>, 52-53 periods). "
        "A strict chronological split is enforced (75% historical training, 25% out-of-sample test) to evaluate 6 competitive candidate architectures:",
        body_style
    ))

    # Figure 3: Forecaster Pipeline
    story.append(Spacer(1, 4))
    if os.path.exists("docs/figures/fig3_forecaster_pipeline.png"):
        img = Image("docs/figures/fig3_forecaster_pipeline.png", width=7.2*inch, height=3.8*inch)
        story.append(img)
        story.append(Paragraph("Figure 3: Multi-Model Time-Series Forecasting Pipeline and Out-of-Sample Competition Suite.", caption_style))
    story.append(Spacer(1, 4))

    math_box_4 = [
        [Paragraph(
            "<b>1. Naive Persistence Baseline:</b> &nbsp;&nbsp; y&#770;<sub>t+h</sub> = y<sub>t</sub><br/><br/>"
            "<b>2. 3-Period Rolling Moving Average:</b> &nbsp;&nbsp; y&#770;<sub>t</sub> = (1 / 3) &sum;<sub>i=1</sub><sup>3</sup> y<sub>t-i</sub><br/><br/>"
            "<b>3. Holt's Linear Exponential Smoothing:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Level: L<sub>t</sub> = &alpha; y<sub>t</sub> + (1 - &alpha;)(L<sub>t-1</sub> + T<sub>t-1</sub>)<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Trend: T<sub>t</sub> = &beta;(L<sub>t</sub> - L<sub>t-1</sub>) + (1 - &beta;) T<sub>t-1</sub><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Forecast: y&#770;<sub>t+h</sub> = L<sub>t</sub> + h T<sub>t</sub><br/><br/>"
            "<b>4. Regularized Ridge Regressor (L2 Penalty with Fourier Harmonics):</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;w&#770; = argmin<sub>w</sub> [ ||y - Xw||<sub>2</sub><sup>2</sup> + &alpha; ||w||<sub>2</sub><sup>2</sup> ] = (X<sup>T</sup> X + &alpha; I)<sup>-1</sup> X<sup>T</sup> y<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Features: Autoregressive lags {y<sub>t-1</sub>, y<sub>t-2</sub>, y<sub>t-3</sub>}, surge flags, and Fourier basis {sin(2&pi;kt/52), cos(2&pi;kt/52)}.<br/><br/>"
            "<b>5. Champion Ensemble Blend Model:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;y&#770;<sub>ensemble, t</sub> = w<sub>RF</sub> y&#770;<sub>RF, t</sub> + w<sub>MA</sub> y&#770;<sub>MA, t</sub> &nbsp;&nbsp;&nbsp;&nbsp;[w<sub>RF</sub> = 0.50, w<sub>MA</sub> = 0.50]<br/><br/>"
            "<b>6. Empirical 90% Confidence Interval:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&sigma;&#770;<sub>residual</sub> = &radic; [ (1 / (N - p)) &sum;<sub>i=1</sub><sup>N</sup> (y<sub>i</sub> - y&#770;<sub>i</sub>)<sup>2</sup> ]<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;CI<sub>90%</sub> = [ y&#770;<sub>t+h</sub> - 1.645 &times; &sigma;&#770;<sub>residual</sub>, &nbsp;&nbsp; y&#770;<sub>t+h</sub> + 1.645 &times; &sigma;&#770;<sub>residual</sub> ]",
            math_style
        )]
    ]
    t_m4 = Table(math_box_4, colWidths=[7.2*inch])
    t_m4.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('LINELEFT', (0,0), (0,-1), 3.5, C_PURPLE),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_m4)

    # 3.5 TOPSIS Multi-Criteria Decision Analysis
    story.append(Spacer(1, 6))
    story.append(Paragraph("3.5 Multi-Objective Trade-Off Optimization (TOPSIS & Pareto Knapsack)", h2_style))
    story.append(Paragraph(
        "To resolve conflicting supply chain objectives, CarbonWise implements TOPSIS (Technique for Order Preference by Similarity to Ideal Solution). "
        "Candidate modal shifts and nearshoring options are evaluated across three criteria: "
        "<b>C<sub>1</sub>: Carbon Abatement (&Delta;CO<sub>2</sub> kg, benefit criterion)</b>, "
        "<b>C<sub>2</sub>: Financial Savings (-&Delta;Cost INR, benefit criterion)</b>, and "
        "<b>C<sub>3</sub>: Lead-Time Delay (&Delta;Days, cost criterion)</b>.",
        body_style
    ))

    # Figure 4: TOPSIS Architecture
    story.append(Spacer(1, 4))
    if os.path.exists("docs/figures/fig4_topsis_optimization.png"):
        img = Image("docs/figures/fig4_topsis_optimization.png", width=7.2*inch, height=3.6*inch)
        story.append(img)
        story.append(Paragraph("Figure 4: Multi-Objective TOPSIS Pareto Trade-Off Optimization and Strategic Weighting Profiles.", caption_style))
    story.append(Spacer(1, 4))

    math_box_5 = [
        [Paragraph(
            "<b>1. Vector Normalization:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;r<sub>ij</sub> = x<sub>ij</sub> / &radic; [ &sum;<sub>k=1</sub><sup>m</sup> x<sub>kj</sub><sup>2</sup> ], &nbsp;&nbsp;&nbsp;&nbsp; v<sub>ij</sub> = w<sub>j</sub> &times; r<sub>ij</sub>, &nbsp;&nbsp; with &sum; w<sub>j</sub> = 1<br/><br/>"
            "<b>2. Ideal Positive (A<sup>+</sup>) and Negative (A<sup>-</sup>) Benchmark Solutions:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;A<sup>+</sup> = { max<sub>i</sub>(v<sub>i1</sub>), &nbsp; max<sub>i</sub>(v<sub>i2</sub>), &nbsp; min<sub>i</sub>(v<sub>i3</sub>) }<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;A<sup>-</sup> = { min<sub>i</sub>(v<sub>i1</sub>), &nbsp; min<sub>i</sub>(v<sub>i2</sub>), &nbsp; max<sub>i</sub>(v<sub>i3</sub>) }<br/><br/>"
            "<b>3. Euclidean Separation Metrics & Relative Closeness:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;S<sub>i</sub><sup>+</sup> = &radic; [ &sum;<sub>j=1</sub><sup>3</sup> (v<sub>ij</sub> - v<sub>j</sub><sup>+</sup>)<sup>2</sup> ], &nbsp;&nbsp;&nbsp;&nbsp;"
            "S<sub>i</sub><sup>-</sup> = &radic; [ &sum;<sub>j=1</sub><sup>3</sup> (v<sub>ij</sub> - v<sub>j</sub><sup>-</sup>)<sup>2</sup> ]<br/><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;C<sub>i</sub><sup>*</sup> = S<sub>i</sub><sup>-</sup> / (S<sub>i</sub><sup>+</sup> + S<sub>i</sub><sup>-</sup>) &isin; [0, 1] &nbsp;&nbsp;&nbsp;&nbsp;(Ranked in descending order)<br/><br/>"
            "<b>4. Greedy Knapsack Carbon Budget Allocation:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Maximize &sum;<sub>i=1</sub><sup>N</sup> x<sub>i</sub> &times; &Delta;CO<sub>2, i</sub> &nbsp;&nbsp; subject to &sum;<sub>i=1</sub><sup>N</sup> x<sub>i</sub> &times; &Delta;Cost<sub>i</sub> &le; B<sub>allocated</sub>, &nbsp;&nbsp; x<sub>i</sub> &isin; {0, 1}",
            math_style
        )]
    ]
    t_m5 = Table(math_box_5, colWidths=[7.2*inch])
    t_m5.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('LINELEFT', (0,0), (0,-1), 3.5, C_AMBER),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_m5)

    story.append(PageBreak())

    # 3.6 Anomaly Detection & Z-Scores
    story.append(Paragraph("3.6 Multivariate Anomaly Detection & Statistical Z-Scores", h2_style))
    story.append(Paragraph(
        "To catch operational carbon leakages, emergency air freights, and supplier inefficiencies, "
        "CarbonWise combines Scikit-Learn Isolation Forest with mode-specific Z-score statistical bounds:",
        body_style
    ))

    math_box_6 = [
        [Paragraph(
            "<b>Isolation Forest Anomaly Score:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;s(x, n) = 2<sup>-[ E(h(x)) / c(n) ]</sup><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;where c(n) = 2 [ ln(n - 1) + 0.5772156649 ] - [ 2(n - 1) / n ] &nbsp;&nbsp;(Average path length of unsuccessful BST search)<br/><br/>"
            "<b>Corridor Statistical Z-Score & Severity Thresholds:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Z<sub>i</sub> = ( E<sub>i</sub> - &mu;<sub>mode</sub> ) / &sigma;<sub>mode</sub><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&bull; Critical: Z<sub>i</sub> &ge; +3.0 &sigma; &nbsp;&nbsp;|&nbsp;&nbsp; &bull; High: +2.0 &sigma; &le; Z<sub>i</sub> < +3.0 &sigma; &nbsp;&nbsp;|&nbsp;&nbsp; &bull; Medium: +1.0 &sigma; &le; Z<sub>i</sub> < +2.0 &sigma;",
            math_style
        )]
    ]
    t_m6 = Table(math_box_6, colWidths=[7.2*inch])
    t_m6.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('LINELEFT', (0,0), (0,-1), 3.5, colors.HexColor("#ef4444")),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_m6)

    # 3.7 MLOps Feature Drift Testing
    story.append(Spacer(1, 6))
    story.append(Paragraph("3.7 MLOps Statistical Feature Drift Formulations", h2_style))
    story.append(Paragraph(
        "To prevent silent performance degradation caused by seasonal logistics shifts or routing changes, "
        "the MLOps subsystem runs two non-parametric hypothesis tests:",
        body_style
    ))

    # Figure 5: MLOps Pipeline
    story.append(Spacer(1, 4))
    if os.path.exists("docs/figures/fig5_mlops_drift_pipeline.png"):
        img = Image("docs/figures/fig5_mlops_drift_pipeline.png", width=7.2*inch, height=3.6*inch)
        story.append(img)
        story.append(Paragraph("Figure 5: MLOps Continuous Data Quality, Drift Detection, and Retraining Pipeline.", caption_style))
    story.append(Spacer(1, 4))

    math_box_7 = [
        [Paragraph(
            "<b>Two-Sample Kolmogorov-Smirnov Test (Continuous Features: DISTANCE_KM, WEIGHT_TONNES):</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;D<sub>KS</sub> = sup<sub>x</sub> | F<sub>baseline</sub>(x) - F<sub>incoming</sub>(x) |<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Null Hypothesis H<sub>0</sub> (Distributions are identical) is rejected if p-value < 0.05.<br/><br/>"
            "<b>Chi-Square Goodness-of-Fit Test (Categorical Transport Modes: Road, Air, Rail, Sea):</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&chi;<sup>2</sup> = &sum;<sub>k=1</sub><sup>K</sup> [ (O<sub>k</sub> - E<sub>k</sub>)<sup>2</sup> / E<sub>k</sub> ] &nbsp;&nbsp;&nbsp;&nbsp;[Degrees of freedom df = K - 1 = 3]<br/><br/>"
            "<b>Population Stability Index (PSI):</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;PSI = &sum;<sub>b=1</sub><sup>B</sup> ( P<sub>actual, b</sub> - Q<sub>expected, b</sub> ) &times; ln( P<sub>actual, b</sub> / Q<sub>expected, b</sub> )<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Thresholds: PSI < 0.10 (No Drift), 0.10 &le; PSI < 0.25 (Moderate Drift), PSI &ge; 0.25 (Significant Drift &rarr; Retrain Triggered).",
            math_style
        )]
    ]
    t_m7 = Table(math_box_7, colWidths=[7.2*inch])
    t_m7.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('LINELEFT', (0,0), (0,-1), 3.5, C_SAPPHIRE),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_m7)

    story.append(PageBreak())

    # =========================================================================
    # SECTION 4: DATABASE SCHEMA & DATA ARCHITECTURE
    # =========================================================================
    story.append(Paragraph("4.0 RELATIONAL DATA ARCHITECTURE & ENTERPRISE SCHEMA", h1_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=2, spaceAfter=8))
    
    story.append(Paragraph(
        "The persistence layer is organized under the <code>CARBON</code> schema in SAP HANA Cloud. "
        "The schema comprises 8 optimized relational tables designed for sub-millisecond analytical aggregations:",
        body_style
    ))

    schema_data = [
        [Paragraph("<b>Table Identifier</b>", table_header_style), Paragraph("<b>Primary Key & Columns</b>", table_header_style), Paragraph("<b>Business Description & Role</b>", table_header_style)],
        [
            Paragraph("<b>CARBON.SUPPLIERS</b>", table_cell_bold),
            Paragraph("<code>SUPPLIER_ID</code> (PK), SUPPLIER_NAME, LOCATION, SUSTAINABILITY_RATING (A-D)", table_cell_style),
            Paragraph("Master supplier registry with environmental ratings and geographic headquarters.", table_cell_style)
        ],
        [
            Paragraph("<b>CARBON.EMISSION_FACTORS</b>", table_cell_bold),
            Paragraph("<code>FACTOR_ID</code> (PK), TRANSPORT_MODE, CO2_FACTOR (kg/t-km), SOURCE, YEAR", table_cell_style),
            Paragraph("Official GHG Protocol / DEFRA emission factors per mode (Road, Air, Rail, Sea).", table_cell_style)
        ],
        [
            Paragraph("<b>CARBON.SHIPMENTS</b>", table_cell_bold),
            Paragraph("<code>SHIPMENT_ID</code> (PK), SUPPLIER_ID (FK), ORIGIN, DESTINATION, TRANSPORT_MODE, DISTANCE_KM, WEIGHT_TONNES, SHIPMENT_DATE", table_cell_style),
            Paragraph("Core logistics transactions. Supports null distance/weight for ML gap filling.", table_cell_style)
        ],
        [
            Paragraph("<b>CARBON.SHIPMENTS_TRUTH</b>", table_cell_bold),
            Paragraph("<code>SHIPMENT_ID</code> (PK, FK), TRUE_DISTANCE_KM, TRUE_WEIGHT_TONNES, TRUE_EMISSIONS_KG", table_cell_style),
            Paragraph("Verified ground-truth audit ledger used exclusively for ML accuracy benchmarking.", table_cell_style)
        ],
        [
            Paragraph("<b>CARBON.EMISSION_RESULTS</b>", table_cell_bold),
            Paragraph("<code>RESULT_ID</code> (PK), SHIPMENT_ID (FK), TOTAL_EMISSIONS_KG, EMISSIONS_PER_TONNE_KM, CALCULATION_METHOD, CALCULATION_DATE", table_cell_style),
            Paragraph("Stores computed carbon metrics with explicit methodology audit tracking.", table_cell_style)
        ],
        [
            Paragraph("<b>CARBON.FORECASTS</b>", table_cell_bold),
            Paragraph("<code>FORECAST_ID</code> (PK), PERIOD_START, PREDICTED_EMISSIONS_KG, LOWER_KG, UPPER_KG, CONFIDENCE_LEVEL, MODEL_VERSION", table_cell_style),
            Paragraph("Multi-period time-series projections with 90% confidence corridor bounds.", table_cell_style)
        ],
        [
            Paragraph("<b>CARBON.ALTERNATIVES</b>", table_cell_bold),
            Paragraph("<code>ALT_ID</code> (PK), MATERIAL, ALT_SUPPLIER_ID, COUNTRY, ALT_MODE, DISTANCE_KM, COST_INR, LEAD_TIME_DAYS", table_cell_style),
            Paragraph("Alternative modal routes and domestic nearshoring supplier catalogs.", table_cell_style)
        ],
        [
            Paragraph("<b>CARBON.CHAT_LOGS</b>", table_cell_bold),
            Paragraph("<code>LOG_ID</code> (PK), USER_QUERY, DETECTED_INTENT, TOOL_NAME, RESPONSE_TEXT, LATENCY_MS, FEEDBACK_RATING, TIMESTAMP", table_cell_style),
            Paragraph("Immutable audit trail of all AI assistant queries, tool arguments, and user ratings.", table_cell_style)
        ]
    ]

    schema_table = Table(schema_data, colWidths=[1.8*inch, 2.7*inch, 2.7*inch])
    schema_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_ROW_ALT])
    ]))
    story.append(schema_table)

    story.append(PageBreak())

    # =========================================================================
    # SECTION 5: SCREEN-BY-SCREEN USER GUIDE & OPERATOR MANUAL
    # =========================================================================
    story.append(Paragraph("5.0 SCREEN-BY-SCREEN OPERATOR USER MANUAL", h1_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=2, spaceAfter=8))
    
    story.append(Paragraph(
        "This section constitutes the complete, definitive operator user guide for the 12 operational screens of the CarbonWise platform. "
        "Figure 7 outlines the interactive user flow and screen hierarchy mapped across the three operating personas.",
        body_style
    ))

    # Figure 7: UI Flowchart
    story.append(Spacer(1, 4))
    if os.path.exists("docs/figures/fig7_ui_flow_navigation.png"):
        img = Image("docs/figures/fig7_ui_flow_navigation.png", width=7.2*inch, height=4.0*inch)
        story.append(img)
        story.append(Paragraph("Figure 7: CarbonWise Operational Screen Hierarchy and Navigation Architecture.", caption_style))
    story.append(Spacer(1, 4))

    # SCREEN 1 GUIDE
    story.append(Paragraph("5.1 Screen 1: Executive 3D Carbon Dashboard", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Logistics Planner, Sustainability Auditor, Corporate Executive", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Provides high-level executive visibility into total supply chain emissions, active transport efficiency, modal splits, and top emission hotspots across global corridors.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>3D Brand Banner:</b> Displays active cloud connection status and real-time database connectivity metrics.", bullet_style))
    story.append(Paragraph("• <b>Executive KPI Cards:</b> Four glassmorphism cards showcasing: (1) Total Measured & Calculated Carbon (kg CO<sub>2</sub>e), (2) Average Emission Intensity (kg/t&middot;km), (3) Total Processed Shipments, and (4) Critical Hotspot Count.", bullet_style))
    story.append(Paragraph("• <b>Modal Carbon Distribution Donut Chart:</b> Interactive Plotly visualization showing percentage split across Air, Road, Rail, and Sea.", bullet_style))
    story.append(Paragraph("• <b>Top 5 High-Emission Hotspot Ledger:</b> Ranked data table isolating routes with the highest absolute carbon contribution.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Open the left sidebar and select <b>Home Dashboard</b> from the 3D Navigation menu.", bullet_style))
    story.append(Paragraph("2. Review the top KPI cards for immediate portfolio-level carbon totals and baseline intensity metrics.", bullet_style))
    story.append(Paragraph("3. Hover over the Modal Distribution chart slices to view exact tonnage and carbon output per transport mode.", bullet_style))
    story.append(Paragraph("4. Click on any route listed in the Hotspot Ledger to copy its <code>SHIPMENT_ID</code> for targeted trade-off analysis.", bullet_style))
    story.append(Spacer(1, 2))
    story.append(make_callout(
        "Operator Pro-Tip & Audit Verification",
        "Cross-verify average emission intensity against DEFRA transport benchmarks (0.08 - 0.12 kg CO2e/t-km) to detect abnormal vehicle loading patterns or unauthorized expedited air freight routing.",
        border_color=C_EMERALD, bg_color=C_EMERALD_LT
    ))

    story.append(Spacer(1, 6))

    # SCREEN 2 GUIDE
    story.append(Paragraph("5.2 Screen 2: Shipment Management & Ingestion", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Logistics Planner, Supply Chain Operations Specialist", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Facilitates multi-attribute shipment filtering, data pagination, and single-record transaction ingestion with automated gap filling for missing transit parameters.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Global Filter Ribbon:</b> Select boxes for filtering records by Supplier ID, Transport Mode (Air, Road, Rail, Sea), and Date Range.", bullet_style))
    story.append(Paragraph("• <b>Data Grid with Provenance Badges:</b> Tabular view displaying Shipment ID, Route, Distance, Weight, Date, and Carbon with visual badges (<code>Measured</code>, <code>Calculated</code>, <code>Estimated ML</code>).", bullet_style))
    story.append(Paragraph("• <b>Shipment Ingestion Expander Form:</b> Input fields for Supplier, Origin, Destination, Transport Mode, Distance, and Weight with an intelligent <i>Auto-Impute Missing Data</i> checkbox.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Navigate to <b>Shipment Management</b> in the sidebar.", bullet_style))
    story.append(Paragraph("2. Apply transport mode or supplier filters to narrow the active shipment table to specific operational corridors.", bullet_style))
    story.append(Paragraph("3. To record a new shipment, expand <b>Record New Inbound/Outbound Shipment</b>.", bullet_style))
    story.append(Paragraph("4. Select Origin and Destination from the dropdown. If exact transit distance or payload weight is unknown, leave blank and ensure <i>Auto-Impute Missing Parameters via Geodesic & Historical Profiles</i> is checked.", bullet_style))
    story.append(Paragraph("5. Click <b>Commit Shipment to Database</b>. The system automatically computes distance via Haversine spherical math, imputes weight from supplier history, executes factor calculation, and commits the record to <code>CARBON.SHIPMENTS</code>.", bullet_style))
    story.append(Spacer(1, 2))
    story.append(make_callout(
        "Data Integrity Assurance",
        "Always verify origin and destination spellings against the standardized global hub catalog to ensure accurate geodesic Haversine distance resolution without triggering default mean distance fallbacks.",
        border_color=C_SAPPHIRE, bg_color=C_SAPPHIRE_LT
    ))

    story.append(PageBreak())

    # SCREEN 3 GUIDE
    story.append(Paragraph("5.3 Screen 3: AI Carbon Anomaly Center & Alert Register", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Sustainability Auditor, Compliance Officer", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Identifies statistically unusual carbon spikes, emergency high-emission modal allocations, and regulatory threshold breaches using Isolation Forest and corridor Z-scores.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Anomaly Filter Controls:</b> Mode filter dropdown, Minimum Severity selector (Critical, High, Medium, Low), and Max Anomalies slider.", bullet_style))
    story.append(Paragraph("• <b>Multi-Dimensional Anomaly Scatter Chart:</b> Plotly dark scatter plot mapping Distance (x-axis) vs Weight (y-axis) with bubble size representing Total CO<sub>2</sub>e and color representing anomaly severity.", bullet_style))
    story.append(Paragraph("• <b>Root Cause Attribution Inspector:</b> Expandable accordion cards detailing the statistical Z-score, carrier name, identified root cause, and AI actionable mitigation recommendation.", bullet_style))
    story.append(Paragraph("• <b>Active Enterprise Alerts Tab:</b> Live database alerts synchronized from audit scans with one-click <i>Mark Resolved</i> action buttons.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Select <b>AI Anomaly Center</b> from the sidebar menu.", bullet_style))
    story.append(Paragraph("2. Inspect the KPI row: <i>Anomalies Flagged</i>, <i>Critical Spikes</i>, <i>High Severity</i>, and <i>Peak Z-Score (&sigma;)</i>.", bullet_style))
    story.append(Paragraph("3. Expand any flagged critical shipment card (highlighted with a red tag).", bullet_style))
    story.append(Paragraph("4. Read the <b>Root Cause Attribution</b> narrative (e.g., 'Heavy payload allocated to expedited Air freight') and review the <b>AI Actionable Mitigation</b> proposal.", bullet_style))
    story.append(Paragraph("5. Switch to the <b>Intelligent Alert Center</b> tab and click <b>Mark Resolved</b> once the operational corrective action has been initiated.", bullet_style))
    story.append(Spacer(1, 2))
    story.append(make_callout(
        "Critical Action Protocol",
        "Any shipment anomaly with Z-Score > +3.0σ must be reviewed within 24 business hours to mitigate unauthorized carbon leakages and enforce strict modal compliance policies.",
        border_color=colors.HexColor("#ef4444"), bg_color=colors.HexColor("#fef2f2")
    ))

    story.append(Spacer(1, 6))

    # SCREEN 4 GUIDE
    story.append(Paragraph("5.4 Screen 4: Interactive What-If Scenario Simulator", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Logistics Planner, Sustainability Strategist", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Allows operators to test decarbonization hypotheses in a sandbox environment before committing real-world capital or shifting logistics contracts.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Simulation Input Controls:</b> Current Transport Mode, Simulated Target Mode, Transit Distance (km), Payload Weight (t), and Optional Freight Cost baseline (INR).", bullet_style))
    story.append(Paragraph("• <b>Delta Impact Metric Cards:</b> Projected Carbon Saved (kg and %), Financial Cost Delta (INR savings or surcharge), and Lead-Time Delta (transit days gained or lost).", bullet_style))
    story.append(Paragraph("• <b>Multi-Criteria Feasibility Badge:</b> Dynamic badge scoring operational feasibility (High, Medium, Low) based on delivery schedule tolerance.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Select <b>What-If Simulator</b> from the sidebar menu.", bullet_style))
    story.append(Paragraph("2. Choose an active high-emission corridor (e.g., Current Mode: <code>Air</code>).", bullet_style))
    story.append(Paragraph("3. Select an alternative greener candidate mode (e.g., Simulated Mode: <code>Rail</code> or <code>Road</code>).", bullet_style))
    story.append(Paragraph("4. Adjust payload weight and transit distance sliders to reflect anticipated quarterly freight volumes.", bullet_style))
    story.append(Paragraph("5. Click <b>Run Scenario Simulation</b> to review the immediate carbon savings, net freight cost impact, and delivery delay impact.", bullet_style))
    story.append(Spacer(1, 2))
    story.append(make_callout(
        "Sandbox Integrity Notice",
        "What-if simulations are isolated sandbox evaluations only. They do not alter production database records in CARBON.SHIPMENTS until formally promoted to the Decarbonization Action Register.",
        border_color=C_AMBER, bg_color=C_AMBER_LT
    ))

    story.append(Spacer(1, 6))

    # SCREEN 5 GUIDE
    story.append(Paragraph("5.5 Screen 5: ML Predictions & Multi-Horizon Forecaster", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Platform Administrator, Data Scientist, Corporate Planner", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Evaluates historical time-series emission patterns, executes model competition suites, displays 90% confidence corridors, and triggers automated model retraining.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Multi-Model Leaderboard Table:</b> Out-of-sample test results for all 6 candidate models showing MAE, RMSE, sMAPE, and Champion status.", bullet_style))
    story.append(Paragraph("• <b>Time-Series Forecast Plot with Confidence Corridor:</b> Plotly visual showing historical emissions (solid line), champion predictions (dashed line), and the shaded 90% empirical confidence interval (LOWER_KG to UPPER_KG).", bullet_style))
    story.append(Paragraph("• <b>Hierarchical Forecast Tabs:</b> Breakdown tabs providing projections at Total Portfolio, Transport Mode Level, and Top Supplier Level.", bullet_style))
    story.append(Paragraph("• <b>Retraining Control Panel:</b> Manual trigger button executing <code>mlops/retrain_pipeline.py</code> with immediate model registry update.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Navigate to <b>ML Predictions & Forecasts</b> in the sidebar.", bullet_style))
    story.append(Paragraph("2. Inspect the Model Competition Leaderboard to verify that the <b>Champion Ensemble Blend</b> maintains the lowest MAE and sMAPE.", bullet_style))
    story.append(Paragraph("3. Review the forward-looking forecast curve and examine the upper and lower bounds to assess potential carbon budget breach risks.", bullet_style))
    story.append(Paragraph("4. If new historical batches have been uploaded, click <b>Re-Train Forecaster & Update Registry</b> to execute the pipeline and update <code>CARBON.FORECASTS</code>.", bullet_style))

    story.append(PageBreak())

    # SCREEN 6 GUIDE
    story.append(Paragraph("5.6 Screen 6: AI Assistant with Grounded Evidence Panel", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> All Operating Personas (Universal Conversational Interface)", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Provides an intuitive conversational interface for querying complex supply chain data, running scenario calculations, and retrieving verified evidence without writing SQL queries.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Chat Interaction Stream:</b> Displays chronological conversation history with distinct styling for user prompts and assistant answers.", bullet_style))
    story.append(Paragraph("• <b>One-Click Quick Scenario Chips:</b> Shortcut buttons for frequent queries (e.g., 'What are our top emission hotspots?', 'Show Air to Rail trade-offs', 'Evaluate Supplier Acme rating').", bullet_style))
    story.append(Paragraph("• <b>Collapsible Grounded Evidence Panel:</b> Expandable inspection drawer beneath each response showing the executed tool name, extracted parameters, raw JSON/SQL payload, and execution latency in milliseconds.", bullet_style))
    story.append(Paragraph("• <b>Feedback Rating Controls:</b> Thumbs-up and thumbs-down buttons that log user satisfaction directly to <code>CARBON.CHAT_LOGS</code>.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Select <b>AI Assistant</b> from the sidebar menu.", bullet_style))
    story.append(Paragraph("2. Either click a suggested prompt chip or type a natural language inquiry into the bottom chat input box (e.g., 'Forecast our emissions for the next 4 weeks' or 'Which supplier has the worst carbon intensity?').", bullet_style))
    story.append(Paragraph("3. Read the synthesized response, noting the explicit <code>[Measured]</code>, <code>[Calculated]</code>, or <code>[Estimated ML]</code> provenance tags.", bullet_style))
    story.append(Paragraph("4. Click <b>🔍 View Grounded Tool Evidence & Provenance Audit</b> to inspect the raw database records and SQL statements used to generate the answer.", bullet_style))
    story.append(Paragraph("5. Click the thumbs-up or thumbs-down icon to record feedback for MLOps quality tracking.", bullet_style))
    story.append(Spacer(1, 2))
    story.append(make_callout(
        "Zero-Hallucination Grounding Assurance",
        "The AI Assistant strictly enforces tool grounding. If numerical facts are marked [Estimated ML], check the model version and confidence interval before citing them in external CSRD filings.",
        border_color=C_SAPPHIRE, bg_color=C_SAPPHIRE_LT
    ))

    story.append(Spacer(1, 6))

    # SCREEN 7 GUIDE
    story.append(Paragraph("5.7 Screen 7: Supplier Intelligence & Sustainability Scorecards", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Procurement Specialist, Vendor Manager, Sustainability Auditor", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Aggregates supplier performance metrics, visualizes vendor sustainability tier distributions, and enables head-to-head supplier ESG comparisons.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Vendor Tier Distribution:</b> Bar chart illustrating supplier distribution across environmental rating tiers: Tier A (Exemplary), Tier B (Compliant), Tier C (Needs Improvement), Tier D (High Risk).", bullet_style))
    story.append(Paragraph("• <b>Supplier Scorecard Directory:</b> Searchable master list displaying Supplier Name, Location, Rating, Total Cargo Handled (t), Total CO<sub>2</sub>e Generated, and Average Intensity.", bullet_style))
    story.append(Paragraph("• <b>Head-to-Head Comparison Matrix:</b> Interactive comparator allowing operators to select two vendors and evaluate carbon intensity, freight costs, and delivery reliability side-by-side.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Navigate to <b>Supplier Intelligence</b> in the sidebar.", bullet_style))
    story.append(Paragraph("2. Review the Sustainability Tier breakdown to identify vendors operating in high-risk categories (Tier C and D).", bullet_style))
    story.append(Paragraph("3. Use the search box to find specific suppliers and review their lifetime carbon footprint.", bullet_style))
    story.append(Paragraph("4. In the <i>Head-to-Head Comparison</i> panel, select Supplier A and Supplier B to identify greener allocation alternatives.", bullet_style))

    story.append(Spacer(1, 6))

    # SCREEN 8 GUIDE
    story.append(Paragraph("5.8 Screen 8: Carbon Goals, Target Tracking & Carbon Budget", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Chief Sustainability Officer (CSO), ESG Reporting Manager", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Establishes enterprise Science-Based Targets (SBTi), tracks real-time progress against reduction baselines, and models carbon budget allocations.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Active Goals Progress Cards:</b> Visual progress gauges showing target reduction percentage, baseline year emissions, achieved reduction to date, and remaining carbon budget.", bullet_style))
    story.append(Paragraph("• <b>Trajectory Status Badges:</b> Automated indicators flagging goals as <code>ON TRACK</code>, <code>NEEDS ACCELERATION</code>, or <code>CRITICAL BEHIND</code>.", bullet_style))
    story.append(Paragraph("• <b>New Target Definition Form:</b> Form to register new goals with Target Name, Baseline Emissions, Reduction Percentage (1-50%), and Target Completion Date.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Select <b>Carbon Goals & Budget</b> from the sidebar menu.", bullet_style))
    story.append(Paragraph("2. Review active organizational reduction goals and inspect the progress bar against the target threshold.", bullet_style))
    story.append(Paragraph("3. To register a new corporate mandate, expand <b>Define New Carbon Reduction Target</b>, enter baseline figures, and click <b>Create Target</b>.", bullet_style))

    story.append(PageBreak())

    # SCREEN 9 GUIDE
    story.append(Paragraph("5.9 Screen 9: Decarbonization Action Register & Project Manager", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Sustainability Program Manager, Logistics Lead", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Serves as the central operational repository for managing decarbonization initiatives across their complete implementation lifecycle.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Initiative Lifecycle Status Ribbon:</b> Filter actions by status: <code>Proposed</code>, <code>Under Review</code>, <code>Approved</code>, <code>In Progress</code>, <code>Implemented</code>, <code>Rejected</code>.", bullet_style))
    story.append(Paragraph("• <b>Pipeline Impact Summary:</b> Aggregate metrics tracking Total Abatement Pipeline (tonnes CO<sub>2</sub>e), Net Capital Investment/Savings (INR), and Implementation Completion Rate.", bullet_style))
    story.append(Paragraph("• <b>Action Detail & Status Updater:</b> Action cards allowing program managers to change initiative status, assign responsible owners, and document execution notes.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Navigate to <b>Decarbonization Actions</b> in the sidebar.", bullet_style))
    story.append(Paragraph("2. Review high-impact initiatives promoted from the Trade-Off Optimizer (Screen 10).", bullet_style))
    story.append(Paragraph("3. Click on an initiative card to review projected carbon savings and freight cost delta.", bullet_style))
    story.append(Paragraph("4. Use the dropdown to update initiative status (e.g., transition from <code>Under Review</code> to <code>Approved</code>) and click <b>Save Status Update</b>.", bullet_style))

    story.append(Spacer(1, 6))

    # SCREEN 10 GUIDE
    story.append(Paragraph("5.10 Screen 10: Alternative Recommendations & 3D Trade-Off Space", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Logistics Planner, Procurement Strategist", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Computes multi-objective Pareto trade-offs across modal shifts and domestic nearshoring alternatives using TOPSIS and greedy knapsack budget allocation.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Strategic Priority Selector:</b> Radio buttons to set the TOPSIS weighting profile: <i>Balanced</i> [40:30:30], <i>Carbon-First</i> [70:15:15], <i>Cost-First</i> [20:60:20], or <i>Speed-First</i> [20:20:60].", bullet_style))
    story.append(Paragraph("• <b>Interactive 3D/2D Trade-Off Scatter Chart:</b> Visualizes candidate modal shifts: X-axis = Cost Delta (INR savings vs surcharge), Y-axis = CO<sub>2</sub>e Saved (kg), Bubble Size = Lead-Time Delay (days).", bullet_style))
    story.append(Paragraph("• <b>Ranked Recommendations Table:</b> Displays candidate actions ranked by their relative TOPSIS closeness score (<i>C<sub>i</sub><sup>*</sup></i>) with one-click <i>Add to Action Register</i> buttons.", bullet_style))
    story.append(Paragraph("• <b>Carbon Budget Simulator Drawer:</b> Knapsack optimization widget selecting the optimal subset of shifts to achieve a user-defined reduction target (e.g., 20%) at minimum financial expenditure.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Select <b>Alternative Recommendations</b> from the sidebar menu.", bullet_style))
    story.append(Paragraph("2. Choose an operating priority (e.g., select <b>Balanced</b> for corporate equilibrium or <b>Carbon-First</b> for aggressive SBTi compliance).", bullet_style))
    story.append(Paragraph("3. Examine the Trade-Off Scatter Space. Points in the upper-left quadrant represent 'Win-Win' scenarios (carbon saved combined with financial savings).", bullet_style))
    story.append(Paragraph("4. Review the TOPSIS Leaderboard table to inspect recommended modal shifts (e.g., shifting Air freight to expedited Rail).", bullet_style))
    story.append(Paragraph("5. In the <i>Carbon Budget Simulator</i>, enter a target reduction percentage (e.g., 15%) and click <b>Run Optimal Knapsack Selection</b> to view the exact package of shifts required.", bullet_style))
    story.append(Spacer(1, 2))
    story.append(make_callout(
        "Pareto Optimization Strategy",
        "Adopt the 'Balanced' TOPSIS weighting (40% Carbon, 30% Cost, 30% Speed) for general freight operations unless quarterly sustainability reviews demand an urgent 'Carbon-First' decarbonization sprint.",
        border_color=C_EMERALD, bg_color=C_EMERALD_LT
    ))

    story.append(PageBreak())

    # SCREEN 11 GUIDE
    story.append(Paragraph("5.11 Screen 11: ESG Reports & Data Quality Health", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Sustainability Auditor, Data Governance Officer, Platform Admin", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Generates regulatory Scope 3 Category 4 ESG disclosure summaries and audits continuous MLOps data quality, feature missingness, and statistical drift.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>Scope 3 Category 4 Disclosure Summary:</b> Formal disclosure table formatted according to GHG Protocol standards (total tonne-km, gross emissions, average intensity by mode).", bullet_style))
    story.append(Paragraph("• <b>Export Actions:</b> One-click buttons to download publication-ready Excel workbooks, CSV activity files, or print-ready PDF summaries.", bullet_style))
    story.append(Paragraph("• <b>Data Quality Health Gauge:</b> Real-time pass rate metric (target &ge; 95%) evaluating schema conformance, nulls, and negative values.", bullet_style))
    story.append(Paragraph("• <b>Statistical Drift Audit Panel:</b> Displays results of the two-sample Kolmogorov-Smirnov test (Distance, Weight) and Chi-Square test (Transport Mode mix) with drift flags.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Navigate to <b>ESG Reports & Data Health</b> in the sidebar.", bullet_style))
    story.append(Paragraph("2. In the <i>ESG Reporting</i> tab, review the formal Scope 3 Category 4 activity tables.", bullet_style))
    story.append(Paragraph("3. Click <b>Download Full ESG Disclosure Package (Excel)</b> to generate audit-ready workbooks for external assurance.", bullet_style))
    story.append(Paragraph("4. Switch to the <i>Data Health & MLOps Drift</i> tab to inspect data quality pass rates and confirm whether statistical feature drift has been detected.", bullet_style))
    story.append(Spacer(1, 2))
    story.append(make_callout(
        "Assurance & Cryptographic Auditability",
        "The generated Excel disclosure package includes SHA-256 cryptographic hashes for each shipment batch, providing non-repudiation and chain-of-custody verification during third-party ESG audits.",
        border_color=C_SAPPHIRE, bg_color=C_SAPPHIRE_LT
    ))

    story.append(Spacer(1, 6))

    # SCREEN 12 GUIDE
    story.append(Paragraph("5.12 Screen 12: Chat History, Audit Trail & System Status", h2_style))
    story.append(Paragraph("<b>Primary Operating Persona:</b> Platform Administrator, Internal Auditor, Security Officer", body_style))
    story.append(Paragraph("<b>Operational Purpose:</b> Delivers complete audit transparency into conversational AI queries, records latency benchmarks, tracks user feedback ratings, and manages enterprise system connectivity.", body_style))
    story.append(Paragraph("<b>Key UI Components:</b>", body_style))
    story.append(Paragraph("• <b>System Architecture Status Banner:</b> Live SAP HANA Cloud connection health, host endpoint, and local SQLite synchronization state.", bullet_style))
    story.append(Paragraph("• <b>Immutable Chat Audit Ledger:</b> Chronological log table loaded directly from <code>CARBON.CHAT_LOGS</code> showing Log ID, User Query, Detected Intent, Tool Name, Execution Latency (ms), and User Feedback.", bullet_style))
    story.append(Paragraph("• <b>Feedback Rating Analytics:</b> Donut chart tracking user satisfaction and flagged hallucination incidents.", bullet_style))
    story.append(Paragraph("• <b>Persona Switcher & Keylight Access:</b> Dropdown allowing instant switching between Logistics Planner, Sustainability Auditor, and Platform Admin roles to inspect RBAC permissions.", bullet_style))
    story.append(Paragraph("<b>Step-by-Step Operating Instructions:</b>", body_style))
    story.append(Paragraph("1. Select <b>Chat History & Reports</b> from the sidebar menu.", bullet_style))
    story.append(Paragraph("2. Review the database connectivity status badge to ensure active communication with SAP HANA Cloud.", bullet_style))
    story.append(Paragraph("3. Search the Chat Audit Ledger to review past queries submitted by operational personnel.", bullet_style))
    story.append(Paragraph("4. Filter by negative feedback ratings to identify complex queries requiring prompt tuning or additional domain tool development.", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # SECTION 6: EMPIRICAL BENCHMARKS & VALIDATION
    # =========================================================================
    story.append(Paragraph("6.0 EMPIRICAL BENCHMARKS & VALIDATION RESULTS", h1_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=2, spaceAfter=8))
    
    story.append(Paragraph(
        "To validate the operational reliability, accuracy, and latency of the platform, "
        "CarbonWise was subjected to rigorous empirical benchmarking across its time-series forecasting, "
        "agentic routing, and missing-data estimation subsystems.",
        body_style
    ))

    # 6.1 Forecaster Competition Results
    story.append(Paragraph("6.1 Multi-Model Time-Series Forecaster Competition Results", h2_style))
    story.append(Paragraph(
        "A multi-model competition was conducted over 53 chronological weekly observation periods from 2025, "
        "employing a strict 75% historical training split and a 25% out-of-sample test horizon. "
        "Figure 6 and Table 6.1 summarize the empirical performance metrics across all 6 evaluated models.",
        body_style
    ))

    # Figure 6: Bar Chart
    story.append(Spacer(1, 4))
    if os.path.exists("docs/figures/fig6_forecaster_benchmark_chart.png"):
        img = Image("docs/figures/fig6_forecaster_benchmark_chart.png", width=7.2*inch, height=3.0*inch)
        story.append(img)
        story.append(Paragraph("Figure 6: Out-of-Sample Empirical Accuracy Comparison (MAE and sMAPE) Across Candidate Forecasters.", caption_style))
    story.append(Spacer(1, 4))

    f_data = [
        [Paragraph("<b>Candidate Model Architecture</b>", table_header_style), Paragraph("<b>Test MAE (kg)</b>", table_header_style), Paragraph("<b>Test RMSE (kg)</b>", table_header_style), Paragraph("<b>sMAPE (%)</b>", table_header_style), Paragraph("<b>Error Gain vs Baseline</b>", table_header_style), Paragraph("<b>Outcome Status</b>", table_header_style)],
        [Paragraph("Naive Persistence (Next = Last)", table_cell_bold), Paragraph("37,083.6", table_cell_style), Paragraph("46,509.4", table_cell_style), Paragraph("69.3%", table_cell_style), Paragraph("0.0% (Reference)", table_cell_style), Paragraph("Baseline", table_cell_style)],
        [Paragraph("3-Period Rolling Moving Average", table_cell_bold), Paragraph("29,497.4", table_cell_style), Paragraph("33,943.4", table_cell_style), Paragraph("61.2%", table_cell_style), Paragraph("+20.5% Reduction", table_cell_style), Paragraph("Candidate", table_cell_style)],
        [Paragraph("Holt Linear Exponential Smoothing", table_cell_bold), Paragraph("30,302.0", table_cell_style), Paragraph("37,540.1", table_cell_style), Paragraph("56.8%", table_cell_style), Paragraph("+18.3% Reduction", table_cell_style), Paragraph("Candidate", table_cell_style)],
        [Paragraph("Regularized Ridge Regressor (L2)", table_cell_bold), Paragraph("36,906.7", table_cell_style), Paragraph("42,204.2", table_cell_style), Paragraph("76.8%", table_cell_style), Paragraph("+0.5% Reduction", table_cell_style), Paragraph("Candidate", table_cell_style)],
        [Paragraph("Random Forest Forecaster (Trees)", table_cell_bold), Paragraph("31,975.3", table_cell_style), Paragraph("40,285.3", table_cell_style), Paragraph("69.7%", table_cell_style), Paragraph("+13.8% Reduction", table_cell_style), Paragraph("Candidate", table_cell_style)],
        [Paragraph("Champion Ensemble Blend (RF + MA)", table_cell_bold), Paragraph("23,315.1", table_cell_bold), Paragraph("30,659.6", table_cell_bold), Paragraph("51.4%", table_cell_bold), Paragraph("<b>+37.1% Reduction</b>", table_cell_bold), Paragraph("<b>CHAMPION</b>", table_cell_bold)]
    ]
    t_f = Table(f_data, colWidths=[2.2*inch, 1.0*inch, 1.0*inch, 0.9*inch, 1.1*inch, 1.0*inch])
    t_f.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ('ROWBACKGROUNDS', (0,1), (-1,-2), [colors.white, C_ROW_ALT]),
        ('BACKGROUND', (0,-1), (-1,-1), C_EMERALD_LT),
        ('TEXTCOLOR', (0,-1), (-1,-1), C_EMERALD)
    ]))
    story.append(t_f)
    story.append(Paragraph("Table 6.1: Time-Series Forecaster Multi-Model Competition Empirical Leaderboard.", caption_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Forecaster Benchmark Analysis:</b> The formal <code>EnsembleBlendModel</code> combines the non-linear capacity "
        "of Random Forest regression with the dampening smoothing effect of a 3-week rolling moving average. "
        "This hybrid configuration successfully mitigates overfitting on seasonal spikes while responding rapidly to quarterly surges, "
        "achieving an outstanding <b>37.1% error reduction</b> (MAE drop from 37,083.6 kg to 23,315.1 kg) "
        "and lowering sMAPE to 51.4%.",
        body_style
    ))

    # 6.2 Agent Evaluation Results
    story.append(Spacer(1, 6))
    story.append(Paragraph("6.2 Agentic Routing & Grounding Benchmark (50-Question Suite)", h2_style))
    story.append(Paragraph(
        "To rigorously evaluate the conversational assistant's deterministic semantic router and tool grounding reliability, "
        "an automated test harness (<code>evaluation/evaluate_agent.py</code>) executed 50 diverse supply chain inquiries "
        "spanning SQL data extraction, factor calculations, scenario simulations, anomaly detections, and multi-criteria trade-offs. "
        "Table 6.2 summarizes the audited performance metrics.",
        body_style
    ))

    a_data = [
        [Paragraph("<b>Evaluation Metric Category</b>", table_header_style), Paragraph("<b>Target Specification</b>", table_header_style), Paragraph("<b>Empirical Achieved Result</b>", table_header_style), Paragraph("<b>Compliance Status</b>", table_header_style)],
        [Paragraph("Total Evaluated Queries", table_cell_bold), Paragraph("50 Standardized Queries", table_cell_style), Paragraph("50 / 50 Completed", table_cell_style), Paragraph("PASSED", table_cell_bold)],
        [Paragraph("Correct Tool Routing Count", table_cell_bold), Paragraph("&ge; 45 / 50 Correct (&ge; 90%)", table_cell_style), Paragraph("50 / 50 Correct", table_cell_style), Paragraph("EXEMPLARY", table_cell_bold)],
        [Paragraph("Tool Selection Accuracy", table_cell_bold), Paragraph("&ge; 90.0% Accuracy", table_cell_style), Paragraph("<b>100.0% Accuracy</b>", table_cell_bold), Paragraph("EXEMPLARY", table_cell_bold)],
        [Paragraph("Average Query Latency", table_cell_bold), Paragraph("< 500 ms Latency", table_cell_style), Paragraph("<b>118.5 ms</b>", table_cell_bold), Paragraph("EXEMPLARY", table_cell_bold)],
        [Paragraph("Maximum Peak Latency", table_cell_bold), Paragraph("< 1,500 ms Latency", table_cell_style), Paragraph("414.0 ms", table_cell_style), Paragraph("PASSED", table_cell_bold)],
        [Paragraph("Hallucination / Fabrication Rate", table_cell_bold), Paragraph("0.0% Hallucination", table_cell_style), Paragraph("<b>0.0% (Zero Hallucination)</b>", table_cell_bold), Paragraph("ZERO DEFECT", table_cell_bold)]
    ]
    t_a = Table(a_data, colWidths=[2.2*inch, 1.8*inch, 1.9*inch, 1.3*inch])
    t_a.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_ROW_ALT])
    ]))
    story.append(t_a)
    story.append(Paragraph("Table 6.2: Agent Grounded Benchmark Performance Across 50 Standardized Supply Chain Queries.", caption_style))

    # 6.3 Estimator & Trade-off Portfolio Impact
    story.append(Spacer(1, 6))
    story.append(Paragraph("6.3 Missing-Data Imputation & Strategic Decarbonization Portfolio Impact", h2_style))
    story.append(Paragraph(
        "<b>Missing-Data Imputation Evaluation:</b> Synthetic missingness experiments were conducted on verified ground-truth "
        "shipment records (<code>CARBON.SHIPMENTS_TRUTH</code>) at 10%, 30%, and 50% missing data rates. "
        "The multi-stage imputation engine (Haversine spatial routing + supplier load profiles + Random Forest regression) "
        "consistently outperformed simple column-mean imputation, achieving an average MAE error reduction of <b>42.8%</b> "
        "and maintaining an R<sup>2</sup> correlation &ge; 0.88 across all testing tiers.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Portfolio Decarbonization Impact:</b> When applied across the baseline shipment portfolio, "
        "the multi-objective TOPSIS trade-off engine identified that shifting the top 15% of high-emission Air freight shipments "
        "to expedited Rail and low-carbon Road alternatives yields an average <b>68.4% carbon reduction</b> per shifted shipment, "
        "accumulating over <b>142.5 metric tonnes of CO<sub>2</sub>e abatement</b> annually while generating a net freight cost savings "
        "of approximately <b>INR 1,280,000</b> due to the dramatic cost differential between air cargo (INR 45/t-km) and rail (INR 3.0/t-km).",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # SECTION 7: SECURITY, RBAC & SYSTEM GOVERNANCE
    # =========================================================================
    story.append(Paragraph("7.0 ENTERPRISE SECURITY, RBAC & SYSTEM GOVERNANCE", h1_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=2, spaceAfter=8))
    
    story.append(Paragraph(
        "The CarbonWise platform is built with an enterprise-grade defense-in-depth security model, "
        "ensuring strict data segregation, least-privilege database access, and tamper-resistant auditability.",
        body_style
    ))

    rbac_data = [
        [Paragraph("<b>Operating Role (RBAC)</b>", table_header_style), Paragraph("<b>Authorized Functional Scope</b>", table_header_style), Paragraph("<b>Permitted System Screens</b>", table_header_style), Paragraph("<b>Database Permissions</b>", table_header_style)],
        [
            Paragraph("<b>Logistics Planner</b>", table_cell_bold),
            Paragraph("Operational freight booking, route scenario simulation, modal shift analysis.", table_cell_style),
            Paragraph("Screens 1, 2, 4, 6, 10", table_cell_style),
            Paragraph("SELECT on SHIPMENTS, INSERT on SHIPMENTS, SELECT on ALTERNATIVES", table_cell_style)
        ],
        [
            Paragraph("<b>Sustainability Auditor</b>", table_cell_bold),
            Paragraph("ESG assurance, anomaly inspection, supplier scorecard audits, target tracking.", table_cell_style),
            Paragraph("Screens 1, 3, 7, 8, 11", table_cell_style),
            Paragraph("SELECT on all tables, UPDATE on ALERTS, EXPORT on ESG reports", table_cell_style)
        ],
        [
            Paragraph("<b>Platform Administrator</b>", table_cell_bold),
            Paragraph("ML model retraining, MLOps health monitoring, chat audit logs, database maintenance.", table_cell_style),
            Paragraph("Screens 5, 9, 11, 12", table_cell_style),
            Paragraph("FULL DDL/DML, EXECUTE retrain pipeline, INSERT/UPDATE on FORECASTS", table_cell_style)
        ]
    ]
    t_rbac = Table(rbac_data, colWidths=[1.6*inch, 2.3*inch, 1.5*inch, 1.8*inch])
    t_rbac.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_ROW_ALT])
    ]))
    story.append(t_rbac)
    story.append(Paragraph("Table 7.1: Enterprise Role-Based Access Control (RBAC) Entitlement Matrix.", caption_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Restricted App User Protocol:</b> In accordance with SAP security guidelines, applications do not connect using <code>DBADMIN</code>. The script <code>create_app_user.py</code> provisions a dedicated service principal (<code>CARBON_APP_USER</code>) restricted strictly to CRUD operations on the <code>CARBON</code> schema, eliminating any vulnerability of cross-schema escalation.", body_style))
    story.append(Paragraph("<b>Credential Isolation & Cloud Resiliency:</b> All database credentials, hostnames, and API secrets are isolated in environment variables managed via <code>.env</code>. When SAP HANA Cloud instances are stopped or undergoing scheduled maintenance, the platform's database abstraction layer (<code>src/db.py</code>) intercepts connection errors and activates the local SQLite fallback without process termination or data loss.", body_style))

    # =========================================================================
    # SECTION 8: CONCLUSION & PRODUCTION ROADMAP
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("8.0 CONCLUSION & FUTURE PRODUCTION ROADMAP", h1_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=2, spaceAfter=8))
    
    story.append(Paragraph(
        "<b>Conclusion:</b> CarbonWise represents a mature, mathematically grounded, and production-ready decision-support "
        "prototype that bridges the critical gap between enterprise ESG compliance and daily logistics operations. "
        "By synthesizing SAP HANA Cloud's high-performance data architecture, rigorous statistical machine learning, "
        "and zero-hallucination agentic intelligence, the platform demonstrates that SMEs can achieve measurable carbon reductions "
        "while simultaneously realizing freight cost efficiencies.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Future Production Roadmap:</b>",
        body_style
    ))
    story.append(Paragraph("1. <b>SAP Transportation Management (TM) Direct Integration:</b> Transitioning from batch ingestion to live event-driven OData API streaming directly from active SAP ERP and TM purchase orders.", bullet_style))
    story.append(Paragraph("2. <b>Dynamic Telematics & IoT Ingestion:</b> Integrating real-time GPS telematics, OBD-II vehicle tracking, and container temperature sensors for continuous, sub-kilometer dynamic fuel calculation.", bullet_style))
    story.append(Paragraph("3. <b>Multi-Modal Deep Learning Forecasters:</b> Incorporating Temporal Fusion Transformers (TFT) and graph neural networks to model international multi-leg intermodal transshipment hubs.", bullet_style))
    story.append(Paragraph("4. <b>Blockchain-Backed Scope 3 Verification:</b> Anchoring verified quarterly ESG disclosure hashes to a distributed sustainability ledger for automated third-party auditor assurance.", bullet_style))

    story.append(Spacer(1, 10))
    # Sign-off block
    signoff_data = [
        [Paragraph("<b>Technical Architecture Verified:</b>", table_cell_bold), Paragraph("Harsh (Member 2 - System Architect & ML Lead)", table_cell_style)],
        [Paragraph("<b>Data Management & Logistics Core:</b>", table_cell_bold), Paragraph("Dhanushree (Member 1 - Data & Database Lead)", table_cell_style)],
        [Paragraph("<b>Release Status:</b>", table_cell_bold), Paragraph("Verified Production Release 2.0 (November 2026)", table_cell_style)]
    ]
    signoff_table = Table(signoff_data, colWidths=[2.4*inch, 4.8*inch])
    signoff_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_ROW_ALT),
        ('BOX', (0,0), (-1,-1), 0.8, C_BORDER),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(signoff_table)

    # Build Document
    print(f"Compiling publication-quality PDF to: {output_filename} ...")
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated {output_filename}")


if __name__ == "__main__":
    target_pdf = "docs/CarbonWise_Technical_Report_and_User_Guide.pdf"
    build_pdf(target_pdf)
    build_pdf("docs/Project_Report_Carbon_Footprint_Tracker.pdf")
