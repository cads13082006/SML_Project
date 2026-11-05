"""
Export PRD Markdown to High-Quality PDF using Headless Chrome
============================================================
Converts docs/PRODUCT_REQUIREMENTS_AND_TECHNICAL_REPORT_PRD.md to HTML and then prints to PDF.
Output targets:
- D:\DBMS PROJECT air pollution\DELHI_AIR_QUALITY_CAPSTONE_PRD_TECHNICAL_REPORT.pdf
- D:\DBMS PROJECT air\DELHI_AIR_QUALITY_CAPSTONE_PRD_TECHNICAL_REPORT.pdf
- docs\DELHI_AIR_QUALITY_CAPSTONE_PRD_TECHNICAL_REPORT.pdf
"""

import os
import re
import html
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRD_MD_PATH = REPO_ROOT / "docs" / "PRODUCT_REQUIREMENTS_AND_TECHNICAL_REPORT_PRD.md"
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

def md_to_html(md_text: str) -> str:
    # 1. Math formulas conversions to clean HTML
    math_replacements = [
        (r'\$\\text\{PM\}_\{2\.5\}\$', 'PM<sub>2.5</sub>'),
        (r'\$\\text\{PM\}_\{10\}\$', 'PM<sub>10</sub>'),
        (r'\$\\text\{NO\}_2\$', 'NO<sub>2</sub>'),
        (r'\$\\text\{SO\}_2\$', 'SO<sub>2</sub>'),
        (r'\$\\text\{CO\}\$', 'CO'),
        (r'\$\\text\{O\}_3\$', 'O<sub>3</sub>'),
        (r'\$\\text\{AOD\}_\{550\}\$', 'AOD<sub>550</sub>'),
        (r'\$\\text\{PBLH\}\$', 'PBLH'),
        (r'\$\\text\{VI\}\$', 'VI'),
        (r'\$\\text\{MAE\}\$', 'MAE'),
        (r'\$\\text\{RMSE\}\$', 'RMSE'),
        (r'\$\\text\{TOA\}\$', 'TOA'),
        (r'\$\\pm 52\.9\$', '±52.9'),
        (r'\$\\pm 71\.8\$', '±71.8'),
        (r'\$\\tau = 0\.30\$', 'τ = 0.30'),
        (r'\$\\tau\$', 'τ'),
        (r'\$\\le t\$', '≤ t'),
        (r'\$\\mu\\text\{g/m\}\^3\$', 'µg/m³'),
        (r'\$1\\text\{ km\}\^2\$', '1 km²'),
        (r'\$1\\text\{ km\}\$', '1 km'),
        (r'\$1\,483\\text\{ km\}\^2\$', '1,483 km²'),
        (r'\$1\,897\\text\{ cells\}\$', '1,897 cells'),
        (r'\$3\,116\\text\{ cells\}\$', '3,116 cells'),
        (r'\$3\,079\\text\{ grid cells\}\$', '3,079 grid cells'),
        (r'\$3\,079\\text\{ cells\}\$', '3,079 cells'),
        (r'\$5\\text\{ km\}\$', '5 km'),
        (r'\$24\$-hour', '24-hour'),
        (r'\$7\$-day', '7-day'),
        (r'\$24\$', '24'),
        (r'\$7\$', '7'),
        (r'\$550\\text\{ nm\}\$', '550 nm'),
        (r'\$5\.5\\text\{ km\} \\times 3\.5\\text\{ km\}\$', '5.5 km × 3.5 km'),
        (r'\$5\.5 \\times 3\.5\\text\{ km\}\$', '5.5 × 3.5 km'),
        (r'\$\\text\{mol/m\}\^2\$', 'mol/m²'),
        (r'\$T_\{2m\}\$', 'T<sub>2m</sub>'),
        (r'\$U_\{10m\}, V_\{10m\}\$', 'U<sub>10m</sub>, V<sub>10m</sub>'),
        (r'\$P\(Y=k\\|x\)\$', 'P(Y=k|x)'),
        (r'\$P\(Y = k \\mid x\)\$', 'P(Y=k|x)'),
        (r'\$P\(Y = \\text\{Severe\} \\mid x\)\$', 'P(Y=Severe|x)'),
        (r'\$AQI_\{t\+1\}\$', 'AQI<sub>t+1</sub>'),
        (r'\$\\Delta \\text\{AQI\}\$', 'ΔAQI'),
        (r'\$\\Delta \\text\{PBLH\}\$', 'ΔPBLH'),
        (r'\$\\Delta \\text\{WindSpeed\}\$', 'ΔWindSpeed'),
        (r'\$\\Delta \\text\{VI\}\$', 'ΔVI'),
        (r'\$74\.23\\%\$', '74.23%'),
        (r'\$73\.47\\%\$', '73.47%'),
        (r'\$83\.70\\%\$', '83.70%'),
        (r'\$98\.81\\%\$', '98.81%'),
        (r'\$64\.59\\%\$', '64.59%'),
        (r'\$59\.34\\%\$', '59.34%'),
        (r'\$65\.47\\%\$', '65.47%'),
        (r'\$65\.33\\%\$', '65.33%'),
        (r'\$61\.20\\%\$', '61.20%'),
        (r'\$47\.16\\%\$', '47.16%'),
        (r'\$42\.89\\%\$', '42.89%'),
        (r'\$41\.20\\%\$', '41.20%'),
        (r'\$80\\%\$', '80%'),
        (r'\$90\\%\$', '90%'),
        (r'\$0\.6017\$', '0.6017'),
        (r'\$38\.91\$', '38.91'),
        (r'\$39\.94\$', '39.94'),
        (r'\$53\.23\$', '53.23'),
        (r'\$56\.39\$', '56.39'),
        (r'\$38\$', '38'),
        (r'\$37\$', '37'),
        (r'\$365\$', '365'),
        (r'\$12\,203\$', '12,203'),
        (r'\$1\,137\,340\$', '1,137,340'),
        (r'\$724/865\$', '724/865'),
        (r'\$250\$', '250'),
        (r'\$16\$', '16'),
        (r'\$4\$', '4'),
        (r'\$11:00\\text\{--\}14:00\$', '11:00–14:00'),
        (r'\$10:30\\text\{--\}13:30\$', '10:30–13:30'),
        (r'\$2\\text\{--\}3\$', '2–3'),
        (r'\$77\.2\^\\circ\\text\{E\}, 28\.6\^\\circ\\text\{N\}\$', '77.2°E, 28.6°N'),
        (r'\$\\sim 7\\%\$', '~7%'),
        (r'\$F_2\$-score', 'F<sub>2</sub>-score'),
        (r'\$\\text\{m\}^2/\\text\{s\}\$', 'm²/s'),
        (r'\$\\text\{m/s\}\$', 'm/s'),
        (r'\$\\text\{m\}\$', 'm'),
        (r'\^\\circ\\text\{C\}', '°C'),
        (r'\^\\circ', '°'),
    ]
    for pattern, repl in math_replacements:
        md_text = re.sub(pattern, repl, md_text)

    # General simple math cleanup $...$
    def clean_math(match):
        s = match.group(1)
        s = s.replace(r'\text{', '').replace('}', '')
        s = s.replace(r'\ge', '≥').replace(r'\le', '≤').replace(r'\times', '×').replace(r'\pm', '±')
        s = s.replace(r'\propto', '∝').replace(r'\int', '∫').replace(r'\_', '_')
        return s
    md_text = re.sub(r'\$([^$\n]+)\$', clean_math, md_text)

    # Replace display math $$...$$
    def clean_display_math(match):
        content = match.group(1).strip()
        content = html.escape(content)
        return f'<div class="math-block">{content}</div>'
    md_text = re.sub(r'\$\$([^$]+)\$\$', clean_display_math, md_text)

    lines = md_text.split("\n")
    html_lines = []
    in_code = False
    code_lang = ""
    code_buf = []
    in_table = False
    table_buf = []

    def flush_table(t_lines):
        if not t_lines:
            return ""
        out = ['<table class="report-table">']
        # header
        headers = [c.strip() for c in t_lines[0].strip('|').split('|')]
        out.append('  <thead>\n    <tr>')
        for h in headers:
            out.append(f'      <th>{h}</th>')
        out.append('    </tr>\n  </thead>')
        out.append('  <tbody>')
        for r_line in t_lines[2:]:
            cols = [c.strip() for c in r_line.strip('|').split('|')]
            out.append('    <tr>')
            for c in cols:
                out.append(f'      <td>{c}</td>')
            out.append('    </tr>')
        out.append('  </tbody>\n</table>')
        return "\n".join(out)

    def format_inline(text):
        # bold **text**
        text = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', text)
        # italic *text*
        text = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', text)
        # inline code `code`
        text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
        # links [text](url)
        text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', text)
        return text

    i = 0
    while i < len(lines):
        line = lines[i]

        # Code fence
        if line.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_lang = line.strip().replace("```", "").strip()
                code_buf = []
                i += 1
                continue
            else:
                in_code = False
                code_text = "\n".join(code_buf)
                if code_lang == "mermaid":
                    # Render styled diagram container
                    html_lines.append(f'<div class="diagram-container"><div class="diagram-title">System Architecture Flowchart</div><pre class="mermaid-diagram">{html.escape(code_text)}</pre></div>')
                else:
                    html_lines.append(f'<pre class="code-block"><code>{html.escape(code_text)}</code></pre>')
                i += 1
                continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        # Tables
        if line.strip().startswith("|") and line.strip().endswith("|"):
            if not in_table:
                in_table = True
                table_buf = [line]
            else:
                table_buf.append(line)
            i += 1
            continue
        elif in_table:
            in_table = False
            html_lines.append(flush_table(table_buf))
            table_buf = []

        # Headings
        if line.startswith("# "):
            title = format_inline(line[2:].strip())
            html_lines.append(f'<h1 class="main-title">{title}</h1>')
            i += 1
            continue
        elif line.startswith("## "):
            title = format_inline(line[3:].strip())
            # Add page break before major section headers
            p_break = ' page-break-before' if any(title.startswith(x) for x in ['1.', '2.', '3.', '6.', '7.', '8.', '10.']) else ''
            html_lines.append(f'<h2 class="section-title{p_break}">{title}</h2>')
            i += 1
            continue
        elif line.startswith("### "):
            title = format_inline(line[4:].strip())
            html_lines.append(f'<h3 class="subsection-title">{title}</h3>')
            i += 1
            continue
        elif line.startswith("#### "):
            title = format_inline(line[5:].strip())
            html_lines.append(f'<h4 class="minor-title">{title}</h4>')
            i += 1
            continue

        # Horizontal Rule
        if line.strip() in ["---", "***", "___"]:
            html_lines.append('<hr class="section-divider" />')
            i += 1
            continue

        # Blockquote
        if line.startswith("> "):
            bq_content = format_inline(line[2:].strip())
            html_lines.append(f'<div class="alert-box">{bq_content}</div>')
            i += 1
            continue

        # Unordered Lists
        if line.strip().startswith("* ") or line.strip().startswith("- "):
            indent = len(line) - len(line.lstrip())
            item_text = format_inline(line.strip()[2:])
            html_lines.append(f'<li style="margin-left: {max(0, indent*10)}px;">{item_text}</li>')
            i += 1
            continue

        # Ordered Lists
        m_ol = re.match(r'^\s*(\d+)\.\s+(.*)$', line)
        if m_ol:
            num = m_ol.group(1)
            item_text = format_inline(m_ol.group(2))
            html_lines.append(f'<div class="ol-item"><span class="ol-num">{num}.</span> <span class="ol-body">{item_text}</span></div>')
            i += 1
            continue

        # Plain text / Paragraphs
        stripped = line.strip()
        if stripped:
            html_lines.append(f'<p>{format_inline(stripped)}</p>')
        else:
            html_lines.append('')

        i += 1

    if in_table:
        html_lines.append(flush_table(table_buf))

    body_content = "\n".join(html_lines)
    return body_content


def build_full_html(body_html: str) -> str:
    css = """
    @page {
        size: A4;
        margin: 18mm 16mm 18mm 16mm;
        @bottom-right {
            content: "Page " counter(page);
            font-size: 8pt;
            font-family: 'Segoe UI', Arial, sans-serif;
            color: #64748B;
        }
        @bottom-left {
            content: "Delhi NCT STAML-AQI | Capstone Technical Report (2026)";
            font-size: 8pt;
            font-family: 'Segoe UI', Arial, sans-serif;
            color: #64748B;
        }
    }
    
    *, *:before, *:after {
        box-sizing: border-box;
    }

    body {
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
        font-size: 9.5pt;
        line-height: 1.55;
        color: #1E293B;
        background-color: #FFFFFF;
        margin: 0;
        padding: 0;
    }

    .main-title {
        font-size: 18pt;
        font-weight: 800;
        color: #0F172A;
        border-bottom: 3px solid #1E3A8A;
        padding-bottom: 8px;
        margin-top: 0;
        margin-bottom: 6px;
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }

    .section-title {
        font-size: 13pt;
        font-weight: 700;
        color: #1E3A8A;
        border-bottom: 1.5px solid #CBD5E1;
        padding-bottom: 4px;
        margin-top: 22px;
        margin-bottom: 10px;
    }

    .page-break-before {
        page-break-before: always;
        break-before: page;
    }

    .subsection-title {
        font-size: 11pt;
        font-weight: 700;
        color: #0F172A;
        margin-top: 14px;
        margin-bottom: 6px;
    }

    .minor-title {
        font-size: 10pt;
        font-weight: 600;
        color: #334155;
        margin-top: 10px;
        margin-bottom: 4px;
    }

    p {
        margin-top: 0;
        margin-bottom: 8px;
        text-align: justify;
    }

    strong {
        color: #0F172A;
        font-weight: 700;
    }

    code {
        font-family: 'Cascadia Code', 'Consolas', 'Courier New', monospace;
        font-size: 8.5pt;
        background-color: #F1F5F9;
        color: #0369A1;
        padding: 1px 4px;
        border-radius: 3px;
        border: 1px solid #E2E8F0;
    }

    .code-block {
        font-family: 'Cascadia Code', 'Consolas', 'Courier New', monospace;
        font-size: 8pt;
        background-color: #0F172A;
        color: #E2E8F0;
        padding: 10px 12px;
        border-radius: 6px;
        overflow-x: auto;
        margin: 10px 0;
        line-height: 1.4;
    }

    .diagram-container {
        background-color: #F8FAFC;
        border: 1.5px solid #CBD5E1;
        border-radius: 6px;
        padding: 12px;
        margin: 14px 0;
        page-break-inside: avoid;
    }

    .diagram-title {
        font-size: 9pt;
        font-weight: 700;
        color: #1E3A8A;
        text-transform: uppercase;
        margin-bottom: 8px;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 4px;
    }

    .mermaid-diagram {
        font-family: 'Cascadia Code', monospace;
        font-size: 7.5pt;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 10px;
        border-radius: 4px;
        color: #1E293B;
        line-height: 1.35;
        white-space: pre-wrap;
    }

    .math-block {
        background-color: #F8FAFC;
        border-left: 3px solid #0284C7;
        padding: 8px 12px;
        font-family: 'Cambria Math', 'Times New Roman', serif;
        font-size: 10pt;
        font-style: italic;
        margin: 10px 0;
        text-align: center;
        page-break-inside: avoid;
    }

    .alert-box {
        background-color: #F0FDF4;
        border-left: 4px solid #16A34A;
        padding: 8px 12px;
        margin: 10px 0;
        border-radius: 0 4px 4px 0;
        font-size: 9pt;
        color: #166534;
        page-break-inside: avoid;
    }

    .section-divider {
        border: none;
        border-top: 1px solid #E2E8F0;
        margin: 16px 0;
    }

    /* Table styling */
    .report-table {
        width: 100%;
        border-collapse: collapse;
        margin: 12px 0;
        font-size: 8pt;
        page-break-inside: avoid;
    }

    .report-table th {
        background-color: #1E293B;
        color: #FFFFFF;
        font-weight: 600;
        text-align: left;
        padding: 6px 8px;
        border: 1px solid #334155;
        font-size: 8pt;
    }

    .report-table td {
        padding: 5px 8px;
        border: 1px solid #CBD5E1;
        vertical-align: top;
    }

    .report-table tr:nth-child(even) td {
        background-color: #F8FAFC;
    }

    li {
        margin-bottom: 4px;
    }

    .ol-item {
        margin-bottom: 4px;
        display: flex;
    }

    .ol-num {
        font-weight: 700;
        color: #1E3A8A;
        width: 22px;
        flex-shrink: 0;
    }

    .ol-body {
        flex-grow: 1;
    }

    a {
        color: #0284C7;
        text-decoration: none;
    }

    .author-badge {
        display: inline-block;
        background: #EEF2FF;
        border: 1px solid #C7D2FE;
        color: #3730A3;
        font-weight: 600;
        font-size: 8pt;
        padding: 2px 8px;
        border-radius: 4px;
        margin-right: 6px;
    }
    """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Delhi STAML-AQI | Capstone PRD & Technical System Architecture</title>
    <style>
        {css}
    </style>
</head>
<body>
    {body_html}
</body>
</html>
"""


def main():
    print("Reading PRD markdown file...")
    md_content = PRD_MD_PATH.read_text(encoding="utf-8")
    
    print("Transforming Markdown into High-Quality Report HTML...")
    body_html = md_to_html(md_content)
    full_html = build_full_html(body_html)
    
    html_temp_path = REPO_ROOT / "docs" / "PRD_REPORT_TEMP.html"
    html_temp_path.write_text(full_html, encoding="utf-8")
    print(f"Generated HTML preview at: {html_temp_path}")
    
    # Target PDF paths
    target_paths = [
        Path(r"D:\DBMS PROJECT air pollution\DELHI_AIR_QUALITY_CAPSTONE_PRD_TECHNICAL_REPORT.pdf"),
        Path(r"D:\DBMS PROJECT air\DELHI_AIR_QUALITY_CAPSTONE_PRD_TECHNICAL_REPORT.pdf"),
        REPO_ROOT / "docs" / "DELHI_AIR_QUALITY_CAPSTONE_PRD_TECHNICAL_REPORT.pdf"
    ]
    
    primary_pdf = target_paths[2]
    
    # Select browser
    browser_exe = CHROME_PATH if CHROME_PATH.exists() else EDGE_PATH
    if not browser_exe.exists():
        raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found on system!")
        
    print(f"Invoking browser: {browser_exe} to compile PDF...")
    cmd = [
        str(browser_exe),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={str(primary_pdf)}",
        str(html_temp_path)
    ]
    
    res = subprocess.run(cmd, capture_output=True, text=True)
    if not primary_pdf.exists() or primary_pdf.stat().st_size == 0:
        print(f"Error compiling PDF: {res.stderr}")
        raise RuntimeError("PDF generation failed.")
        
    file_size_kb = primary_pdf.stat().st_size / 1024
    print(f"Successfully compiled primary PDF ({file_size_kb:.1f} KB): {primary_pdf}")
    
    # Copy to external locations requested by user
    for target in target_paths[:2]:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(primary_pdf, target)
            print(f"✓ Saved copy to: {target}")
        except Exception as e:
            print(f"Warning: Could not save to {target}: {e}")
            
    # Clean up temp html
    if html_temp_path.exists():
        html_temp_path.unlink()
        
    print("\n=======================================================")
    print("PRD PDF Generation & Export Complete!")
    print("=======================================================")

if __name__ == "__main__":
    main()
