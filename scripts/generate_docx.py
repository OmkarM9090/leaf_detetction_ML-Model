"""Generate rich, beginner-friendly LeafGuard_Pluto_Integration_Guide.docx and LeafGuard_Student_Lab_Manual.docx with visual diagrams."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DIAG_DIR = ROOT / "dist_diagrams"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _draw_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    title: str,
    subtitle: str,
    fill: tuple[int, int, int],
    border: tuple[int, int, int],
    title_color: tuple[int, int, int] = (20, 35, 25),
) -> None:
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle([x1, y1, x2, y2], radius=16, fill=fill, outline=border, width=3)
    f_title = _load_font(22, bold=True)
    f_sub = _load_font(17, bold=False)
    cx = (x1 + x2) // 2
    draw.text((cx, y1 + 26), title, font=f_title, fill=title_color, anchor="mm")
    draw.multiline_text((cx, y1 + 78), subtitle, font=f_sub, fill=(55, 65, 60), anchor="mm", align="center", spacing=5)


def _draw_arrow(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int] = (27, 77, 46)) -> None:
    draw.line([(x1, y1), (x2, y2)], fill=color, width=4)
    if abs(x2 - x1) >= abs(y2 - y1):
        dir_x = 1 if x2 > x1 else -1
        draw.polygon([(x2, y2), (x2 - 14 * dir_x, y2 - 8), (x2 - 14 * dir_x, y2 + 8)], fill=color)
    else:
        dir_y = 1 if y2 > y1 else -1
        draw.polygon([(x2, y2), (x2 - 8, y2 - 14 * dir_y), (x2 + 8, y2 - 14 * dir_y)], fill=color)


def generate_diagrams() -> tuple[Path, Path]:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    # Diagram 1: GitHub to Live Pluto Drone Workflow
    im1 = Image.new("RGB", (1500, 420), (252, 253, 252))
    d1 = ImageDraw.Draw(im1)
    d1.text((750, 34), "From GitHub Download to Live Pluto Drone Classroom Demo", font=_load_font(26, bold=True), fill=(27, 77, 46), anchor="mm")
    boxes1 = [
        ((30, 90, 340, 240), "1. Get Code (GitHub)", "Clone repo or extract\nclient delivery ZIP", (236, 245, 239), (27, 77, 46)),
        ((395, 90, 715, 240), "2. Install Tools", "Python 3.12+ & FFmpeg\npip install -r reqs + plutocam", (236, 245, 239), (27, 77, 46)),
        ((770, 90, 1090, 240), "3. Offline Smoke Test", "Run image_demo.py &\nwebcam_demo.py first", (240, 246, 255), (45, 95, 165)),
        ((1145, 90, 1470, 240), "4. Connect Pluto Wi-Fi", "Power drone (props off)\nJoin Pluto camera Wi-Fi", (255, 247, 235), (175, 105, 20)),
    ]
    for coords, t, s, fl, br in boxes1:
        _draw_box(d1, coords, t, s, fl, br)
    _draw_arrow(d1, 340, 165, 395, 165)
    _draw_arrow(d1, 715, 165, 770, 165)
    _draw_arrow(d1, 1090, 165, 1145, 165)
    _draw_box(
        d1,
        (260, 285, 1240, 395),
        "5. Run Classroom Live Demo: python examples/pluto_demo.py --width 1280 --height 720 --detect",
        "Shows live camera video + Leaf/Non-Leaf + Healthy/Unhealthy + Disease Name + Confidence + [C] Capture / [Q] Quit",
        (232, 245, 236),
        (27, 77, 46),
    )
    _draw_arrow(d1, 1307, 240, 1240, 330)
    p1 = DIAG_DIR / "github_to_pluto_flow.png"
    im1.save(p1)

    # Diagram 2: LeafGuard AI Decision Pipeline
    im2 = Image.new("RGB", (1500, 440), (252, 253, 252))
    d2 = ImageDraw.Draw(im2)
    d2.text((750, 34), "How LeafGuard AI Thinks (Camera Frame to Safe Diagnosis)", font=_load_font(26, bold=True), fill=(27, 77, 46), anchor="mm")
    _draw_box(d2, (30, 95, 330, 245), "Camera Frame", "Pluto / Webcam / Photo\nBGR24 -> RGB 224x224", (240, 246, 255), (45, 95, 165))
    _draw_box(d2, (385, 95, 715, 245), "Optional Detector", "SSDLite320-MobileNetV3\nFinds leaf boxes (AP50 88%)", (243, 243, 248), (95, 95, 125))
    _draw_box(d2, (770, 95, 1110, 245), "1. Leaf Gate", "EfficientNet-B0 Head 1\nRejects phones, hands, soil", (236, 245, 239), (27, 77, 46))
    _draw_box(d2, (1165, 95, 1470, 245), "2. Health Triage", "HEALTHY vs UNHEALTHY\n93.1% field triage accuracy", (236, 245, 239), (27, 77, 46))
    _draw_arrow(d2, 330, 170, 385, 170)
    _draw_arrow(d2, 715, 170, 770, 170)
    _draw_arrow(d2, 1110, 170, 1165, 170)
    _draw_box(
        d2,
        (200, 290, 1300, 410),
        "3. 38-Class Disease Screening + Out-of-Distribution (OOD) Safety Gate",
        "Temperature Scaling (T=1.0304) + Margin (>=0.075) + Prototype Distance (<=0.41)\n"
        "Confident match -> Crop + Disease + ICAR Guidance  |  Unknown/Ambiguous -> UNSUPPORTED / UNCERTAIN (never guesses)",
        (255, 247, 235),
        (175, 105, 20),
    )
    _draw_arrow(d2, 1317, 245, 1250, 290)
    p2 = DIAG_DIR / "leafguard_ai_pipeline.png"
    im2.save(p2)
    return p1, p2


def _add_page_number_footer(doc: Document, footer_text: str) -> None:
    sec = doc.sections[0]
    p = sec.footer.paragraphs[0]
    p.alignment = 2
    r1 = p.add_run(f"{footer_text}  |  Page ")
    r1.font.size = Pt(9)
    r1.font.color.rgb = RGBColor(100, 110, 105)
    fld1 = OxmlElement("w:fldSimple")
    fld1.set(qn("w:instr"), "PAGE")
    p._p.append(fld1)


def _style_doc(doc: Document) -> None:
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for lvl, sz in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
        st = doc.styles[lvl]
        st.font.name = "Calibri"
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = RGBColor(27, 77, 46)


def _add_callout(doc: Document, title: str, body: str, bg_hex: str = "EEF5F0") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    cell = tbl.cell(0, 0)
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_hex}"/>'))
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    r_t = p.add_run(f"{title}\n")
    r_t.bold = True
    r_t.font.size = Pt(11)
    r_t.font.color.rgb = RGBColor(27, 77, 46)
    r_b = p.add_run(body.strip())
    r_b.font.size = Pt(10.5)
    doc.add_paragraph("")


def _add_code_block(doc: Document, code: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    cell = tbl.cell(0, 0)
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F3F5F4"/>'))
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run(code.strip())
    run.font.name = "Consolas"
    run.font.size = Pt(9.5)
    doc.add_paragraph("")


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="1B4D2E"/>'))
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(255, 255, 255)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            r = tbl.cell(i, j).paragraphs[0].add_run(val)
            r.font.size = Pt(9.5)
    doc.add_paragraph("")


def build_integration_guide(diag_flow: Path, diag_pipe: Path) -> Path:
    doc = Document()
    _style_doc(doc)
    _add_page_number_footer(doc, "LeafGuard AI — Pluto Camera Integration Guide")

    t = doc.add_heading("LeafGuard AI — Official Drona Aviation Pluto Camera Integration Guide", 0)
    t.runs[0].font.color.rgb = RGBColor(27, 77, 46)
    doc.add_paragraph(
        "Developer & Integrator: Omkar Mahadik | GitHub: https://github.com/OmkarM9090/leaf_detetction_ML-Model\n"
        "Client Target: Drona Aviation Pluto X & Pluto 1.2 Classroom Drone Camera Demonstration\n"
        "Official Camera Reference: DronaAviation/PROJECTS_WITH_PYTHON (commit 5461bb36) & plutocam 0.5.0 (Apache-2.0)\n"
        "Hardware Status: HARDWARE_VERIFICATION_PENDING (software & simulated streams verified; awaiting live Pluto hardware)"
    )

    _add_callout(
        doc,
        "Quick Start (5-Minute Setup Summary)",
        "1. Install Python 3.12+ and FFmpeg (ensure `ffmpeg -version` works in terminal).\n"
        "2. Download project from GitHub or extract `leafguard-pluto-client-delivery.zip`.\n"
        "3. Run: python -m venv .venv && .\\.venv\\Scripts\\Activate.ps1 && pip install -r requirements-client.txt && pip install plutocam\n"
        "4. Test offline photo first: python examples/image_demo.py --image examples/sample_inputs/sample_leaf_synthetic.png --detect\n"
        "5. Connect laptop Wi-Fi to Pluto drone (props disarmed on table) and run: python examples/pluto_demo.py --width 1280 --height 720 --detect",
    )

    doc.add_heading("1. Executive Overview & Non-Technical Summary", level=1)
    doc.add_paragraph(
        "LeafGuard AI helps students and engineers inspect plant leaves using a laptop webcam, saved photos/videos, or a Drona Aviation Pluto drone camera. "
        "Instead of needing internet access or a web server, everything runs offline on a regular laptop in Python. "
        "When the camera sees an object, LeafGuard AI answers three practical questions step by step:\n"
        "1) Is this actually a plant leaf, or a non-leaf object (like a phone, hand, or table)?\n"
        "2) If it is a leaf, does it look Healthy or Unhealthy/Stressed?\n"
        "3) If it matches one of 38 known crop-disease profiles across 14 crops, what is the likely crop, disease, and ICAR/APEDA prevention guidance?"
    )

    doc.add_heading("2. Architecture & Data-Flow Diagrams", level=1)
    doc.add_picture(str(diag_flow), width=Inches(6.6))
    doc.add_paragraph("Figure 1: End-to-end setup workflow from GitHub/ZIP download to live Pluto drone classroom demonstration.")
    doc.add_picture(str(diag_pipe), width=Inches(6.6))
    doc.add_paragraph("Figure 2: Internal AI decision pipeline with Leaf Gate, Healthy/Unhealthy triage, and Out-of-Distribution safety check.")

    doc.add_heading("3. Datasets Used, Cleaning & Licenses", level=1)
    doc.add_paragraph(
        "To ensure real-world reliability (not just lab photos), LeafGuard v3.0.0 combines controlled studio images, real outdoor field images, unseen-crop Rice leaves, and non-leaf negatives. "
        "Every image passes corruption checks, exact SHA-256 deduplication, perceptual dHash near-duplicate clustering (Union-Find), and group-based splitting so no similar photo leaks across training and testing."
    )
    _add_table(
        doc,
        ["Dataset", "Role in LeafGuard v3.0.0", "Sample Counts", "License / Commercial Rights"],
        [
            ["PlantVillage (Color)", "38 supported crop-condition classes (studio)", "7,826 train / 1,124 val / 1,119 cal / 1,113 test", "CC0 / Public Domain"],
            ["PlantDoc (Classification)", "Real-world cluttered field leaves", "1,609 train / 344 val / 348 cal / 220 test_field", "CC BY 4.0 (permissive w/ attribution)"],
            ["PlantDoc-Object-Detection", "1-class leaf bounding boxes (SSDLite320)", "2,342 train imgs (8,469 boxes) / 236 test (452 boxes)", "CC BY 4.0 (permissive w/ attribution)"],
            ["AgML Rice Leaf Disease 2", "Unseen-crop OOD validation & test", "81 cal_ood / 81 test_ood (162 total)", "CC BY 4.0 (permissive w/ attribution)"],
            ["COCO val2017 Negatives", "Non-leaf objects (phones, people, soil, tools)", "731 train / 97 val / 96 cal / 95 test", "Annotations CC BY 4.0 (weights only)"],
        ],
    )

    doc.add_heading("4. Model Architectures, Algorithms & Candidate Benchmark", level=1)
    doc.add_paragraph(
        "• Classifier Algorithm (EfficientNet-B0 Dual-Head, BSD-3-Clause): Uses pretrained ImageNet features (1,280 dimensions) with two specialized heads: "
        "(1) Binary Leaf Verification Head (BCE loss) and (2) 38-Class Disease Classification Head (class-weighted Cross-Entropy loss). "
        "Trained remotely on Google Colab Tesla T4 GPU with 3.5x PlantDoc field oversampling, mixed precision (AMP), cosine learning-rate scheduling, and early stopping.\n"
        "• Calibration & OOD Algorithm: Post-training calibration on mixed studio+field data fits Temperature Scaling (T=1.0304), Confidence Threshold (0.50), Top-2 Margin Threshold (0.075), "
        "Cosine Prototype Distance Gate (max_ood_distance=0.41 across 38 L2-normalized class prototypes), and 2-level Health Triage Threshold (0.65).\n"
        "• Optional Leaf Localization Algorithm (SSDLite320-MobileNetV3-Large, BSD-3-Clause): Single-shot object detector fine-tuned for 1 class ('leaf') to draw real bounding boxes when `--detect` is passed."
    )
    _add_table(
        doc,
        ["Candidate Model Evaluated", "Field Sel Macro F1", "Field End-to-End Acc", "Model Size", "Selection Outcome"],
        [
            ["EfficientNet-B0 (v3.0.0 — Selected)", "64.89% (76.04% sel acc)", "33.18% (93.10% health triage)", "17.01 MB PT / 16.55 MB ONNX", "PROMOTED (best real-world field + OOD)"],
            ["MobileNetV3-Small (v2.0.0 Baseline)", "52.20%", "28.83%", "4.61 MB PT", "Preserved as rollback baseline"],
            ["MobileNetV3-Large (Field-FT)", "56.83%", "N/A (28.96% cov)", "13.10 MB", "Not selected (lower field F1)"],
            ["Plantulus-Doctor (TFLite MIT)", "38.42% (31/38 overlap)", "37.77% raw acc", "11.90 MB", "Not selected (drops sharply on field)"],
            ["Plant-Disease-DINOv2-Small", "30.06%", "38.91%", "88.40 MB", "Not selected (overfits lab backgrounds)"],
        ],
    )

    doc.add_heading("5. Actual Measured Evaluation Results (v3.0.0)", level=1)
    _add_table(
        doc,
        ["Evaluation Dataset", "Leaf Recall / Non-Leaf Spec", "Disease Macro F1 / Acc", "Health Triage / OOD / mAP"],
        [
            ["Controlled Holdout (n=1,208)", "Leaf 100.00% | Non-leaf 98.95% | Hard-neg 100%", "Sel Macro F1 94.49% | Sel Acc 94.65% (cov 94.07%)", "Health triage 99.18% (cov 98.29%) | ECE 0.0406"],
            ["Field Holdout PlantDoc (n=220)", "Leaf Recall 99.09%", "Sel Macro F1 64.89% | Sel Acc 76.04% (cov 43.64%)", "Health triage 93.10% (cov 92.27%)"],
            ["Unseen Rice OOD (n=81)", "Leaf Recall 91.36%", "OOD False Disease Accept: 4.94%", "OOD Rejection Rate: 95.06%"],
            ["Leaf Box Detector (n=236 / 452)", "AP@0.5: 87.95%", "Precision@0.35: 80.22%", "Recall@0.35: 82.52%"],
        ],
    )

    doc.add_heading("6. Supported 14 Crops (38 Classes) & Formats (.pt, .onnx, .pkl)", level=1)
    doc.add_paragraph(
        "Supported Crops: Apple (4), Blueberry (1), Cherry (2), Corn/Maize (4), Grape (4), Orange (1), Peach (2), Bell Pepper (2), Potato (3), Raspberry (1), Soybean (1), Squash (1), Strawberry (2), Tomato (10).\n"
        "• .pt (leafguard_effb0.pt, 17.01 MB): Default PyTorch weights_only=True format — safest and works on Python 3.12–3.15.\n"
        "• .onnx (leafguard_effb0.onnx, 16.55 MB): Fastest CPU format (23.10 ms p50, 2.2x speedup on Linux/Python 3.12; max_abs_diff <= 6.20e-06).\n"
        "• .pkl (leafguard_effb0_state.pkl, 16.93 MB): Safe pure-NumPy-dictionary pickle (0.0 parity diff vs .pt). Never load untrusted .pkl files; requires explicit allow_trusted_pkl=True."
    )

    doc.add_heading("7. Step-by-Step: From GitHub to Live Pluto Drone Demo", level=1)
    _add_code_block(
        doc,
        "# Step 1: Clone from GitHub (or extract leafguard-pluto-client-delivery.zip)\n"
        "git clone https://github.com/OmkarM9090/leaf_detetction_ML-Model.git\n"
        "cd leaf_detetction_ML-Model\n\n"
        "# Step 2: Install FFmpeg (Windows) and verify PATH\n"
        "winget install Gyan.FFmpeg\n"
        "ffmpeg -version\n\n"
        "# Step 3: Create virtual environment & install runtime packages\n"
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "pip install -r requirements-client.txt\n"
        "pip install plutocam\n\n"
        "# Step 4: Verify offline image demo BEFORE connecting drone\n"
        "python examples/image_demo.py --image examples/sample_inputs/sample_leaf_synthetic.png --detect\n\n"
        "# Step 5: Connect PC Wi-Fi to Pluto drone camera (props disarmed on table) & test official stream\n"
        "plutocam stream start --out-file - | ffplay -i -fflags nobuffer -flags low_delay -probesize 32 -sync ext -\n\n"
        "# Step 6: Run LeafGuard AI Live Pluto Demo (Q/ESC = Quit, C = Save Capture)\n"
        "python examples/pluto_demo.py --width 1280 --height 720 --interval 0.5 --detect",
    )

    doc.add_heading("8. Python SDK Integration & Performance on Laptop CPU", level=1)
    _add_code_block(
        doc,
        "from leafguard_sdk import LeafGuardClient, PlutoCamFrameSource\n\n"
        "client = LeafGuardClient(enable_detector=True)  # Loads models once (~578 ms, ~668 MB RAM)\n"
        "with PlutoCamFrameSource(width=1280, height=720, sample_fps=8.0) as cam:\n"
        "    for pkt in cam.frames():\n"
        "        pred = client.predict_image(pkt.rgb_image)\n"
        "        print(pred.status, pred.health_status, pred.crop, pred.disease, pred.inference_ms)",
    )
    doc.add_paragraph(
        "Measured Windows CPU Performance (HP Victus, 8 GB RAM, Python 3.15.0): "
        "Classifier-only warmed p50 = 28.32 ms (p95 = 30.14 ms, 35.3 FPS max); "
        "Detector + Classifier warmed p50 = 56.92 ms (p95 = 67.12 ms, 16.0 FPS max); Peak RSS = 705.6 MB."
    )

    doc.add_heading("9. Security, Troubleshooting, Limitations & Acceptance", level=1)
    doc.add_paragraph(
        "• Reliability & Security: `shell=False` subprocess execution, background stderr draining (prevents pipe deadlocks), bounded `maxlen=1` latest-frame queue, SHA-256 manifest verification, and zero flight-control commands.\n"
        "• Limitations: Visual screening only (not a lab diagnosis); covers 38 classes across 14 crops; featureless solid green squares can score high on Leaf Gate though OOD still flags them UNSUPPORTED.\n"
        "• Hardware Acceptance & Rollback: Complete `docs/HARDWARE_ACCEPTANCE_CHECKLIST.md` on a stationary disarmed drone. See `docs/ROLLBACK.md` to revert to v2.0.0 (`leafguard_mv3small.pt`) if ever needed.\n"
        "• References: DronaAviation/PROJECTS_WITH_PYTHON, PyPI plutocam 0.5.0, PlantVillage, PlantDoc, AgML Rice, ICAR KVK & APEDA IPM."
    )

    out = DOCS / "LeafGuard_Pluto_Integration_Guide.docx"
    doc.save(out)
    return out


def build_student_manual(diag_flow: Path, diag_pipe: Path) -> Path:
    doc = Document()
    _style_doc(doc)
    _add_page_number_footer(doc, "LeafGuard AI — Student Lab Manual")

    t = doc.add_heading("LeafGuard AI — Drone Computer Vision Student Lab Manual", 0)
    t.runs[0].font.color.rgb = RGBColor(27, 77, 46)
    doc.add_paragraph(
        "Author: Omkar Mahadik | Platform: Drona Aviation Pluto Drone Camera + LeafGuard AI\n"
        "Audience: College Students & Beginners (No Prior AI Experience Required)\n"
        "Note: Physical Pluto drone testing is marked HARDWARE_VERIFICATION_PENDING; you can run all labs with sample photos, webcam, or recorded video too!"
    )

    _add_callout(
        doc,
        "Quick Start for Students",
        "1. Open PowerShell in the project folder and activate `.venv`: .\\.venv\\Scripts\\Activate.ps1\n"
        "2. Run your first AI leaf check: python examples/image_demo.py --image examples/sample_inputs/sample_leaf_synthetic.png --detect\n"
        "3. Try your laptop webcam: python examples/webcam_demo.py --camera 0 --detect\n"
        "4. With Pluto drone Wi-Fi connected: python examples/pluto_demo.py --width 1280 --height 720 --detect",
    )

    doc.add_heading("1. Plain-English Glossary (Key Terms Made Simple)", level=1)
    _add_table(
        doc,
        ["Term", "Simple Meaning for Beginners"],
        [
            ["Artificial Intelligence (AI) & ML", "Teaching a computer to recognize patterns from examples instead of writing manual if/else rules."],
            ["Computer Vision", "AI that looks at digital photos or video frames (grids of Red, Green, Blue pixel numbers)."],
            ["Dataset & Labels", "A collection of photos (`Dataset`) where each photo has the right answer attached (`Label`, e.g., Tomato Early Blight)."],
            ["Training vs Inference", "Training = studying thousands of examples to learn; Inference = taking the exam on a brand-new photo in ~28 ms."],
            ["Transfer Learning", "Starting from a brain that already knows shapes/edges (ImageNet) and teaching it plant leaves — faster and more accurate."],
            ["Epoch, Batch Size, LR, Loss", "Epoch = 1 full pass over training photos; Batch Size = photos studied together (32); LR = step size; Loss = mistake score we shrink."],
            ["Out-of-Distribution (OOD)", "A plant or object the model never studied (e.g., Rice leaf or a mobile phone). A safe model says 'Unsupported' instead of guessing."],
        ],
    )

    doc.add_heading("2. How LeafGuard AI & the Pluto Camera Work Together", level=1)
    doc.add_picture(str(diag_pipe), width=Inches(6.5))
    doc.add_paragraph(
        "1. Pluto Drone Camera sends live video over Wi-Fi using the `plutocam` tool.\n"
        "2. FFmpeg converts that compressed video into raw BGR24 pixel bytes (Blue, Green, Red).\n"
        "3. OpenCV & Python convert BGR to RGB, resize to 224x224, and normalize colors.\n"
        "4. SSDLite320 (optional `--detect`) draws green boxes around leaves.\n"
        "5. EfficientNet-B0 checks: Is it a leaf? -> Is it Healthy or Unhealthy? -> Does it match 38 supported diseases?"
    )

    doc.add_heading("3. Which Datasets & Models Are Inside?", level=1)
    doc.add_paragraph(
        "LeafGuard AI learned from clean lab photos (PlantVillage), real outdoor farm photos (PlantDoc + PlantDoc-Object-Detection), "
        "unseen Rice leaves (AgML Rice for safety testing), and everyday non-leaf objects (COCO phones, hands, tools)."
    )
    _add_table(
        doc,
        ["Metric", "What It Means Simply", "LeafGuard v3.0.0 Measured Score"],
        [
            ["Accuracy", "Out of 100 predictions, how many were right?", "94.65% on lab leaves | 93.10% Healthy/Unhealthy on real field leaves"],
            ["Precision", "When AI says 'Leaf' or 'Disease X', how often is it right?", "80.22% box precision | 76.04% field selective disease accuracy"],
            ["Recall", "Out of all real leaves present, how many did AI catch?", "99.09% field leaf recall | 100.00% lab leaf recall"],
            ["Macro F1", "Balanced score across all rare and common diseases", "64.89% on real field leaves (up from 52.20% in v2)"],
            ["OOD Rejection", "How often AI refuses an unseen plant (Rice) safely", "95.06% rejected as Unsupported (never forces wrong Tomato label)"],
        ],
    )

    doc.add_heading("4. Complete Setup: From GitHub to Pluto Drone", level=1)
    doc.add_picture(str(diag_flow), width=Inches(6.5))
    _add_code_block(
        doc,
        "# 1. Download code from GitHub\n"
        "git clone https://github.com/OmkarM9090/leaf_detetction_ML-Model.git\n"
        "cd leaf_detetction_ML-Model\n\n"
        "# 2. Install FFmpeg (Windows) & check it works\n"
        "winget install Gyan.FFmpeg\n"
        "ffmpeg -version\n\n"
        "# 3. Setup Python environment & install libraries\n"
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "pip install -r requirements-client.txt\n"
        "pip install plutocam",
    )

    doc.add_heading("5. Step-by-Step Practical Exercises", level=1)
    _add_code_block(
        doc,
        "# Lab 1: Test a single photo (no drone needed)\n"
        "python examples/image_demo.py --image examples/sample_inputs/sample_leaf_synthetic.png --detect\n"
        "python examples/image_demo.py --image examples/sample_inputs/sample_non_leaf_geometric.png\n\n"
        "# Lab 2: Live Laptop Webcam (press C to save photo+JSON, Q or ESC to quit)\n"
        "python examples/webcam_demo.py --camera 0 --interval 0.5 --detect\n\n"
        "# Lab 3: Recorded Video Replay\n"
        "python examples/video_demo.py --video your_leaf_video.mp4 --fps 3.0 --show --detect\n\n"
        "# Lab 4: Live Pluto Drone Camera (connect PC to Pluto Wi-Fi first, props disarmed)\n"
        "python examples/pluto_demo.py --width 1280 --height 720 --interval 0.5 --detect",
    )

    doc.add_heading("6. Explained Python Code (Write Your Own Script in 5 Lines)", level=1)
    _add_code_block(
        doc,
        "from leafguard_sdk import LeafGuardClient\n\n"
        "client = LeafGuardClient(enable_detector=True)  # Loads EfficientNet-B0 + SSDLite320 once\n"
        "res = client.predict_image('leaf.jpg')          # Automatically resizes, normalizes, and checks OOD\n"
        "print(res.status, res.health_status, res.crop, res.disease, res.disease_score)",
    )

    doc.add_heading("7. How to Read Outputs, Common Mistakes & Experiments", level=1)
    _add_table(
        doc,
        ["Screen Output", "What It Means", "What You Should Do"],
        [
            ["NON_LEAF", "No real leaf detected (phone, hand, desk)", "Point camera at a plant leaf."],
            ["LEAF_DETECTED + HEALTHY + SUPPORTED", "Leaf matches a healthy supported crop", "Record observation; no disease treatment needed."],
            ["LEAF_DETECTED + UNHEALTHY + SUPPORTED", "Leaf shows symptoms matching a supported disease", "Read ICAR/APEDA guidance; confirm with an agronomist."],
            ["UNSUPPORTED / UNCERTAIN", "Unseen crop (e.g. Rice) or blurry/dark photo", "Move closer in good light; do NOT guess disease."],
        ],
    )
    doc.add_paragraph(
        "Common Mistakes: (1) Forgetting to add FFmpeg to PATH; (2) Trying `pluto_demo.py` before joining the Pluto Wi-Fi hotspot; "
        "(3) Holding the leaf too far away or in heavy shadow.\n"
        "Student Experiments: Compare predictions on a real leaf vs a phone screen; test dim vs bright lighting; press 'C' to inspect the saved JSON file.\n"
        "Responsible Agricultural AI: LeafGuard AI is an educational screening aid — never spray pesticides based solely on an automated camera score; consult local KVK experts."
    )

    out = DOCS / "LeafGuard_Student_Lab_Manual.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    d1, d2 = generate_diagrams()
    p1 = build_integration_guide(d1, d2)
    p2 = build_student_manual(d1, d2)
    print(f"Diagrams: {d1.name}, {d2.name}")
    print(f"Generated: {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2} ({p2.stat().st_size} bytes)")
