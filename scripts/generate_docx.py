"""Generate LeafGuard_Pluto_Integration_Guide.docx and LeafGuard_Student_Lab_Manual.docx."""

from __future__ import annotations

from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def _add_page_number_footer(doc: Document, footer_text: str) -> None:
    sec = doc.sections[0]
    p = sec.footer.paragraphs[0]
    p.alignment = 2  # right
    r1 = p.add_run(f"{footer_text}  |  Page ")
    r1.font.size = Pt(9)
    r1.font.color.rgb = RGBColor(100, 110, 105)
    fld1 = OxmlElement("w:fldSimple")
    fld1.set(qn("w:instr"), "PAGE")
    p._p.append(fld1)


def _style_doc(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    for lvl, sz in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
        st = doc.styles[lvl]
        st.font.name = "Calibri"
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = RGBColor(27, 77, 46)


def _add_code_block(doc: Document, code: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    cell = tbl.cell(0, 0)
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F3F5F4"/>')
    cell._tc.get_or_add_tcPr().append(shading)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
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


def build_integration_guide() -> Path:
    doc = Document()
    _style_doc(doc)
    _add_page_number_footer(doc, "LeafGuard AI — Pluto Camera Integration Guide")

    t = doc.add_heading("LeafGuard AI — Official Drona Aviation Pluto Camera Integration Guide", 0)
    t.runs[0].font.color.rgb = RGBColor(27, 77, 46)
    doc.add_paragraph(
        "Developer: Omkar Mahadik | Repository: OmkarM9090/leaf_detetction_ML-Model (branch: production-upgrade)\n"
        "Upstream Reference: DronaAviation/PROJECTS_WITH_PYTHON (commit 5461bb36691d5abf6a5239e990c5cf8ca60d4e33) & plutocam 0.5.0\n"
        "Hardware Verification Status: HARDWARE_VERIFICATION_PENDING (verified via simulated streams & recorded video; awaiting live drone hardware)"
    )

    doc.add_heading("1. Executive Overview", level=1)
    doc.add_paragraph(
        "LeafGuard AI is a standalone agricultural computer-vision package and classroom demonstration suite designed "
        "to integrate with Drona Aviation Pluto X and Pluto 1.2 Wi-Fi cameras. It runs completely offline in Python "
        "without FastAPI, React, or cloud GPUs, providing leaf verification, Healthy/Unhealthy triage, 38-class "
        "crop-disease screening, and optional SSDLite320 leaf bounding-box localization."
    )

    doc.add_heading("2. Client Requirements & Safety Boundary", level=1)
    for b in [
        "Standalone Python execution for college classroom demonstrations (no web server mandatory).",
        "Compatible with official `plutocam stream start --out-file - | ffmpeg` raw BGR24 pipeline.",
        "Zero drone flight-control, arm/disarm, navigation, or spraying logic.",
        "Explicit uncertainty & OOD rejection instead of forcing unsupported disease names.",
    ]:
        doc.add_paragraph(b, style="List Bullet")

    doc.add_heading("3. Architecture & Streaming Workflow", level=1)
    _add_code_block(
        doc,
        "[Pluto Camera Wi-Fi] -> plutocam stream start --out-file -\n"
        "   -> ffmpeg -i - -vf scale=W:H -f rawvideo -pix_fmt bgr24 -\n"
        "   -> PlutoCamFrameSource (exact W*H*3 reads, stderr drain, latest-frame deque)\n"
        "   -> LeafGuardClient (Optional SSDLite320 boxes + EfficientNet-B0 dual-head + ICAR/APEDA KB)\n"
        "   -> OpenCV Classroom HUD (examples/pluto_demo.py)",
    )

    doc.add_heading("4. Hardware & Software Prerequisites", level=1)
    _add_table(
        doc,
        ["Component", "Requirement", "Notes"],
        [
            ["OS", "Windows 10/11 (primary) or Ubuntu Linux", "Tested on Windows; ONNX benchmarked on Linux x86_64"],
            ["Python", "Python 3.12 (recommended) or 3.13–3.15", "PyTorch .pt/.pkl works on 3.12–3.15; ONNXRuntime best on 3.12"],
            ["FFmpeg", "FFmpeg binary on System PATH", "Verify with `ffmpeg -version`"],
            ["Camera CLI", "plutocam >= 0.5.0 (Apache-2.0)", "Install via `pip install plutocam`"],
            ["Drone", "Pluto X / Pluto 1.2 Wi-Fi Camera", "720p/1080p, ~18 FPS live stream, >=3.4V supply"],
        ],
    )

    doc.add_heading("5. Dependency Installation", level=1)
    _add_code_block(
        doc,
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "pip install -r requirements-client.txt\n"
        "pip install plutocam",
    )

    doc.add_heading("6. Model Architecture & Supported Formats", level=1)
    _add_table(
        doc,
        ["Artifact", "Format", "Size", "Usage & Parity"],
        [
            ["artifacts/leafguard_effb0.pt", "PyTorch weights_only", "17.01 MB", "Default Python SDK runtime (SHA-256 verified)"],
            ["artifacts/leafguard_effb0.onnx", "ONNX opset 18", "16.55 MB", "Fastest CPU runtime (23.10 ms p50, 2.2x speedup)"],
            ["artifacts/leafguard_effb0_state.pkl", "Pure NumPy-dict .pkl", "16.93 MB", "Client .pkl compatibility (0.0 parity diff, opt-in)"],
            ["artifacts/leafguard_ssdlite_leaf.pt", "PyTorch weights_only", "8.69 MB", "Optional 1-class leaf detector (AP@0.5 = 87.95%)"],
            ["artifacts/leafguard_mv3small.pt", "PyTorch weights_only", "4.61 MB", "Preserved v2 rollback baseline"],
        ],
    )

    doc.add_heading("7. Python SDK & Camera Integration Code", level=1)
    _add_code_block(
        doc,
        "from leafguard_sdk import LeafGuardClient, PlutoCamFrameSource\n\n"
        "client = LeafGuardClient(enable_detector=True)\n"
        "with PlutoCamFrameSource(width=1280, height=720, sample_fps=8.0) as cam:\n"
        "    for pkt in cam.frames():\n"
        "        pred = client.predict_image(pkt.rgb_image)\n"
        "        print(pkt.frame_id, pred.status, pred.health_status, pred.canonical_label)",
    )

    doc.add_heading("8. Actual Measured Evaluation Results (v3.0.0)", level=1)
    _add_table(
        doc,
        ["Holdout Split", "Key Measured Metrics"],
        [
            ["test_controlled (n=1,208)", "Leaf recall 100.00%, Non-leaf spec 98.95%, Sel Macro F1 94.49%, Health triage 99.18%"],
            ["test_field (PlantDoc, n=220)", "Leaf recall 99.09%, Sel Macro F1 64.89% (vs 52.20% v2), Health triage 93.10% (cov 92.27%)"],
            ["test_ood (AgML Rice, n=81)", "Leaf recall 91.36%, OOD rejection 95.06% (false accept 4.94%)"],
            ["PlantDoc Detection (n=236 / 452 boxes)", "SSDLite320 AP@0.5 = 87.95%, Precision@0.35 = 80.22%, Recall@0.35 = 82.52%"],
        ],
    )

    doc.add_heading("9. Security, Resource Management & Troubleshooting", level=1)
    doc.add_paragraph(
        "• Never load untrusted .pkl files; LeafGuardClient refuses .pkl unless allow_trusted_pkl=True is passed.\n"
        "• PlutoCamFrameSource uses shell=False, drains stderr to prevent pipe deadlocks, drops stale frames via maxlen=1 deque, and terminates child processes on exit.\n"
        "• Troubleshooting: If `ffmpeg` is missing, verify PATH; if Pluto Wi-Fi drops, confirm battery >=3.4V and run `plutocam stream start --out-file - | ffplay ...` first."
    )

    doc.add_heading("10. Hardware Acceptance & Limitations", level=1)
    doc.add_paragraph(
        "Physical hardware status is HARDWARE_VERIFICATION_PENDING. Execute docs/HARDWARE_ACCEPTANCE_CHECKLIST.md on a stationary, disarmed drone before any flight demo. "
        "Model covers 38 classes across 14 crops; unseen species are marked UNSUPPORTED/UNCERTAIN. Visual screening only — not a laboratory diagnosis."
    )

    out = DOCS / "LeafGuard_Pluto_Integration_Guide.docx"
    doc.save(out)
    return out


def build_student_manual() -> Path:
    doc = Document()
    _style_doc(doc)
    _add_page_number_footer(doc, "LeafGuard AI — Student Lab Manual")

    t = doc.add_heading("LeafGuard AI — Drone Computer Vision Student Lab Manual", 0)
    t.runs[0].font.color.rgb = RGBColor(27, 77, 46)
    doc.add_paragraph(
        "Author / Developer Attribution: Omkar Mahadik\n"
        "Platform: Drona Aviation Pluto Drone Camera + LeafGuard AI Python SDK\n"
        "Hardware Note: Classroom drone steps require a physical Pluto X / Pluto 1.2 camera (HARDWARE_VERIFICATION_PENDING); "
        "all exercises can also be practiced using sample images, webcam, or recorded MP4 video."
    )

    doc.add_heading("1. Learning Objectives", level=1)
    for obj in [
        "Understand how a drone camera stream is decoded into Python NumPy image arrays.",
        "Explain RGB vs BGR color spaces, resizing, and normalization in computer vision.",
        "Distinguish leaf detection (is this a leaf?), Healthy/Unhealthy triage, and disease classification.",
        "Interpret Accuracy, Precision, Recall, F1-score, and Uncertain/OOD rejections.",
        "Run live plant health screening safely in Python without web servers or cloud GPUs.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    doc.add_heading("2. Introduction to AI, ML & Computer Vision", level=1)
    doc.add_paragraph(
        "Artificial Intelligence enables computers to interpret visual scenes. In Computer Vision, a digital image "
        "is stored as a 3D grid of numbers (Height x Width x 3 color channels). OpenCV reads video frames in BGR "
        "(Blue-Green-Red) order, while PyTorch vision models expect RGB (Red-Green-Blue) order."
    )

    doc.add_heading("3. How the Pluto Drone Camera Provides Frames", level=1)
    doc.add_paragraph(
        "The Pluto drone's Wi-Fi camera module sends compressed video over Wi-Fi. The `plutocam` CLI receives that "
        "stream and pipes it into `ffmpeg`, which decodes raw uncompressed BGR24 pixel bytes. Python reads exact "
        "Width x Height x 3 byte blocks, reshapes them into a NumPy array, and converts BGR to RGB for LeafGuard AI."
    )

    doc.add_heading("4. Preprocessing & Pretrained Models", level=1)
    doc.add_paragraph(
        "Before entering the EfficientNet-B0 neural network, every image is resized to 256px, center-cropped to "
        "224x224, scaled to [0, 1], and normalized using ImageNet mean/std. Transfer learning starts from ImageNet "
        "visual features and fine-tunes two heads: a binary Leaf Gate and a 38-class Disease Head."
    )

    doc.add_heading("5. Understanding Metrics Simply", level=1)
    _add_table(
        doc,
        ["Metric", "Plain-English Meaning", "Example"],
        [
            ["Accuracy", "Overall percentage of correct predictions", "94.65% selective accuracy on controlled leaves"],
            ["Precision", "When the model predicts Disease X, how often is it right?", "80.22% box precision at score >= 0.35"],
            ["Recall", "Out of all true leaves/diseases, how many did we catch?", "99.09% field leaf recall"],
            ["F1-Score", "Balanced harmonic mean of Precision and Recall", "64.89% selective macro F1 on field leaves"],
        ],
    )

    doc.add_heading("6. Lab Setup & Practical Exercises", level=1)
    _add_code_block(
        doc,
        "# 1. Activate environment\n"
        ".\\.venv\\Scripts\\Activate.ps1\n\n"
        "# 2. Exercise A: Single-image screening with bounding boxes\n"
        "python examples/image_demo.py --image path/to/leaf.jpg --detect\n\n"
        "# 3. Exercise B: Local webcam live screening\n"
        "python examples/webcam_demo.py --camera 0 --interval 0.5 --detect\n\n"
        "# 4. Exercise C: Recorded video replay\n"
        "python examples/video_demo.py --video path/to/video.mp4 --show --detect\n\n"
        "# 5. Exercise D: Live Pluto drone camera (when connected to Pluto Wi-Fi)\n"
        "python examples/pluto_demo.py --width 1280 --height 720 --interval 0.5 --detect",
    )

    doc.add_heading("7. Explained Minimal Python Code", level=1)
    _add_code_block(
        doc,
        "from leafguard_sdk import LeafGuardClient\n\n"
        "client = LeafGuardClient(enable_detector=True)  # Loads EfficientNet-B0 + SSDLite320 once\n"
        "result = client.predict_image('leaf.jpg')       # Resizes, normalizes, runs inference\n"
        "print(result.status, result.health_status, result.crop, result.disease)",
    )

    doc.add_heading("8. Interpreting Results & Student Exercises", level=1)
    doc.add_paragraph(
        "• NON_LEAF: Object rejected (e.g., phone, hand, desk).\n"
        "• LEAF_DETECTED + HEALTHY/UNHEALTHY + SUPPORTED: Confident match within 38 classes.\n"
        "• UNSUPPORTED / UNCERTAIN: Unseen plant (e.g., Rice) or ambiguous spots — retake close-up photo.\n"
        "Suggested Exercises: (1) Test a phone vs a real leaf; (2) Compare dark/blurry vs well-lit photos; "
        "(3) Press 'C' to capture and inspect the saved JSON metadata; (4) Check why an unseen plant triggers UNSUPPORTED."
    )

    doc.add_heading("9. Responsible Agricultural AI & References", level=1)
    doc.add_paragraph(
        "LeafGuard AI is a visual screening aid, not a replacement for an agronomist or Krishi Vigyan Kendra (KVK). "
        "Never apply chemical sprays solely from an automated score.\n"
        "References: Drona Aviation PROJECTS_WITH_PYTHON (github.com/DronaAviation/PROJECTS_WITH_PYTHON), "
        "PlantVillage (CC0), PlantDoc (CC-BY-4.0), AgML Rice (CC-BY-4.0), ICAR/APEDA IPM portals."
    )

    out = DOCS / "LeafGuard_Student_Lab_Manual.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    p1 = build_integration_guide()
    p2 = build_student_manual()
    print(f"Generated: {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2} ({p2.stat().st_size} bytes)")
