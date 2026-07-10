import os
import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

# Define landscape presentation size (16:9 aspect ratio)
PAGE_WIDTH = 960
PAGE_HEIGHT = 540

def draw_header(c, title_text):
    # Top banner background (black)
    c.setFillColor(colors.HexColor("#000000"))
    c.rect(0, 480, PAGE_WIDTH, 60, fill=True, stroke=False)
    
    # ISRO logo text
    c.setFillColor(colors.HexColor("#e05a00"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(30, 502, "इसरो isro")
    
    # H2S logo text
    c.setFillColor(colors.HexColor("#fafafa"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(890, 502, "H2S")
    
    # Slide title (large dark blue text)
    c.setFillColor(colors.HexColor("#0b1a30"))
    c.setFont("Helvetica-Bold", 24)
    c.drawString(30, 425, title_text)
    
    # Subtle separator line
    c.setStrokeColor(colors.HexColor("#e4e4e7"))
    c.setLineWidth(1)
    c.line(30, 410, 930, 410)

def draw_footer_bar(c):
    # Draw bottom accent color stripe (blue to purple gradient style)
    c.setFillColor(colors.HexColor("#2563eb"))
    c.rect(0, 0, PAGE_WIDTH / 2, 8, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#c084fc"))
    c.rect(PAGE_WIDTH / 2, 0, PAGE_WIDTH / 2, 8, fill=True, stroke=False)

def create_slide_1(c):
    # Title Slide: Dark Gradient Header to light grey bottom
    c.setFillColor(colors.HexColor("#0c0c0f"))
    c.rect(0, 200, PAGE_WIDTH, 340, fill=True, stroke=False)
    
    # Top header inside black block
    c.setFillColor(colors.HexColor("#e05a00"))
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, 500, "इसरो isro")
    c.setFillColor(colors.HexColor("#ffffff"))
    c.drawString(890, 500, "H2S")
    
    # Big title
    c.setFillColor(colors.HexColor("#0091ff"))
    c.setFont("Helvetica-Bold", 40)
    c.drawString(48, 380, "BHARATIYA")
    
    c.setFillColor(colors.HexColor("#e05a00"))
    c.drawString(148, 320, "NTARIKSH")
    
    c.setFillColor(colors.HexColor("#ffffff"))
    c.drawString(48, 255, "HACKATHON")
    c.setFont("Helvetica-Bold", 32)
    c.drawString(318, 200, "2026")
    
    # White lower section details
    c.setFillColor(colors.HexColor("#ffffff"))
    c.rect(0, 8, PAGE_WIDTH, 192, fill=True, stroke=False)
    
    c.setFillColor(colors.HexColor("#0056b3"))
    c.setFont("Helvetica-Bold", 15)
    c.drawString(48, 140, "Team Name:")
    c.drawString(48, 100, "Problem Statement:")
    c.drawString(48, 60, "Team Leader Name:")
    
    c.setFillColor(colors.HexColor("#212529"))
    c.setFont("Helvetica", 15)
    c.drawString(280, 140, "Pixel Pioneers")
    c.drawString(280, 100, "Infrared Image Colorization and Enhancement Framework")
    c.drawString(280, 60, "Aditi Sharma")
    
    draw_footer_bar(c)
    c.showPage()

def create_slide_2(c):
    draw_header(c, "Team Members")
    
    # Draw 4 rounded corner cards for members (2x2 Grid)
    # Card 1: Leader (Orange)
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(48, 240, 400, 120, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#ea580c")) # Orange left bar
    c.rect(48, 240, 5, 120, fill=True, stroke=False)
    
    c.setFillColor(colors.HexColor("#ea580c"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(70, 320, "Team Leader")
    c.setFillColor(colors.HexColor("#1e293b"))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(70, 290, "Name: Aditi Sharma")
    c.setFont("Helvetica", 14)
    c.drawString(70, 265, "College: National Institute of Technology")
    
    # Card 2: Member 1 (Blue)
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(500, 240, 400, 120, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#2563eb")) # Blue left bar
    c.rect(500, 240, 5, 120, fill=True, stroke=False)
    
    c.setFillColor(colors.HexColor("#2563eb"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(520, 320, "Team Member 1")
    c.setFillColor(colors.HexColor("#1e293b"))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(520, 290, "Name: Rahul Verma")
    c.setFont("Helvetica", 14)
    c.drawString(520, 265, "College: National Institute of Technology")
    
    # Card 3: Member 2 (Blue)
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(48, 80, 400, 120, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#2563eb")) # Blue left bar
    c.rect(48, 80, 5, 120, fill=True, stroke=False)
    
    c.setFillColor(colors.HexColor("#2563eb"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(70, 160, "Team Member 2")
    c.setFillColor(colors.HexColor("#1e293b"))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(70, 130, "Name: Sneha Kapoor")
    c.setFont("Helvetica", 14)
    c.drawString(70, 105, "College: National Institute of Technology")
    
    # Card 4: Member 3 (Blue)
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(500, 80, 400, 120, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#2563eb")) # Blue left bar
    c.rect(500, 80, 5, 120, fill=True, stroke=False)
    
    c.setFillColor(colors.HexColor("#2563eb"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(520, 160, "Team Member 3")
    c.setFillColor(colors.HexColor("#1e293b"))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(520, 130, "Name: Vikram Singh")
    c.setFont("Helvetica", 14)
    c.drawString(520, 105, "College: National Institute of Technology")
    
    draw_footer_bar(c)
    c.showPage()

def create_slide_3(c):
    draw_header(c, "Opportunity & USP")
    
    # 3 Columns USP Layout
    # Column 1: Dual-Headed U-Net
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(48, 60, 260, 310, fill=True, stroke=False)
    
    # Drawing simple Vector node icon
    c.setStrokeColor(colors.HexColor("#2563eb"))
    c.setLineWidth(2)
    c.circle(178, 305, 8, stroke=True, fill=False)
    c.circle(150, 270, 8, stroke=True, fill=False)
    c.circle(206, 270, 8, stroke=True, fill=False)
    c.line(178, 297, 150, 278)
    c.line(178, 297, 206, 278)
    
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(178, 230, "Dual-Headed U-Net")
    c.setFont("Helvetica", 12)
    text_1 = [
        "Unlike sequential models, our",
        "architecture simultaneously",
        "super-resolves and colorizes",
        "from a shared encoder,",
        "drastically reducing inference",
        "time and error propagation."
    ]
    y_pos = 200
    for line in text_1:
        c.drawCentredString(178, y_pos, line)
        y_pos -= 18

    # Column 2: Physics-Informed Modeling
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(350, 60, 260, 310, fill=True, stroke=False)
    
    # Drawing simple atom icon
    c.setStrokeColor(colors.HexColor("#ea580c"))
    c.circle(480, 285, 10, stroke=True, fill=False)
    c.ellipse(460, 275, 500, 295) # simplified representation
    
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(480, 230, "Physics-Informed")
    c.drawCentredString(480, 212, "Modeling")
    c.setFont("Helvetica", 12)
    text_2 = [
        "We mathematically enforce",
        "Thermal Radiative Consistency.",
        "The model guarantees that",
        "predicted 100m data downscales",
        "perfectly back to the original",
        "200m sensor input."
    ]
    y_pos = 180
    for line in text_2:
        c.drawCentredString(480, y_pos, line)
        y_pos -= 18

    # Column 3: Semantic Integrity
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(652, 60, 260, 310, fill=True, stroke=False)
    
    # Drawing simple shield icon
    c.setStrokeColor(colors.HexColor("#2563eb"))
    c.line(782, 310, 762, 290)
    c.line(782, 310, 802, 290)
    c.line(762, 290, 762, 270)
    c.line(802, 290, 802, 270)
    c.line(762, 270, 782, 255)
    c.line(802, 270, 782, 255)
    
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(782, 230, "Semantic Integrity")
    c.setFont("Helvetica", 12)
    text_3 = [
        "Adversarial training prevents",
        "\"hallucinations\" (fake objects),",
        "ensuring land-cover",
        "classification and ground-truth",
        "mapping remains scientifically",
        "accurate."
    ]
    y_pos = 200
    for line in text_3:
        c.drawCentredString(782, y_pos, line)
        y_pos -= 18

    draw_footer_bar(c)
    c.showPage()

def create_slide_4(c):
    draw_header(c, "List of Features Offered by Solution")
    
    features = [
        ("High-Fidelity Reconstruction", "Optimized using Multi-Scale SSIM loss to maintain high Peak Signal-to-Noise Ratio (PSNR)."),
        ("Realistic Spectrum Translation", "Predicts natural visible spectrums (green vegetation, blue water) from monochrome TIR signatures."),
        ("Low FID Score", "Evaluated via a PatchGAN Discriminator to ensure zero distortion or introduction of visual artifacts."),
        ("Scalable Deployment", "Compiled to ONNX/TensorRT for lightning-fast per-tile inference times suitable for operational pipelines."),
        ("Co-registration Handling", "Built-in preprocessing module utilizing Rasterio/GDAL to perfectly align training datasets pixel-by-pixel.")
    ]
    
    y_pos = 340
    for title, desc in features:
        # Draw blue circle checkmark
        c.setFillColor(colors.HexColor("#2563eb"))
        c.circle(55, y_pos + 5, 10, fill=True, stroke=False)
        # Checkmark drawing
        c.setStrokeColor(colors.HexColor("#ffffff"))
        c.setLineWidth(2)
        c.line(51, y_pos + 4, 54, y_pos + 1)
        c.line(54, y_pos + 1, 59, y_pos + 8)
        
        # Write text
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont("Helvetica-Bold", 14)
        c.drawString(80, y_pos + 1, f"{title}:")
        
        c.setFillColor(colors.HexColor("#475569"))
        c.setFont("Helvetica", 14)
        text_start = 80 + c.stringWidth(f"{title}: ", "Helvetica-Bold", 14)
        c.drawString(text_start, y_pos + 1, desc)
        
        y_pos -= 55

    draw_footer_bar(c)
    c.showPage()

def create_slide_5(c):
    draw_header(c, "Process Flow Diagram")
    
    # 5 Flow steps in vertical sequence
    steps = [
        "Data Source: Landsat 9 TIR Imagery @ 200m",
        "Data Pipeline: Co-registration & Patching",
        "Shared Spatial Encoder (Feature Extraction)",
        "Decoder Head 1: Super-Resolution  /  Decoder Head 2: Colorization",
        "Enhanced 100m TIR  /  Colorized 100m RGB"
    ]
    
    y_pos = 340
    box_w = 440
    box_h = 36
    
    for i, step in enumerate(steps):
        # Draw box
        # Colors alternate blue and orange
        border_color = "#ea580c" if i % 2 == 1 else "#2563eb"
        c.setStrokeColor(colors.HexColor(border_color))
        c.setLineWidth(1.5)
        c.setFillColor(colors.HexColor("#f8fafc"))
        
        x_pos = (PAGE_WIDTH - box_w) / 2
        c.rect(x_pos, y_pos, box_w, box_h, fill=True, stroke=True)
        
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont("Helvetica-Bold", 12)
        c.drawCentredString(PAGE_WIDTH / 2, y_pos + 13, step)
        
        # Draw down arrow
        if i < len(steps) - 1:
            c.setStrokeColor(colors.HexColor("#94a3b8"))
            c.setLineWidth(2)
            c.line(PAGE_WIDTH / 2, y_pos - 2, PAGE_WIDTH / 2, y_pos - 18)
            # Arrow head
            c.line(PAGE_WIDTH / 2, y_pos - 18, PAGE_WIDTH / 2 - 4, y_pos - 13)
            c.line(PAGE_WIDTH / 2, y_pos - 18, PAGE_WIDTH / 2 + 4, y_pos - 13)
            
        y_pos -= 54

    draw_footer_bar(c)
    c.showPage()

def create_slide_6(c):
    draw_header(c, "Architecture Diagram")
    
    # Left Column text
    c.setFillColor(colors.HexColor("#ea580c"))
    c.setFont("Helvetica-Bold", 20)
    c.drawString(48, 340, "Multi-Task U-Net Architecture")
    
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica", 14)
    desc_lines = [
        "The model leverages skip connections to transfer",
        "foundational topography directly from the encoder to both",
        "decoders, preserving physical boundaries.",
        "",
        "Our custom loss function heavily penalizes structural",
        "discrepancies and mandates physical downscaling consistency:"
    ]
    
    y_pos = 300
    for line in desc_lines:
        c.drawString(48, y_pos, line)
        y_pos -= 20
        
    # Math equation
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Times-BoldItalic", 18)
    c.drawString(80, 140, "L")
    c.setFont("Times-BoldItalic", 12)
    c.drawString(90, 136, "total")
    c.setFont("Helvetica-Bold", 18)
    c.drawString(120, 140, "=  \u03bb\u2081 L")
    c.setFont("Times-BoldItalic", 12)
    c.drawString(162, 136, "L1")
    c.setFont("Helvetica-Bold", 18)
    c.drawString(180, 140, "+  \u03bb\u2082 L")
    c.setFont("Times-BoldItalic", 12)
    c.drawString(227, 136, "SSIM")
    c.setFont("Helvetica-Bold", 18)
    c.drawString(260, 140, "+  \u03bb\u2083 L")
    c.setFont("Times-BoldItalic", 12)
    c.drawString(307, 136, "Physics")
    
    # Left Border Accent Card for Math
    c.setFillColor(colors.HexColor("#f1f5f9"))
    c.rect(48, 120, 360, 50, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#2563eb"))
    c.rect(48, 120, 4, 50, fill=True, stroke=False)
    
    # Re-draw text inside card for alignment
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-BoldOblique", 14)
    c.drawString(70, 138, "L_total = \u03bb\u2081 L_L1 + \u03bb\u2082 L_SSIM + \u03bb\u2083 L_Physics")
    
    # Right Column: U-Net drawing
    # Card Background
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(480, 60, 440, 320, fill=True, stroke=False)
    
    # Draw simple U-Net schematic
    c.setStrokeColor(colors.HexColor("#94a3b8"))
    c.setLineWidth(1.5)
    
    # U-Shape structure line
    c.line(520, 320, 520, 100)
    c.line(520, 100, 880, 100)
    c.line(880, 100, 880, 320)
    
    # Left Encoder nodes
    c.setFillColor(colors.HexColor("#2563eb"))
    c.circle(520, 320, 8, fill=True, stroke=False)
    c.circle(520, 240, 8, fill=True, stroke=False)
    c.circle(520, 160, 8, fill=True, stroke=False)
    
    # Center Bottleneck node
    c.setFillColor(colors.HexColor("#64748b"))
    c.circle(700, 100, 8, fill=True, stroke=False)
    
    # Right Decoder nodes
    c.setFillColor(colors.HexColor("#ea580c"))
    c.circle(880, 160, 8, fill=True, stroke=False)
    c.circle(880, 240, 8, fill=True, stroke=False)
    c.circle(880, 320, 8, fill=True, stroke=False)
    
    # Horizontal skip connections
    c.setStrokeColor(colors.HexColor("#22c55e"))
    c.setLineWidth(1.5)
    c.line(528, 240, 872, 240)
    c.line(528, 320, 872, 320)
    
    # Labels
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 10)
    c.drawString(500, 335, "Input TIR")
    c.drawCentredString(700, 80, "Bottleneck")
    c.drawCentredString(880, 335, "Output Segmentation")
    c.setFillColor(colors.HexColor("#22c55e"))
    c.drawCentredString(700, 248, "Skip Connection")
    
    # Legend
    c.setFillColor(colors.HexColor("#2563eb"))
    c.circle(500, 130, 5, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica", 10)
    c.drawString(512, 126, "Encoder Block")
    
    c.setFillColor(colors.HexColor("#ea580c"))
    c.circle(630, 130, 5, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(642, 126, "Decoder Block")
    
    draw_footer_bar(c)
    c.showPage()

def create_slide_7(c):
    draw_header(c, "Visual Translation Output (Mockup)")
    
    # Side-by-side comparison mockups
    # Left: Input 200m TIR
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(48, 60, 360, 290, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(48, 365, "Input: Low-Res Monochrome TIR (@ 200m)")
    
    # Drawing nice gray landscape contour mockup
    c.setStrokeColor(colors.HexColor("#cbd5e1"))
    c.setLineWidth(2)
    c.circle(150, 180, 30, stroke=True, fill=False)
    c.circle(150, 180, 50, stroke=True, fill=False)
    c.circle(300, 220, 40, stroke=True, fill=False)
    c.line(48, 120, 408, 140)
    c.line(100, 60, 350, 350)
    
    # Right: Output 100m RGB
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(540, 60, 360, 290, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#0066cc"))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(540, 365, "Output: High-Res Colorized RGB (@ 100m)")
    
    # Draw identical contours but with color
    # River line (blue)
    c.setStrokeColor(colors.HexColor("#2563eb"))
    c.setLineWidth(5)
    c.line(540, 120, 900, 140)
    
    # Forest circular outlines (green)
    c.setStrokeColor(colors.HexColor("#22c55e"))
    c.setLineWidth(2)
    c.circle(642, 180, 30, stroke=True, fill=False)
    c.circle(642, 180, 50, stroke=True, fill=False)
    
    # Mountain contours (brown/orange)
    c.setStrokeColor(colors.HexColor("#ea580c"))
    c.circle(792, 220, 40, stroke=True, fill=False)
    
    # Grid overlay (Urban checkerboard in grey)
    c.setStrokeColor(colors.HexColor("#94a3b8"))
    c.setLineWidth(0.5)
    for x in range(700, 850, 20):
        c.line(x, 70, x, 140)
    for y in range(70, 140, 20):
        c.line(700, y, 840, y)
        
    # Draw middle transition orange arrow
    c.setStrokeColor(colors.HexColor("#ea580c"))
    c.setLineWidth(4)
    c.line(440, 205, 500, 205)
    c.line(500, 205, 492, 198)
    c.line(500, 205, 492, 212)
    
    draw_footer_bar(c)
    c.showPage()

def create_slide_8(c):
    draw_header(c, "Technologies to be used")
    
    # 3 Technology columns
    # Col 1: PyTorch
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(48, 60, 260, 310, fill=True, stroke=False)
    
    c.setFillColor(colors.HexColor("#ea580c")) # Torch Orange
    c.setFont("Helvetica-Bold", 40)
    c.drawString(150, 280, "\u263f") # simple flame symbol representation
    
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(178, 230, "PyTorch")
    c.setFont("Helvetica", 12)
    text_1 = [
        "Core deep learning framework",
        "used to design, train, and",
        "optimize the custom dual-",
        "headed U-Net and adversarial",
        "discriminator."
    ]
    y_pos = 200
    for line in text_1:
        c.drawCentredString(178, y_pos, line)
        y_pos -= 18

    # Col 2: GDAL & Rasterio
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(350, 60, 260, 310, fill=True, stroke=False)
    
    c.setFillColor(colors.HexColor("#2563eb"))
    c.setFont("Helvetica-Bold", 40)
    c.drawString(452, 280, "\u26df") # simple globe/grid symbol representation
    
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(480, 230, "GDAL & Rasterio")
    c.setFont("Helvetica", 12)
    text_2 = [
        "Specialized geospatial libraries",
        "essential for reading Landsat",
        "GeoTIFF files, handling spatial",
        "reference systems, and co-",
        "registration."
    ]
    y_pos = 200
    for line in text_2:
        c.drawCentredString(480, y_pos, line)
        y_pos -= 18

    # Col 3: Streamlit & ONNX
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(652, 60, 260, 310, fill=True, stroke=False)
    
    c.setFillColor(colors.HexColor("#ea580c"))
    c.setFont("Helvetica-Bold", 40)
    c.drawString(754, 280, "\u26bb") # simple chart representation
    
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(782, 230, "Streamlit & ONNX")
    c.setFont("Helvetica", 12)
    text_3 = [
        "Streamlit is utilized for building",
        "the interactive web dashboard,",
        "while ONNX Runtime ensures low-",
        "latency execution during",
        "evaluation."
    ]
    y_pos = 200
    for line in text_3:
        c.drawCentredString(782, y_pos, line)
        y_pos -= 18

    draw_footer_bar(c)
    c.showPage()

def create_slide_9(c):
    draw_header(c, "Estimated Implementation Cost")
    
    # Left Col: Big rupee sign and 0
    c.setFillColor(colors.HexColor("#ea580c"))
    c.setFont("Helvetica-Bold", 130)
    c.drawString(110, 140, "\u20b9 0")
    
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica-Bold", 18)
    c.drawString(110, 110, "Software Licensing Cost")
    
    # Right Col: Cost details
    c.setFillColor(colors.HexColor("#2563eb"))
    c.setFont("Helvetica-Bold", 22)
    c.drawString(480, 320, "Open-Source & Scalable")
    
    c.setFillColor(colors.HexColor("#334155"))
    c.setFont("Helvetica", 15)
    details = [
        "Our solution is designed using exclusively open-source",
        "Python frameworks, eliminating any recurring software or",
        "proprietary licensing fees.",
        "",
        "The only minimal operational cost incurred is for cloud",
        "compute instances (e.g., AWS EC2 GPU instances or",
        "Google Colab Pro) during the initial deep learning model",
        "training phase."
    ]
    y_pos = 280
    for line in details:
        c.drawString(480, y_pos, line)
        y_pos -= 24

    draw_footer_bar(c)
    c.showPage()

def create_slide_10(c):
    # Dark grey background
    c.setFillColor(colors.HexColor("#3a3a3a"))
    c.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, fill=True, stroke=False)
    
    # Top banner background (black)
    c.setFillColor(colors.HexColor("#1c1c1c"))
    c.rect(0, 480, PAGE_WIDTH, 60, fill=True, stroke=False)
    
    # ISRO logo text
    c.setFillColor(colors.HexColor("#e05a00"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(30, 502, "इसरो isro")
    c.setFillColor(colors.HexColor("#fafafa"))
    c.drawString(890, 502, "H2S")
    
    # Title
    c.setFillColor(colors.HexColor("#0091ff"))
    c.setFont("Helvetica-Bold", 40)
    c.drawCentredString(PAGE_WIDTH / 2, 320, "BHARATIYA")
    
    c.setFillColor(colors.HexColor("#e05a00"))
    c.setFont("Helvetica-Bold", 40)
    c.drawCentredString(PAGE_WIDTH / 2, 260, "NTARIKSH")
    
    c.setFillColor(colors.HexColor("#ffffff"))
    c.setFont("Helvetica-Bold", 40)
    c.drawCentredString(PAGE_WIDTH / 2, 200, "HACKATHON 2026")
    
    # Orange Thank You
    c.setFillColor(colors.HexColor("#e05a00"))
    c.setFont("Helvetica-Bold", 32)
    c.drawCentredString(PAGE_WIDTH / 2, 100, "THANK YOU")
    
    draw_footer_bar(c)
    c.showPage()

def create_slide_11(c):
    draw_header(c, "Image Sources")
    
    # Sources list matching template layout
    sources = [
        ("medium.com", "https://miro.medium.com/1*zYrwp34DsIR_9wLHMVAlTg.png", "Multi-Task U-Net Structure visualization reference"),
        ("science.nasa.gov", "https://assets.science.nasa.gov/dynamicimage/assets/science/esd/eo/images/satellite-puzzler/2026_maypuzzler.jpg", "Landsat 9 TIR Raw satellite image dataset crop template"),
        ("www.reddit.com", "https://preview.redd.it/the-differences-between-false-color-and-true-color-images-v0-ylploxamu5s01.png", "Visual true-color vs false-color target translation reference")
    ]
    
    y_pos = 320
    for idx, (source_name, url, label) in enumerate(sources):
        # Draw placeholder box representing the image
        c.setFillColor(colors.HexColor("#e2e8f0"))
        c.rect(48, y_pos - 15, 60, 45, fill=True, stroke=False)
        
        # Draw simple placeholder graphic inside box
        c.setStrokeColor(colors.HexColor("#94a3b8"))
        c.setLineWidth(1)
        c.line(48, y_pos - 15, 108, y_pos + 30)
        c.line(48, y_pos + 30, 108, y_pos - 15)
        
        # Write details
        c.setFillColor(colors.HexColor("#1e293b"))
        c.setFont("Helvetica-Bold", 14)
        c.drawString(130, y_pos + 15, url)
        
        c.setFont("Helvetica", 12)
        c.drawString(130, y_pos - 5, f"Source: {source_name} - {label}")
        
        y_pos -= 90

    draw_footer_bar(c)
    c.showPage()

def main():
    pdf_filename = "IR_Colorization_Presentation.pdf"
    
    # Create canvas with custom slide page size (960 x 540 points)
    c = canvas.Canvas(pdf_filename, pagesize=(PAGE_WIDTH, PAGE_HEIGHT))
    
    print("Generating Presentation Slides...")
    create_slide_1(c)
    create_slide_2(c)
    create_slide_3(c)
    create_slide_4(c)
    create_slide_5(c)
    create_slide_6(c)
    create_slide_7(c)
    create_slide_8(c)
    create_slide_9(c)
    create_slide_10(c)
    create_slide_11(c)
    
    c.save()
    print(f"Presentation generated successfully and saved as {pdf_filename}!")

if __name__ == "__main__":
    main()
