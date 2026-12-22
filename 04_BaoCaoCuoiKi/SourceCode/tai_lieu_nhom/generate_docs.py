import os
import sys

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


def create_excel_phan_cong(file_path):
    wb = openpyxl.Workbook()

    # ------------------ SHEET 1: 5 CHẶNG VÀ 8 BƯỚC KỸ THUẬT (B1 - B8) ------------------
    ws1 = wb.active
    ws1.title = "Phân công 5 Chặng (B1-B8)"
    ws1.views.sheetView[0].showGridLines = True

    # Color Palette - Professional Deep Navy
    COLOR_PRIMARY = "1F4E78"    # Navy Blue
    COLOR_ZEBRA = "F2F5F9"      # Very light cool grey/blue
    COLOR_STEP_BG = "E2EFDA"    # Soft green accent for Step IDs

    font_title = Font(name="Segoe UI", size=15, bold=True, color="1F4E78")
    font_subtitle = Font(name="Segoe UI", size=10.5, italic=True, color="595959")
    font_tbl_header = Font(name="Segoe UI", size=10.5, bold=True, color="FFFFFF")
    font_data = Font(name="Segoe UI", size=9.5)
    font_data_bold = Font(name="Segoe UI", size=9.5, bold=True)
    font_step = Font(name="Segoe UI", size=9.5, bold=True, color="276A3C")

    fill_tbl_header = PatternFill(start_color=COLOR_PRIMARY, end_color=COLOR_PRIMARY, fill_type="solid")
    fill_zebra = PatternFill(start_color=COLOR_ZEBRA, end_color=COLOR_ZEBRA, fill_type="solid")
    fill_step = PatternFill(start_color=COLOR_STEP_BG, end_color=COLOR_STEP_BG, fill_type="solid")

    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9")
    )
    header_border = Border(
        left=Side(style="thin", color="1F4E78"),
        right=Side(style="thin", color="1F4E78"),
        top=Side(style="medium", color="1F4E78"),
        bottom=Side(style="medium", color="1F4E78")
    )

    # Title section
    ws1.merge_cells("A1:I1")
    ws1["A1"] = "BẢNG PHÂN CÔNG NHIỆM VỤ DỰ ÁN - ĐỀ TÀI DA-08 (HỌC MÁY 15DHTH09)"
    ws1["A1"].font = font_title
    ws1["A1"].alignment = Alignment(horizontal="center", vertical="center")

    ws1.merge_cells("A2:I2")
    ws1["A2"] = "Đề tài: Nhìn ảnh đoán trời: phân loại năm kiểu thời tiết | 5 Chặng - 8 Bước Kỹ thuật (B1 - B8) | random_state=42"
    ws1["A2"].font = font_subtitle
    ws1["A2"].alignment = Alignment(horizontal="center", vertical="center")

    ws1.row_dimensions[1].height = 26
    ws1.row_dimensions[2].height = 20
    ws1.row_dimensions[4].height = 26

    headers_s1 = [
        "Chặng",
        "Bước",
        "Tên nhiệm vụ kỹ thuật",
        "Mô tả chi tiết nội dung công việc",
        "Phụ trách chính",
        "Phối hợp",
        "Sản phẩm bàn giao (Deliverable)",
        "Thời hạn (Deadline)",
        "Trạng thái"
    ]

    for col_idx, h in enumerate(headers_s1, start=1):
        cell = ws1.cell(row=4, column=col_idx, value=h)
        cell.font = font_tbl_header
        cell.fill = fill_tbl_header
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = header_border

    data_s1 = [
        (
            "Chặng 1\n(Dữ liệu & EDA)",
            "B1",
            "Thu thập & Kiểm kê dữ liệu",
            "Thu thập và kiểm tra tính toàn vẹn 1.500 ảnh 5 lớp thời tiết (cloudy, foggy, rainy, shine, sunrise) bằng Pillow Image.verify(); loại bỏ file lỗi, file rác hệ thống; đối chiếu mốc tham chiếu ~1.530 ảnh của đề tài (lệch -30 ảnh lớp rainy).",
            "Tuyết Anh",
            "Quốc Ân, Nguyễn Xuân Bình",
            "Script data/nap.py, Thư mục data/raw/ 5 lớp sạch, Bảng kiểm kê",
            "02/10 - 08/10/2026",
            "Hoàn thành"
        ),
        (
            "Chặng 1\n(Dữ liệu & EDA)",
            "B2",
            "Tiền xử lý & Trích xuất đặc trưng",
            "Chuyển ảnh RGB, resize chuẩn 64x64, chuẩn hóa dải pixel [0, 1] float32, flatten thành 12.288 chiều; sinh file cache nén data/weather_data_64x64.npz; phân chia tập train/val/test theo Stratified K-Fold với random_state=42.",
            "Tuyết Anh",
            "Nguyễn Xuân Bình",
            "File cache data/weather_data_64x64.npz, Notebook experiments/eda.ipynb",
            "09/10 - 15/10/2026",
            "Hoàn thành"
        ),
        (
            "Chặng 2\n(Thuần NumPy)",
            "B3",
            "Cài đặt Softmax Regression (Scratch)",
            "Lập trình thuật toán Softmax Regression đa lớp từ đầu bằng thuần NumPy (Vectorized computation): hàm Softmax số học ổn định (log-sum-exp), Cross-Entropy Loss, Gradient Descent, Mini-batch updates, L2 Regularization và Gradient Checking.",
            "Nguyễn Xuân Bình\n(Trưởng nhóm)",
            "Thiên Nhân",
            "Mã nguồn models/scratch_softmax.py, script kiểm tra đạo hàm số học",
            "16/10 - 22/10/2026",
            "Kế hoạch"
        ),
        (
            "Chặng 2\n(Thuần NumPy)",
            "B4",
            "Cài đặt Mạng nơ-ron MLP (Scratch)",
            "Lập trình Mạng nơ-ron đa tầng (MLP) hoàn toàn bằng thuần NumPy: tính toán Forward propagation, Backpropagation qua nhiều tầng ẩn, các hàm kích hoạt ReLU/Sigmoid, kỹ thuật chống Overfitting (Dropout, Weight Decay, Early Stopping).",
            "Nguyễn Xuân Bình\n(Trưởng nhóm)",
            "Quốc Ân",
            "Mã nguồn models/scratch_mlp.py, đồ thị Loss Curve và Accuracy Curve",
            "23/10 - 30/10/2026",
            "Kế hoạch"
        ),
        (
            "Chặng 3\n(Baseline & Đối chuẩn)",
            "B5",
            "Huấn luyện Baseline Scikit-learn",
            "Xây dựng pipeline huấn luyện các mô hình Machine Learning kinh điển đối chứng bằng Scikit-learn: SVM (RBF/Linear kernel), Random Forest, Logistic Regression, k-NN; tinh chỉnh siêu tham số tối ưu thông qua GridSearchCV / RandomizedSearchCV.",
            "Quốc Ân",
            "Tuyết Anh, Nguyễn Xuân Bình",
            "Mã nguồn models/baseline_models.py, Bảng siêu tham số tối ưu và độ chính xác",
            "01/11 - 08/11/2026",
            "Kế hoạch"
        ),
        (
            "Chặng 3\n(Baseline & Đối chuẩn)",
            "B6",
            "Kiểm chứng Trần số chiều & Đối đầu",
            "Thực nghiệm kiểm chứng trần số chiều toán học rank(X_c) <= min(n-1, p) = 1.499 qua Dual PCA/Gram matrix K = X_c X_c^T (1.500x1.500); so sánh hiệu năng đối đầu trực tiếp giữa mô hình thuần NumPy và thư viện Scikit-learn (tốc độ, độ hội tụ, bộ nhớ).",
            "Quốc Ân",
            "Nguyễn Xuân Bình, Thiên Nhân",
            "Notebook experiments/chay.py, Bảng đối chuẩn hiệu năng NumPy vs Scikit-learn",
            "09/11 - 15/11/2026",
            "Kế hoạch"
        ),
        (
            "Chặng 4\n(Đánh giá & Lỗi)",
            "B7",
            "Đánh giá Metric & Phân tích lỗi (Error Analysis)",
            "Tính toán đầy đủ các metric phân loại đa lớp (Accuracy, Macro-F1, Weighted-F1, Precision, Recall, Confusion Matrix); phân tích chuyên sâu các trường hợp dự đoán sai đặc thù (mưa vs u ám, sương mù vs mây); vẽ biểu đồ phân tích lỗi chất lượng cao.",
            "Thiên Nhân",
            "Tuyết Anh, Nguyễn Xuân Bình",
            "Module analysis/ve_hinh.py, Tài liệu analysis/error_analysis.md, Kết quả results/",
            "16/11 - 30/11/2026",
            "Kế hoạch"
        ),
        (
            "Chặng 5\n(App & Báo cáo)",
            "B8",
            "Xây dựng Demo App & Hoàn thiện Báo cáo",
            "Xây dựng ứng dụng Demo (Streamlit/Tkinter) cho phép người dùng tải ảnh thời tiết và nhận kết quả dự đoán kèm xác suất; đóng gói toàn bộ mã nguồn repo chuẩn quy cách; hoàn thiện Báo cáo tổng kết đồ án 15-20 trang và Slide bảo vệ.",
            "Cả nhóm\n(Bình chủ trì)",
            "Quốc Ân, Tuyết Anh, Thiên Nhân",
            "Thư mục app/ (app/main.py), Báo cáo cuối kỳ hoàn chỉnh, Slide thuyết trình",
            "01/12 - 15/12/2026",
            "Kế hoạch"
        )
    ]

    for row_idx, row_data in enumerate(data_s1, start=5):
        ws1.row_dimensions[row_idx].height = 46
        is_even = (row_idx % 2 == 0)
        for col_idx, val in enumerate(row_data, start=1):
            cell = ws1.cell(row=row_idx, column=col_idx, value=val)
            cell.font = font_data_bold if col_idx in [1, 5] else (font_step if col_idx == 2 else font_data)
            cell.border = thin_border
            
            if col_idx == 2:
                cell.fill = fill_step
            elif is_even:
                cell.fill = fill_zebra

            # Alignment
            if col_idx in [1, 2, 8, 9]:
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            elif col_idx in [5, 6]:
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # ------------------ SHEET 2: DANH SÁCH THÀNH VIÊN VÀ TRÁCH NHIỆM ------------------
    ws2 = wb.create_sheet(title="Danh sách thành viên")
    ws2.views.sheetView[0].showGridLines = True

    ws2.merge_cells("A1:G1")
    ws2["A1"] = "DANH SÁCH THÀNH VIÊN VÀ PHÂN NHIỆM DỰ ÁN DA-08"
    ws2["A1"].font = font_title
    ws2["A1"].alignment = Alignment(horizontal="center", vertical="center")

    ws2.merge_cells("A2:G2")
    ws2["A2"] = "Môn học: Học máy (Machine Learning) | Lớp: 15DHTH09 | Nhóm 01 | HK1 2026-2027"
    ws2["A2"].font = font_subtitle
    ws2["A2"].alignment = Alignment(horizontal="center", vertical="center")

    ws2.row_dimensions[1].height = 26
    ws2.row_dimensions[2].height = 20
    ws2.row_dimensions[4].height = 24

    headers_s2 = [
        "STT",
        "Họ và tên",
        "Vai trò dự án",
        "Phạm vi trách nhiệm chính",
        "Các bước kỹ thuật phụ trách",
        "Chặng chủ đạo",
        "Tỷ lệ đóng góp"
    ]

    for col_idx, h in enumerate(headers_s2, start=1):
        cell = ws2.cell(row=4, column=col_idx, value=h)
        cell.font = font_tbl_header
        cell.fill = fill_tbl_header
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = header_border

    data_s2 = [
        (
            1,
            "Nguyễn Xuân Bình",
            "Trưởng nhóm (Leader)",
            "Chịu trách nhiệm chung về tiến độ, kiến trúc mã nguồn; Trực tiếp nghiên cứu toán học và cài đặt các thuật toán lõi thuần NumPy (Softmax, MLP); Chủ trì tích hợp toàn bộ hệ thống.",
            "B3 (Softmax Scratch), B4 (MLP Scratch), B8 (Chủ trì tích hợp App)",
            "Chặng 2 (NumPy Core) & Chặng 5 (Tích hợp)",
            "100%"
        ),
        (
            2,
            "Quốc Ân",
            "Thư ký & Kỹ sư ML",
            "Quản lý hồ sơ, biên bản họp nhóm; Xây dựng pipeline huấn luyện và tinh chỉnh các mô hình đối chứng Scikit-learn (SVM, RF, LR, k-NN); Thực nghiệm kiểm chứng trần số chiều toán học.",
            "B5 (Baseline Scikit-learn), B6 (Đối chuẩn Trần số chiều)",
            "Chặng 3 (Baseline Scikit-learn) & Hỗ trợ Chặng 1, 5",
            "100%"
        ),
        (
            3,
            "Tuyết Anh",
            "Kỹ sư Dữ liệu (Data)",
            "Thu thập bộ dữ liệu ảnh thời tiết; Xây dựng script kiểm tra tính toàn vẹn (Image.verify()) và tiền xử lý ảnh 64x64 float32; Khám phá dữ liệu EDA; Biên soạn tài liệu báo cáo.",
            "B1 (Kiểm kê dữ liệu), B2 (Tiền xử lý & Cache .npz)",
            "Chặng 1 (Dữ liệu & EDA) & Hỗ trợ Chặng 4, 5",
            "100%"
        ),
        (
            4,
            "Thiên Nhân",
            "Kỹ sư Đánh giá & App",
            "Xây dựng pipeline đánh giá toàn diện các độ đo đa lớp (Accuracy, Macro-F1, Confusion Matrix); Phân tích chuyên sâu các ca dự đoán nhầm lẫn; Phát triển giao diện Demo App trực quan.",
            "B7 (Đánh giá & Phân tích lỗi), B8 (Giao diện Demo App)",
            "Chặng 4 (Đánh giá) & Chặng 5 (Demo App)",
            "100%"
        )
    ]

    for row_idx, row_data in enumerate(data_s2, start=5):
        ws2.row_dimensions[row_idx].height = 36
        is_even = (row_idx % 2 == 0)
        for col_idx, val in enumerate(row_data, start=1):
            cell = ws2.cell(row=row_idx, column=col_idx, value=val)
            cell.font = font_data_bold if col_idx in [1, 2, 7] else font_data
            cell.border = thin_border
            if is_even:
                cell.fill = fill_zebra

            if col_idx in [1, 7]:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif col_idx in [2, 3]:
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # Auto column widths
    for sheet, col_widths in [
        (ws1, {1: 15, 2: 8, 3: 26, 4: 42, 5: 20, 6: 22, 7: 35, 8: 18, 9: 14}),
        (ws2, {1: 8, 2: 22, 3: 22, 4: 42, 5: 32, 6: 30, 7: 16})
    ]:
        for col, width in col_widths.items():
            sheet.column_dimensions[get_column_letter(col)].width = width

    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    wb.save(file_path)
    print(f"[OK] Đã cập nhật thành công file Excel: {file_path}")


def create_pdf_bien_ban_hop(file_path):
    font_path_regular = "C:/Windows/Fonts/times.ttf"
    font_path_bold = "C:/Windows/Fonts/timesbd.ttf"
    font_path_italic = "C:/Windows/Fonts/timesi.ttf"
    font_path_bold_italic = "C:/Windows/Fonts/timesbi.ttf"

    pdfmetrics.registerFont(TTFont("TimesNewRoman", font_path_regular))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-Bold", font_path_bold))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-Italic", font_path_italic))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-BoldItalic", font_path_bold_italic))

    doc = SimpleDocTemplate(
        file_path,
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm
    )

    style_header_dept = ParagraphStyle(
        "HeaderDept",
        fontName="TimesNewRoman-Bold",
        fontSize=10,
        leading=13,
        alignment=0,
        textColor=HexColor("#1A202C")
    )
    style_header_slogan = ParagraphStyle(
        "HeaderSlogan",
        fontName="TimesNewRoman-Bold",
        fontSize=10,
        leading=13,
        alignment=2,
        textColor=HexColor("#1A202C")
    )
    style_main_title = ParagraphStyle(
        "MainTitle",
        fontName="TimesNewRoman-Bold",
        fontSize=15,
        leading=19,
        alignment=1,
        textColor=HexColor("#0F2942"),
        spaceAfter=4
    )
    style_sub_title = ParagraphStyle(
        "SubTitle",
        fontName="TimesNewRoman-Italic",
        fontSize=10.5,
        leading=14,
        alignment=1,
        textColor=HexColor("#4A5568"),
        spaceAfter=12
    )
    style_section_title = ParagraphStyle(
        "SectionTitle",
        fontName="TimesNewRoman-Bold",
        fontSize=11.5,
        leading=15,
        textColor=HexColor("#0F2942"),
        spaceBefore=8,
        spaceAfter=4
    )
    style_body = ParagraphStyle(
        "Body",
        fontName="TimesNewRoman",
        fontSize=10.5,
        leading=15,
        alignment=4,
        textColor=HexColor("#1A202C")
    )
    style_table_cell = ParagraphStyle(
        "TableCell",
        fontName="TimesNewRoman",
        fontSize=9.5,
        leading=13,
        textColor=HexColor("#1A202C")
    )
    style_table_cell_bold = ParagraphStyle(
        "TableCellBold",
        fontName="TimesNewRoman-Bold",
        fontSize=9.5,
        leading=13,
        textColor=HexColor("#1A202C")
    )
    style_sig_title = ParagraphStyle(
        "SigTitle",
        fontName="TimesNewRoman-Bold",
        fontSize=11,
        leading=14,
        alignment=1,
        textColor=HexColor("#1A202C")
    )
    style_sig_sub = ParagraphStyle(
        "SigSub",
        fontName="TimesNewRoman-Italic",
        fontSize=9.5,
        leading=13,
        alignment=1,
        textColor=HexColor("#4A5568")
    )
    style_sig_name = ParagraphStyle(
        "SigName",
        fontName="TimesNewRoman-Bold",
        fontSize=11,
        leading=14,
        alignment=1,
        textColor=HexColor("#0F2942")
    )

    story = []

    # 1. Header
    header_data = [
        [
            Paragraph("TRƯỜNG ĐẠI HỌC CÔNG THƯƠNG TP.HCM<br/><b>KHOA CÔNG NGHỆ THÔNG TIN</b><br/>BỘ MÔN HỌC MÁY (15DHTH09)", style_header_dept),
            Paragraph("<b>CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM</b><br/>Độc lập – Tự do – Hạnh phúc<br/><i>-------------------</i>", style_header_slogan)
        ]
    ]
    t_header = Table(header_data, colWidths=[8.5 * cm, 8.5 * cm])
    t_header.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(t_header)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1, color=HexColor("#CBD5E0"), spaceAfter=10))

    # 2. Tiêu đề
    story.append(Paragraph("BIÊN BẢN HỌP NHÓM LẦN 01", style_main_title))
    story.append(Paragraph("(V/v: Khởi động Đề tài DA-08 'Nhìn ảnh đoán trời', thống nhất thuật toán lõi NumPy & Cố định random_state=42)", style_sub_title))

    # 3. Thông tin chung
    story.append(Paragraph("I. THÔNG TIN CHUNG VỀ CUỘC HỌP", style_section_title))
    info_lines = [
        "• <b>Thời gian:</b> 09 giờ 00 phút – 11 giờ 30 phút, ngày 02 tháng 10 năm 2026.",
        "• <b>Địa điểm:</b> Phòng thảo luận nhóm Thư viện trung tâm (kết hợp họp trực tuyến Google Meet).",
        "• <b>Chủ trì (Nhóm trưởng):</b> Nguyễn Xuân Bình.",
        "• <b>Thư ký cuộc họp:</b> Quốc Ân."
    ]
    for line in info_lines:
        story.append(Paragraph(line, style_body))
    story.append(Spacer(1, 4))

    # 4. Thành phần tham dự
    story.append(Paragraph("II. THÀNH PHẦN THAM DỰ", style_section_title))
    attendees_data = [
        [
            Paragraph("<b>STT</b>", style_table_cell_bold),
            Paragraph("<b>Họ và tên</b>", style_table_cell_bold),
            Paragraph("<b>Vai trò trong nhóm</b>", style_table_cell_bold),
            Paragraph("<b>Tình trạng tham dự</b>", style_table_cell_bold)
        ],
        [Paragraph("1", style_table_cell), Paragraph("Nguyễn Xuân Bình", style_table_cell_bold), Paragraph("Trưởng nhóm", style_table_cell), Paragraph("Có mặt (100%)", style_table_cell)],
        [Paragraph("2", style_table_cell), Paragraph("Quốc Ân", style_table_cell_bold), Paragraph("Thư ký / Kỹ thuật ML", style_table_cell), Paragraph("Có mặt (100%)", style_table_cell)],
        [Paragraph("3", style_table_cell), Paragraph("Tuyết Anh", style_table_cell_bold), Paragraph("Kỹ sư Dữ liệu (Data)", style_table_cell), Paragraph("Có mặt (100%)", style_table_cell)],
        [Paragraph("4", style_table_cell), Paragraph("Thiên Nhân", style_table_cell_bold), Paragraph("Kỹ sư Đánh giá & App", style_table_cell), Paragraph("Có mặt (100%)", style_table_cell)]
    ]
    t_attendees = Table(attendees_data, colWidths=[1.2 * cm, 5.0 * cm, 5.5 * cm, 5.3 * cm])
    t_attendees.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#EDF2F7")),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#CBD5E0")),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (3, 0), (3, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_attendees)
    story.append(Spacer(1, 6))

    # 5. Nội dung cuộc họp
    story.append(Paragraph("III. NỘI DUNG VÀ CÁC NGHỊ QUYẾT QUAN TRỌNG ĐÃ THỐNG NHẤT", style_section_title))

    noidung_list = [
        "<b>1. Thống nhất tên đề tài và phạm vi nghiên cứu:</b><br/>"
        "Nhóm biểu quyết 100% lựa chọn đề tài: <b>DA-08. Nhìn ảnh đoán trời: phân loại năm kiểu thời tiết (Multi-class Weather Classification)</b>. Đối tượng nghiên cứu gồm 5 lớp trạng thái khí quyển phổ biến: <i>cloudy (nhiều mây), foggy (sương mù), rainy (mưa), shine (nắng quang), sunrise (bình minh)</i>.",

        "<b>2. Thống nhất mục tiêu kỹ thuật cốt lõi – Tự lập trình thuật toán lõi bằng thuần NumPy:</b><br/>"
        "Nhóm quán triệt sâu sắc mục tiêu học thuật của học phần Học máy: <b>Toàn bộ các mô hình phân loại lõi phải được tự viết mã nguồn từ đầu (Scratch Implementation) bằng thuần thư viện NumPy</b>. Nhóm trưởng Nguyễn Xuân Bình phụ trách lập trình Softmax Regression và Mạng nơ-ron đa tầng (MLP) với đầy đủ Forward propagation, Cross-Entropy Loss, Gradient Descent, L2 Regularization và Gradient checking. Các mô hình Scikit-learn đóng vai trò đối chứng (baseline) chuẩn mực.",

        "<b>3. Quy chuẩn tái lập khoa học (Reproducibility):</b><br/>"
        "Thống nhất <b>cố định hạt giống ngẫu nhiên <code>random_state = 42</code></b> (hoặc <code>np.random.seed(42)</code>) trên toàn bộ pipeline: chia tách tập train/val/test, xáo trộn mẫu (shuffle), khởi tạo trọng số và cross-validation, đảm bảo tái tạo 100% kết quả trên bất kỳ máy tính nào.",

        "<b>4. Thống nhất lộ trình 5 Chặng và 8 Bước kỹ thuật (B1 - B8):</b><br/>"
        "• <i>Chặng 1 (Dữ liệu & EDA):</i> <b>B1</b>: Thu thập & kiểm kê dữ liệu (Tuyết Anh); <b>B2</b>: Tiền xử lý 64x64 float32 & cache .npz (Tuyết Anh, Bình).<br/>"
        "• <i>Chặng 2 (Thuần NumPy):</i> <b>B3</b>: Cài đặt Softmax Regression Scratch (Bình, Nhân); <b>B4</b>: Cài đặt MLP Scratch (Bình, Ân).<br/>"
        "• <i>Chặng 3 (Baseline & Đối chuẩn):</i> <b>B5</b>: Huấn luyện Baseline Scikit-learn (Ân, Bình); <b>B6</b>: Đối chuẩn trần số chiều rank(X_c) <= 1.499 qua Dual PCA (Ân, Bình, Nhân).<br/>"
        "• <i>Chặng 4 (Đánh giá & Lỗi):</i> <b>B7</b>: Đánh giá Metric & Phân tích lỗi Error Analysis (Nhân, Anh, Bình).<br/>"
        "• <i>Chặng 5 (App & Báo cáo):</i> <b>B8</b>: Xây dựng Demo App và Hoàn thiện Báo cáo tổng kết đồ án (Cả nhóm, Bình chủ trì).",

        "<b>5. Thống nhất cấu trúc kho mã nguồn và quy chuẩn bàn giao:</b><br/>"
        "Tuân thủ nghiêm ngặt sơ đồ cây thư mục học phần: <code>data/</code>, <code>models/</code>, <code>experiments/</code>, <code>analysis/</code>, <code>tests/</code>, <code>results/</code>, <code>app/</code>, <code>tai_lieu_nhom/</code>; không đưa <code>data/raw/</code> lên Git."
    ]

    for p_text in noidung_list:
        story.append(Paragraph(p_text, style_body))
        story.append(Spacer(1, 4))

    # 6. Biểu quyết & Bế mạc
    story.append(Paragraph("IV. BIỂU QUYẾT VÀ BẾ MẠC", style_section_title))
    conclusion_text = (
        "Toàn thể 4/4 thành viên có mặt đã biểu quyết tán thành 100% với các quyết nghị trên. "
        "Cuộc họp bế mạc vào lúc 11 giờ 30 phút cùng ngày. "
        "Biên bản này được lưu trữ trong thư mục <code>tai_lieu_nhom/</code> và gửi đến các thành viên làm căn cứ thực hiện nhiệm vụ."
    )
    story.append(Paragraph(conclusion_text, style_body))
    story.append(Spacer(1, 14))

    # 7. Chữ ký xác nhận
    sig_data = [
        [
            Paragraph("<i>TP. Hồ Chí Minh, ngày 02 tháng 10 năm 2026</i>", style_sig_sub),
            Paragraph("<i>TP. Hồ Chí Minh, ngày 02 tháng 10 năm 2026</i>", style_sig_sub)
        ],
        [
            Paragraph("<b>THƯ KÝ CUỘC HỌP</b>", style_sig_title),
            Paragraph("<b>TRƯỞNG NHÓM / CHỦ TRÌ</b>", style_sig_title)
        ],
        [
            Paragraph("<i>(Ký và ghi rõ họ tên)</i>", style_sig_sub),
            Paragraph("<i>(Ký và ghi rõ họ tên)</i>", style_sig_sub)
        ],
        [
            Spacer(1, 38),
            Spacer(1, 38)
        ],
        [
            Paragraph("<b>Quốc Ân</b>", style_sig_name),
            Paragraph("<b>Nguyễn Xuân Bình</b>", style_sig_name)
        ]
    ]

    t_sig = Table(sig_data, colWidths=[8.5 * cm, 8.5 * cm])
    t_sig.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))

    story.append(KeepTogether(t_sig))

    doc.build(story)
    print(f"[OK] Đã cập nhật thành công file PDF: {file_path}")


if __name__ == "__main__":
    base_dir = r"d:\DoAn\HocMay\BaoCaoCuoiKi\tai_lieu_nhom"
    excel_path = os.path.join(base_dir, "phan_cong.xlsx")
    pdf_path = os.path.join(base_dir, "bien_ban_hop_1.pdf")

    print("Bắt đầu sinh tài liệu hồ sơ nhóm...")
    create_excel_phan_cong(excel_path)
    create_pdf_bien_ban_hop(pdf_path)
    print("Hoàn tất 100% hồ sơ nhóm!")
