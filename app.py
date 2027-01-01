import json
import os
import re
import cv2
import numpy as np
import pytesseract
import pandas as pd
import easyocr
from PIL import Image

from google import genai
from google.genai import types

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_file, send_from_directory, session
)
from werkzeug.utils import secure_filename
from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter


# ---------------- APP CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

app.secret_key = "CATWISE_SECRET_8211"

OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")
UPLOAD_FOLDER = os.path.join(OUTPUT_FOLDER, "uploads")
DEBUG_FOLDER = os.path.join(OUTPUT_FOLDER, "debug")

EXCEL_FILE = os.path.join(OUTPUT_FOLDER, "CATWISE_Marks.xlsx")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(DEBUG_FOLDER, exist_ok=True)

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if not os.path.isfile(TESSERACT_PATH):
    raise FileNotFoundError("Tesseract not found: " + TESSERACT_PATH)

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

_EASYOCR_READER = None


def get_easyocr_reader():
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False)
    return _EASYOCR_READER


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}
QUESTIONS = [f"Q{i}" for i in range(1, 18)]

COLUMNS = [
    "College Code",
    "Batch",
    "Department Code",
    "Number",
    "Register Number"
] + QUESTIONS + ["Total"]

REG_BOX = (0.19, 0.195, 0.82, 0.250)

MARK_BOXES = {
    "Q1":  (0.195, 0.460, 0.295, 0.505),
    "Q2":  (0.195, 0.498, 0.295, 0.538),
    "Q3":  (0.195, 0.535, 0.295, 0.575),
    "Q4":  (0.195, 0.572, 0.295, 0.612),
    "Q5":  (0.195, 0.608, 0.295, 0.650),

    "Q6":  (0.455, 0.468, 0.555, 0.508),
    "Q7":  (0.585, 0.468, 0.675, 0.508),
    "Q8":  (0.455, 0.508, 0.555, 0.545),
    "Q9":  (0.585, 0.508, 0.675, 0.545),
    "Q10": (0.455, 0.545, 0.555, 0.588),
    "Q11": (0.585, 0.545, 0.675, 0.588),
    "Q12": (0.455, 0.588, 0.555, 0.628),
    "Q13": (0.585, 0.588, 0.675, 0.628),
    "Q14": (0.455, 0.628, 0.555, 0.668),
    "Q15": (0.585, 0.628, 0.675, 0.668),
    "Q16": (0.455, 0.668, 0.555, 0.708),
    "Q17": (0.585, 0.668, 0.675, 0.708),
}


# ---------------- FILE VALIDATION ----------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def crop_box(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    return image[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]


# ---------------- GEMINI VISION EXTRACTION ----------------

def extract_sheet_with_gemini(filepath):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    client = genai.Client(api_key=api_key)
    with Image.open(filepath) as img:
        rgb_img = img.convert("RGB")

    prompt = (
        "Read this CATWISE college answer sheet. Return ONLY valid JSON with keys: "
        '"register_number" (string of digits or "") and "marks" (object with keys '
        'Q1..Q17, each a string mark like "2", "13", "4.5", or "" if blank). '
        "Ignore printed question numbers and headers; read handwritten marks (including pink/red ink)."
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[rgb_img, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0,
        ),
    )

    raw_text = (response.text or "").strip()
    if not raw_text:
        raise ValueError("Empty response from Gemini Vision")

    data = json.loads(raw_text)
    reg = re.sub(r"\D", "", str(data.get("register_number", "")).strip())
    raw_marks = data.get("marks", {})
    marks = {}
    for q in QUESTIONS:
        val = str(raw_marks.get(q, "")).strip()
        marks[q] = val
    return reg, marks


# ---------------- IMAGE PROCESSING ----------------

def prepare_image(filepath):
    image = cv2.imread(filepath)
    if image is None:
        raise ValueError("Cannot read uploaded image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 11
    )


def deskew_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 180)
    if lines is None:
        return image

    angles = []
    for rho, theta in lines[:40, 0]:
        deg = (theta * 180 / np.pi) - 90
        if -10 <= deg <= 10:
            angles.append(deg)

    if not angles:
        return image

    median_angle = float(np.median(angles))
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
    return cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


# ---------------- OCR TEXT EXTRACTION ----------------

def extract_text(filepath):
    image = prepare_image(filepath)
    results = []
    for psm in (6, 11):
        results.append(
            pytesseract.image_to_string(image, config=f"--oem 3 --psm {psm}")
        )
    return "\n".join(results)


# ---------------- REGISTER NUMBER ----------------

def extract_register_number(text, filepath=None):
    if filepath:
        image = cv2.imread(filepath)
        if image is not None:
            image = deskew_image(image)
            reg_crop = crop_box(image, REG_BOX)
            if reg_crop.size > 0:
                gray = cv2.cvtColor(reg_crop, cv2.COLOR_BGR2GRAY)
                gray_up = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                _, thresh = cv2.threshold(gray_up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                cv2.imwrite(os.path.join(DEBUG_FOLDER, "reg_crop.png"), thresh)

                reader = get_easyocr_reader()
                detections = reader.readtext(gray_up, detail=0, paragraph=True)
                joined = re.sub(r"\D", "", " ".join(str(d) for d in detections))
                for length in (12, 11, 10, 9):
                    m = re.search(rf"\d{{{length}}}", joined)
                    if m:
                        return m.group(0)

                reg_text = pytesseract.image_to_string(
                    thresh,
                    config="--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789"
                )
                digits = re.sub(r"\D", "", reg_text)
                for length in (12, 11, 10, 9):
                    m = re.search(rf"\d{{{length}}}", digits)
                    if m:
                        return m.group(0)

    compact = re.sub(r"\s+", "", text)
    for pattern in (r"(?<!\d)\d{12}(?!\d)", r"(?<!\d)\d{10}(?!\d)", r"(?<!\d)\d{9}(?!\d)"):
        match = re.search(pattern, compact)
        if match:
            return match.group(0)
    return ""


# ---------------- PINK MARK DETECTION ----------------

def pink_mask(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask_pink = cv2.inRange(hsv, np.array([120, 15, 25]), np.array([179, 255, 255]))
    mask_red = cv2.inRange(hsv, np.array([0, 20, 25]), np.array([20, 255, 255]))
    mask = cv2.bitwise_or(mask_pink, mask_red)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def read_pink_mark(image, box, debug_name="mark"):
    crop = crop_box(image, box)
    if crop.size == 0:
        return ""

    cv2.imwrite(os.path.join(DEBUG_FOLDER, debug_name + "_original.png"), crop)

    ch, cw = crop.shape[:2]
    pad_y, pad_x = max(1, int(ch * 0.06)), max(1, int(cw * 0.06))
    inner = crop[pad_y:ch - pad_y, pad_x:cw - pad_x]
    if inner.size == 0:
        inner = crop

    reader = get_easyocr_reader()
    variants = []

    mask = pink_mask(inner)
    if cv2.countNonZero(mask) >= 6:
        mask_d = cv2.dilate(
            mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=2
        )
        p_inv = cv2.bitwise_not(mask_d)
        p_inv = cv2.resize(p_inv, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
        p_inv = cv2.copyMakeBorder(p_inv, 35, 35, 35, 35, cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(os.path.join(DEBUG_FOLDER, debug_name + "_processed.png"), p_inv)
        variants.append(("pink", p_inv))

    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    eq = clahe.apply(gray)
    eq_up = cv2.resize(eq, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    eq_up = cv2.copyMakeBorder(eq_up, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    variants.append(("gray", eq_up))

    _, otsu_inv = cv2.threshold(eq_up, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("otsu_inv", otsu_inv))

    for tag, img in variants:
        dets = reader.readtext(img, detail=1, paragraph=False)
        for _, text, conf in dets:
            cleaned = (
                str(text).strip()
                .replace("O", "0").replace("o", "0")
                .replace("I", "1").replace("l", "1")
                .replace("S", "5").replace("B", "8")
            )
            nums = re.findall(r"\b\d{1,2}(?:\.5)?\b", cleaned)
            if nums and float(conf) >= 0.05:
                val = float(nums[0])
                if 0 <= val <= 100:
                    print(f"[DEBUG {debug_name} {tag}]: {cleaned} ({conf:.2f})")
                    return str(int(val)) if val.is_integer() else str(val)

        t_out = pytesseract.image_to_string(
            img, config="--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789"
        )
        t_nums = re.findall(r"\b\d{1,2}\b", t_out)
        if t_nums:
            val = int(t_nums[0])
            if 0 <= val <= 100:
                print(f"[DEBUG {debug_name} tess-{tag}]: {val}")
                return str(val)

    return ""


def save_debug_overlay(image):
    overlay = image.copy()
    h, w = overlay.shape[:2]

    rx1, ry1, rx2, ry2 = REG_BOX
    cv2.rectangle(overlay, (int(rx1 * w), int(ry1 * h)), (int(rx2 * w), int(ry2 * h)), (255, 0, 0), 2)

    for q, (x1, y1, x2, y2) in MARK_BOXES.items():
        pt1 = (int(x1 * w), int(y1 * h))
        pt2 = (int(x2 * w), int(y2 * h))
        cv2.rectangle(overlay, pt1, pt2, (0, 255, 0), 2)
        cv2.putText(
            overlay, q, (pt1[0], max(15, pt1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1
        )

    cv2.imwrite(os.path.join(DEBUG_FOLDER, "debug_boxes.png"), overlay)


# ---------------- MARK EXTRACTION ----------------

def extract_marks(text, filepath=None):
    marks = {q: "" for q in QUESTIONS}
    if not filepath:
        return marks

    image = cv2.imread(filepath)
    if image is None:
        return marks

    image = deskew_image(image)
    save_debug_overlay(image)

    for question, box in MARK_BOXES.items():
        marks[question] = read_pink_mark(image, box, question)

    print("\n========== CATWISE OCR RESULTS ==========")
    print("Detected marks:", marks)
    print("=========================================\n")
    return marks


# ---------------- ROUTES ----------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/module")
def module():
    return render_template("module.html")


@app.route("/ocr")
def ocr():
    return render_template("ocr.html")


@app.route("/upload-page")
def upload_page():
    return render_template("upload.html")


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/upload", methods=["GET", "POST"])
@app.route("/scan", methods=["POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")

    file = request.files.get("answer_sheet") or request.files.get("file")
    if not file or file.filename == "":
        flash("Please select an answer sheet.")
        return redirect(url_for("upload_page"))

    if not allowed_file(file.filename):
        flash("Only JPG, JPEG, PNG and BMP files are allowed.")
        return redirect(url_for("upload_page"))

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        vision_result = None
        vision_error = None
        try:
            vision_result = extract_sheet_with_gemini(filepath)
        except Exception as vision_err:
            vision_error = repr(vision_err)
            print("VISION ERROR -> FALLBACK TO OLD OCR:", vision_error)

        if vision_result is not None:
            register_number, marks = vision_result
            ocr_text = "Extracted via Gemini Vision"
            print("VISION RESULT:", register_number, marks)
        else:
            reason = vision_error or "no GEMINI_API_KEY"
            ocr_text = f"Fallback OCR (Gemini skipped/failed: {reason})"
            print("VISION SKIPPED/FAILED -> USING OLD OCR:", reason)
            raw_ocr = extract_text(filepath)
            register_number = extract_register_number(raw_ocr, filepath)
            marks = extract_marks(raw_ocr, filepath)

        print("Detected register number:", register_number)

        session["marks"] = marks
        session["register_number"] = register_number
        session["filename"] = filename
        session["ocr_text"] = ocr_text

        return render_template(
            "verify.html",
            marks=marks,
            questions=QUESTIONS,
            register_number=register_number,
            filename=filename,
            ocr_text=ocr_text
        )
    except Exception as error:
        app.logger.exception("OCR scanning failed")
        flash("OCR scanning error: " + str(error))
        return redirect(url_for("upload_page"))


@app.route("/verify")
def verify():
    marks = session.get("marks", {q: "" for q in QUESTIONS})
    return render_template(
        "verify.html",
        marks=marks,
        questions=QUESTIONS,
        register_number=session.get("register_number", ""),
        filename=session.get("filename", ""),
        ocr_text=session.get("ocr_text", "")
    )


# ---------------- SAVE TO EXCEL ----------------

def save_to_excel(record):
    if os.path.exists(EXCEL_FILE):
        workbook = load_workbook(EXCEL_FILE)
        sheet = workbook.active
    else:
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "CATWISE Marks"
        sheet.append(COLUMNS)

    register_number = str(record["Register Number"])
    existing_row = None

    for row in range(2, sheet.max_row + 1):
        value = sheet.cell(row=row, column=5).value
        if str(value) == register_number:
            existing_row = row
            break

    if existing_row is None:
        existing_row = sheet.max_row + 1

    for column, heading in enumerate(COLUMNS, start=1):
        if heading == "Total":
            continue
        sheet.cell(row=existing_row, column=column).value = record.get(heading, "")

    first_mark_col = COLUMNS.index("Q1") + 1
    last_mark_col = COLUMNS.index("Q17") + 1
    total_col = COLUMNS.index("Total") + 1

    first_letter = get_column_letter(first_mark_col)
    last_letter = get_column_letter(last_mark_col)

    sheet.cell(row=existing_row, column=total_col).value = (
        f"=SUM({first_letter}{existing_row}:{last_letter}{existing_row})"
    )

    workbook.save(EXCEL_FILE)


@app.route("/save", methods=["POST"])
@app.route("/save-marks", methods=["POST"])
def save():
    register_number = request.form.get("register_number", "").strip()
    if not register_number:
        flash("Please enter the register number.")
        return redirect(url_for("verify"))

    record = {
        "College Code": request.form.get("college_code", ""),
        "Batch": request.form.get("batch", ""),
        "Department Code": request.form.get("department_code", ""),
        "Number": request.form.get("number", ""),
        "Register Number": register_number
    }

    for question in QUESTIONS:
        value = request.form.get(question, "").strip()
        if value == "":
            record[question] = 0
            continue
        try:
            mark = float(value)
            if not 0 <= mark <= 100:
                raise ValueError
            record[question] = mark
        except ValueError:
            flash(f"Invalid mark entered for {question}.")
            return redirect(url_for("verify"))

    try:
        save_to_excel(record)
        dataframe = pd.read_excel(EXCEL_FILE)
        return render_template(
            "reports.html",
            tables=[dataframe.to_html(classes="table table-bordered", index=False)],
            titles=dataframe.columns.values
        )
    except Exception as error:
        app.logger.exception("Excel saving failed")
        flash("Excel saving error: " + str(error))
        return redirect(url_for("verify"))


@app.route("/reports")
def reports():
    if not os.path.exists(EXCEL_FILE):
        flash("No marks have been saved yet.")
        return redirect(url_for("upload_page"))

    dataframe = pd.read_excel(EXCEL_FILE)
    return render_template(
        "reports.html",
        tables=[dataframe.to_html(classes="table table-bordered", index=False)],
        titles=dataframe.columns.values
    )


@app.route("/download")
def download():
    if not os.path.exists(EXCEL_FILE):
        flash("Excel file is not available yet.")
        return redirect(url_for("reports"))

    return send_file(
        EXCEL_FILE,
        as_attachment=True,
        download_name="CATWISE_Marks.xlsx"
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)