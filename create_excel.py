
from openpyxl import Workbook

# Create Excel workbook
wb = Workbook()
ws = wb.active
ws.title = "CAT Marks"

# Column headings
headers = [
    "Register Number",
    "Q1", "Q2", "Q3", "Q4", "Q5",
    "Part A Total"
]

ws.append(headers)

# Sample student data
students = [
    ["104109", 2, 2, 2, 2, 2],
    ["104110", 3, 2, 1, 2, 2],
    ["104111", 2, 1, 2, 2, 1]
]

for student in students:
    ws.append(student)
    row = ws.max_row
    ws[f"G{row}"] = f"=SUM(B{row}:F{row})"

# Save Excel file
wb.save("CAT_Marks.xlsx")

print("Excel file created successfully!")
