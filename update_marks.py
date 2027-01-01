
from openpyxl import load_workbook

# Open existing Excel file
wb = load_workbook("CAT_Marks.xlsx")
ws = wb["CAT Marks"]

# Student register number
register_number = "104109"

# Extracted question-wise marks (sample)
marks = [3, 2, 2, 1, 2]

# Find student and update marks
found = False

for row in range(2, ws.max_row + 1):

    if str(ws.cell(row, 1).value) == register_number:

        for col, mark in enumerate(marks, start=2):
            ws.cell(row, col).value = mark

        found = True
        print("Marks updated successfully!")
        break

if not found:
    print("Student not found!")

# Save Excel
wb.save("CAT_Marks.xlsx")
