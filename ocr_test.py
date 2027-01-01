import cv2
import easyocr

# Step 1: Load CAT answer sheet image
image = cv2.imread('uploads/mark.jpg.jpeg')

if image is None:
    print("Image not found! Check the file name.")

else:
    # Step 2: Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 3: Improve image resolution
    resized = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    # Step 4: Save processed image
    cv2.imwrite('output/processed_cat.png', resized)

    # Step 5: Initialize OCR
    reader = easyocr.Reader(['en'])

    # Step 6: Extract text
    results = reader.readtext(resized)

    # Step 7: Display extracted text
    print("\n===== CAT MARKS OCR RESULT =====\n")

    for result in results:
        detected_text = result[1]
        confidence = result[2]

        print("Detected Text:", detected_text)
        print("Confidence:", round(confidence * 100, 2), "%")
        print("--------------------------------")

    print("\n===== OCR COMPLETED =====")