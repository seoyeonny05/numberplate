import cv2
import numpy as np
import easyocr

image = cv2.imread("carnumberplate.jpg")
if image is None:
    raise Exception("이미지를 읽을 수 없습니다.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edged = cv2.Canny(blur, 100, 200)

contours, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
plate = None

for contour in contours:
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

    if len(approx) == 4:
        x, y, w, h = cv2.boundingRect(approx)
        ratio = w / h

        if 2 < ratio < 6:
            padding = 10
            plate = image[
                max(y - padding, 0):min(y + h + padding, image.shape[0]),
                max(x - padding, 0):min(x + w + padding, image.shape[1])
            ]
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            break

if plate is not None:
    plate = cv2.resize(plate, None, fx=5, fy=5)
    gray_plate = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

    # 이진화 처리 (EasyOCR 인식률 향상용)
    thresh = cv2.threshold(gray_plate, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # 글자 개별 추출 대신, 번호판 전체를 EasyOCR에 바로 전달
    reader = easyocr.Reader(['ko', 'en'])
    result = reader.readtext(
        thresh,
        allowlist='0123456789가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주허하호배'
    )

    plate_text = "".join([res[1] for res in result])
    print("번호판 :", plate_text)

    cv2.imshow("Plate", plate)
    cv2.imshow("Threshold", thresh)

cv2.imshow("Original", image)
cv2.waitKey(0)
cv2.destroyAllWindows()