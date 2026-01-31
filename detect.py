import cv2

# Завантаження каскадів
face_cascade = cv2.CascadeClassifier("haar/haarcascade_frontalface_default.xml")
eye_cascade  = cv2.CascadeClassifier("haar/haarcascade_eye.xml")

# Завантаження зображення
img = cv2.imread("input.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Пошук облич
faces = face_cascade.detectMultiScale(gray, 1.3, 5)

for (x, y, w, h) in faces:
    # Малюємо рамку навколо обличчя
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    # Вирізаємо область обличчя для пошуку очей
    face_region_gray = gray[y:y+h, x:x+w]
    face_region_color = img[y:y+h, x:x+w]

    # Пошук очей
    eyes = eye_cascade.detectMultiScale(face_region_gray)

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(face_region_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

# Зберігаємо результат
cv2.imwrite("output.jpg", img)
print("Готово! Знайдені патерни нанесені на зображення.")
