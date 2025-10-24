
import cv2
capturadora = cv2.VideoCapture(0)
cara_persona = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
ojos_persona = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


while True:

    uno, dos = capturadora.read()
    gray = cv2.cvtColor(dos, cv2.COLOR_BGR2GRAY)

    caras = cara_persona.detectMultiScale(gray, 1.3, 5) # Detecta caras en la imagen

    for (x, y, w, h) in caras:
        cv2.putText(dos, 'Cara fea', (x, y-60), 2, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.rectangle(dos, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = dos[y:y+h, x:x+w]
        ojos = ojos_persona.detectMultiScale(roi_gray, 1.3, 5)
        for (ox, oy, ow, oh) in ojos:
            cv2.putText(dos, 'ojo bonito', (x+ox, y+oy-60), 2, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.rectangle(roi_color, (ox, oy), (ox+ow, oy+oh), (0, 255, 0), 3)

    cv2.imshow('Morfeo', dos)

    if cv2.waitKey(1) == ord('q'):
        break

capturadora.release()
cv2.destroyAllWindows()