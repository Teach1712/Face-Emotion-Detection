import cv2
import numpy as np
from tensorflow.keras.models import load_model
from emotion_labels import emotion_labels  # Assume this is a predefined module with emotion labels
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
emotion_model=load_model('emotion_model.h5')  # Load your pre-trained emotion detection model
cap=cv2.VideoCapture(0)
while True:
    ret,frame=cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray,1.1,4)
    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
        face_roi=gray[y:y+h,x:x+w]
        face_roi=cv2.resize(face_roi,(48,48))
        face_roi=face_roi/255.0
        face_roi=np.reshape(face_roi,(1,48,48,1))
        prediction=emotion_model.predict(face_roi)
        emotion_index=np.argmax(prediction)
        emotion_text=emotion_labels[emotion_index]
        cv2.putText(frame,emotion_text,(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.9,(36,255,12),2)
    cv2.imshow('Emotion Detection',frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()