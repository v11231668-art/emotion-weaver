import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
import pandas as pd
from threading import Thread

# Load Haarcascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Emotion labels
emotion_dict = {
    0:"Angry", 1:"Disgusted", 2:"Fearful",
    3:"Happy", 4:"Neutral", 5:"Sad", 6:"Surprised"
}

# CSV paths
music_dist = {
    0:"songs/angry.csv",
    1:"songs/disgusted.csv",
    2:"songs/fearful.csv",
    3:"songs/happy.csv",
    4:"songs/neutral.csv",
    5:"songs/sad.csv",
    6:"songs/surprised.csv"
}

show_text = [0]

# Build model
emotion_model = Sequential()
emotion_model.add(Conv2D(32,(3,3),activation='relu',input_shape=(48,48,1)))
emotion_model.add(Conv2D(64,(3,3),activation='relu'))
emotion_model.add(MaxPooling2D(2,2))
emotion_model.add(Dropout(0.25))

emotion_model.add(Conv2D(128,(3,3),activation='relu'))
emotion_model.add(MaxPooling2D(2,2))
emotion_model.add(Conv2D(128,(3,3),activation='relu'))
emotion_model.add(MaxPooling2D(2,2))
emotion_model.add(Dropout(0.25))

emotion_model.add(Flatten())
emotion_model.add(Dense(1024,activation='relu'))
emotion_model.add(Dropout(0.5))
emotion_model.add(Dense(7,activation='softmax'))

emotion_model.load_weights("model.h5")

# ---------------- Webcam Thread ----------------

class WebcamVideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.grabbed, self.frame = self.stream.read()
        self.stopped = False

    def start(self):
        Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            self.grabbed, self.frame = self.stream.read()

    def read(self):
        return self.frame


# ---------------- Main Camera ----------------

class VideoCamera:
    def __init__(self):
        self.cam = WebcamVideoStream(0).start()

    def get_frame(self):
        global show_text

        frame = self.cam.read()
        if frame is None:
            return None, None

        frame = cv2.resize(frame,(600,500))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray,1.3,5)

        for (x,y,w,h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi,(48,48))
            roi = np.reshape(roi,(1,48,48,1))

            pred = emotion_model.predict(roi, verbose=0)
            show_text[0] = int(np.argmax(pred))

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame, emotion_dict[show_text[0]],
                        (x,y-10), cv2.FONT_HERSHEY_SIMPLEX,
                        1,(255,255,255),2)

        df = music_rec()
        ret, jpeg = cv2.imencode('.jpg', frame)

        return jpeg.tobytes(), df


# ---------------- Music Recommendation ----------------

def clean_youtube_link(url):
    if pd.isna(url):
        return ""
    url = str(url)

    # youtu.be links
    if "youtu.be/" in url:
        vid = url.split("/")[-1].split("?")[0]
        return "https://www.youtube.com/watch?v=" + vid

    # watch links
    if "watch?v=" in url:
        return url.split("&")[0]

    # embed links
    if "youtube.com/embed/" in url:
        vid = url.split("/")[-1].split("?")[0]
        return "https://www.youtube.com/watch?v=" + vid

    return url


def music_rec():
    df = pd.read_csv(music_dist[show_text[0]], encoding="latin1")

    df.columns = df.columns.str.strip().str.lower()
    df = df[['name','album','artist','link']]
    df.columns = ['Name','Album','Artist','Link']

    # Clean YouTube links
    df['Link'] = df['Link'].apply(clean_youtube_link)

    # Remove empty links
    df = df[df['Link'] != ""]

    return df.head(15)
