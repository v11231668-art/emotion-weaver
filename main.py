from flask import Flask, render_template, redirect
import subprocess
import os

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/run_voice')
def run_voice():
    # Run voice app (gradio)
    subprocess.Popen(['python', 'voice/app.py'])
    # Redirect to gradio default port
    return redirect('http://localhost:7860')

@app.route('/run_face')
def run_face():
    # Run face app (opencv desktop)
    subprocess.Popen(['python', 'face/Test.py'])
    return render_template('running.html', app_name='Face Emotion Detection', message='The face emotion detection app has started. Check the desktop window for the webcam feed.')

@app.route('/run_text')
def run_text():
    # Run text app (streamlit)
    subprocess.Popen(['streamlit', 'run', 'text/app.py'])
    # Redirect to streamlit default port
    return redirect('http://localhost:8501')

@app.route('/run_music')
def run_music():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    music_dir = os.path.join(base_dir, 'music')
    music_app = os.path.join(music_dir, 'app.py')

    # Start music Flask app with correct working directory
    subprocess.Popen(['python', music_app], cwd=music_dir)

    # Redirect to music app
    return redirect('http://localhost:5000')


if __name__ == '__main__':
    app.run(port=5001, debug=False)

