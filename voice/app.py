# -*- coding: utf-8 -*-
import gradio as gr

from emotion_classify import emotion_model
emo = emotion_model()

def synthesize(audio):
    print("Audio file path:", audio)
    output = emo.predict(audio)
    return output

title = "Automatic Speech Emotion Classification"

input = gr.Audio(type="filepath", label="Upload WAV Audio")
output = gr.Label(label="Predicted Emotion")

gr.Interface(
    fn=synthesize,
    inputs=input,
    outputs=output,
    title=title
).launch(debug=True, share=False)
