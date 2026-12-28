import gradio as gr
import torch
import numpy as np
from transformers import VitsModel, AutoTokenizer

MODEL_ID = "facebook/mms-tts-amh"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = VitsModel.from_pretrained(MODEL_ID)

def generate_speech(text):
    if not text.strip():
        raise gr.Error("Please enter Amharic text.")

    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        output = model(**inputs).waveform

    audio = output.squeeze().cpu().numpy()
    return model.config.sampling_rate, audio

demo = gr.Interface(
    fn=generate_speech,
    inputs=gr.Textbox(
        lines=6,
        label="የአማርኛ ጽሑፍ",
        placeholder="አማርኛ ጽሑፍዎን እዚህ ያስገቡ..."
    ),
    outputs=gr.Audio(label="የተፈጠረ ድምፅ"),
    title="🇪🇹 Amharic AI Voice",
    description="Convert Amharic text into speech for free."
)

demo.launch()
