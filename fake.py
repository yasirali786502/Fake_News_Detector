#git remote add origin https://github.com/yasirali786502/Fake_News_Detector.git
#git branch -M main
#git push -u origin main

#pip install gradio transformers torch accelerate

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline, AutoModelForSequenceClassification
import gradio as gr

# FAST + LIGHTWEIGHT MODELS
GENERATION_MODEL_NAME = "google/flan-t5-small"   # MUCH faster than GPT-2
DETECTION_MODEL_NAME = "mrm8488/bert-tiny-finetuned-fake-news-detection"


def load_generation_pipeline():
    """Loads a fast text generation pipeline."""
    try:
        print("Loading FLAN-T5 Small (fast)…")
        model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL_NAME)
        return pipeline("text2text-generation", model=model, tokenizer=tokenizer)
    except Exception as e:
        return str(e)


def load_detection_pipeline():
    """Loads the fake news detection pipeline."""
    try:
        print("Loading Fake News Detector…")
        tokenizer = AutoTokenizer.from_pretrained(DETECTION_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(DETECTION_MODEL_NAME)
        return pipeline("text-classification", model=model, tokenizer=tokenizer)
    except Exception as e:
        return str(e)


# Pipelines (very lightweight)
generator = load_generation_pipeline()
detector = load_detection_pipeline()


def generate_news_func(topic: str) -> str:
    """Generates news based on a topic."""
    if not topic:
        return "⚠️ Please enter a topic."

    prompt = f"Write a shocking breaking news headline and article about: {topic}"

    try:
        result = generator(prompt, max_length=150)
        return result[0]["generated_text"]
    except Exception as e:
        return f"Error: {e}"


def detect_fake_news_func(news_text: str) -> str:
    """Detects fake vs real news."""
    if not news_text:
        return "⚠️ Enter or generate news first."

    try:
        prediction = detector(news_text)[0]
        label = prediction["label"]
        score = prediction["score"]

        return f"### 🕵️ Result: **{label.upper()}**\nConfidence: `{score:.2f}`"
    except Exception as e:
        return f"Error: {e}"


# GRADIO APP
with gr.Blocks(theme="soft") as demo:
    gr.Markdown("## 📰 Fake News Generator & Detector (Fast Version)")

    topic_input = gr.Textbox(label="Topic", placeholder="e.g. Elections, AI robots, SpaceX…")
    generate_btn = gr.Button("Generate News")
    generated_output = gr.Textbox(label="Generated News", lines=6)

    detect_btn = gr.Button("Detect Fake / Real")
    detection_output = gr.Markdown()

    generate_btn.click(generate_news_func, inputs=topic_input, outputs=generated_output)
    detect_btn.click(detect_fake_news_func, inputs=generated_output, outputs=detection_output)


if __name__ == "__main__":
    demo.launch()
