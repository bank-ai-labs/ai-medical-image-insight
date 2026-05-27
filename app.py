import base64
import os
from typing import Optional

import streamlit as st
from openai import OpenAI


OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def get_api_key() -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return api_key

    try:
        return st.secrets.get("OPENAI_API_KEY")
    except Exception:
        return None


def image_to_data_url(image_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def ask_openai_with_image(prompt: str, image_data_url: str) -> str:
    api_key = get_api_key()
    if not api_key:
        st.error("Please set OPENAI_API_KEY in your environment variable or Streamlit secrets.")
        st.stop()

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You provide non-diagnostic medical image education. You do not diagnose, "
                    "rule out disease, or replace radiology/pathology/clinical review. "
                    "You describe visible features cautiously and recommend professional interpretation."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ],
    )
    return response.choices[0].message.content


st.set_page_config(
    page_title="AI Medical Image Insight",
    page_icon="IMG",
    layout="centered",
)

st.title("AI Medical Image Insight")
st.write("Upload a medical image and generate a cautious, non-diagnostic educational explanation.")
st.warning("Not for diagnosis. Medical images must be interpreted by qualified clinicians.")

uploaded_file = st.file_uploader(
    "Upload image",
    type=["png", "jpg", "jpeg", "webp"],
)
context = st.text_area(
    "Optional context",
    height=140,
    placeholder="Example: Chest X-ray image from a report. Patient has cough. Please explain what a patient should ask their doctor.",
)

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded image", use_container_width=True)

if st.button("Analyze Image"):
    if not uploaded_file:
        st.error("Please upload an image first.")
    else:
        image_bytes = uploaded_file.getvalue()
        mime_type = uploaded_file.type or "image/png"
        prompt = f"""
Review this medical image for educational, non-diagnostic purposes.

Context:
{context or "Not specified"}

Format:
# Medical Image Insight

## Non-Diagnostic Visual Observations

## What This Image Type Is Usually Used For

## Questions to Ask a Clinician

## Red Flags or Safety Notes

## Important Limitations

Do not diagnose. Do not state that disease is present or absent. Keep language cautious.
"""
        with st.spinner("Reviewing image..."):
            try:
                image_data_url = image_to_data_url(image_bytes, mime_type)
                st.markdown(ask_openai_with_image(prompt, image_data_url))
            except Exception as exc:
                st.error(f"OpenAI request failed: {exc}")
