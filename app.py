import streamlit as st
import json
import random
import os
import base64
from openai import OpenAI

# --- CONFIGURATION & PATHS ---
VLLM_URL = "http://localhost:8003/v1"
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
JSON_DATA_PATH = "/home/storage/andy/yasser_ocr/flattened_boxes.json"
IMAGE_DIR = "/home/storage/andy/yasser_ocr/image_boxes"
PROMPT_SAVE_FILE = "last_prompt.txt"

st.set_page_config(layout="wide", page_title="Qwen3-VL 4B OCR Demo")

# --- UTILS ---
def load_last_prompt():
    if os.path.exists(PROMPT_SAVE_FILE):
        with open(PROMPT_SAVE_FILE, "r") as f:
            return f.read()
    return "Describe this image in detail."

def save_prompt(prompt):
    with open(PROMPT_SAVE_FILE, "w") as f:
        f.write(prompt)

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

@st.cache_data
def load_image_list():
    with open(JSON_DATA_PATH) as f:
        return json.load(f)

# --- INITIALIZE STATE ---
client = OpenAI(api_key="EMPTY", base_url=VLLM_URL)
data = load_image_list()

if "current_img_path" not in st.session_state:
    random_item = random.choice(data)
    print(random_item)
    st.session_state.current_img_path = os.path.join(IMAGE_DIR, random_item["overlay_image"])

if "model_response" not in st.session_state:
    st.session_state.model_response = ""

# --- UI LAYOUT ---
col_left, col_right = st.columns([1, 1])

# LEFT COLUMN: IMAGE VIEWER
with col_left:
    st.subheader("🖼️ Target Image")
    st.image(st.session_state.current_img_path, use_container_width=True)
    
    if st.button("🎲 Random Other Image", use_container_width=True):
        random_item = random.choice(data)
        st.session_state.current_img_path = os.path.join(IMAGE_DIR, random_item["overlay_image"])
        st.session_state.model_response = "" 
        st.rerun()

# RIGHT COLUMN: PROMPT & RESPONSE
with col_right:
    st.subheader("💬 Qwen3-VL Interaction")
    
    # Load the prompt from file for the default value
    saved_prompt = load_last_prompt()
    
    user_prompt = st.text_area(
        "Prompt:", 
        value=saved_prompt, 
        height=800, 
        key="prompt_input",
        help="Type your request. It will be saved automatically for next time."
    )
    
    if st.button("🚀 Submit to Qwen3-VL", type="primary", use_container_width=True):
        if user_prompt:
            # Save the prompt to TXT file immediately
            save_prompt(user_prompt)
            
            with st.spinner("Processing image..."):
                try:
                    base64_img = encode_image(st.session_state.current_img_path)
                    
                    response = client.chat.completions.create(
                        model=MODEL_ID,
                        messages=[{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_prompt},
                                {
                                    "type": "image_url", 
                                    "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}
                                }
                            ]
                        }]
                    )
                    st.session_state.model_response = response.choices[0].message.content
                except Exception as e:
                    st.error(f"Backend Error: {str(e)}")
        else:
            st.warning("Please enter a prompt.")

    # RESPOND BOX
    st.markdown("### 🤖 Model Response")
    st.info(st.session_state.model_response if st.session_state.model_response else "No response yet.")