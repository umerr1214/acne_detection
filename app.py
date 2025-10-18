import io
import os
import json
import time
from typing import Tuple, List, Dict
import warnings

import numpy as np
from PIL import Image
import streamlit as st
import torch  # for YOLOv5 + transformers backend
import torch.serialization
from ultralytics import YOLO


# Fix for PyTorch 2.6+ weights_only issue with YOLOv5
os.environ['TORCH_WEIGHTS_ONLY'] = '0'

warnings.filterwarnings('ignore', category=FutureWarning)
import logging
logging.getLogger("ultralytics").setLevel(logging.WARNING)

# ====== Optional FAISS; fallback to NumPy cosine similarity if not installed ======
try:
    import faiss  # faiss-cpu
    FAISS_OK = True
except Exception:
    FAISS_OK = False

# Hugging Face / embeddings
from transformers import pipeline, set_seed
print(pipeline)
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------------
# App Config
# ---------------------------------------------------------------------------------
st.set_page_config(page_title="Acne Detection + RAG Chatbot", page_icon="💆", layout="wide")
st.title("💆 Real-Time Acne Detection + Acne Treatment Chatbot (RAG)")

# Persist detection summary between tabs
if "acne_detection_summary" not in st.session_state:
    st.session_state.acne_detection_summary = None

# ---------------------------------------------------------------------------------
# Sidebar controls (shared)
# ---------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ General Settings")
    st.caption("Detection model and thresholds apply on the **Detection** tab. Chatbot uses a local knowledge base with RAG on the **Chatbot** tab.")
    model_source = st.selectbox(
        "Detection model weights",
        (
            "Custom – models/acne.pt (recommended)",
            "Demo – yolov5s (COCO, not acne-specific)",
        ),
        help=(
            "Use your fine-tuned acne detector at models/acne.pt. "
            "The demo is YOLOv5s on COCO and will NOT detect acne — only to test the pipeline."
        ),
    )
    conf_thres = st.slider("Confidence (Detection)", 0.05, 0.9, 0.35, 0.01)
    iou_thres = st.slider("IoU (NMS, Detection)", 0.1, 0.9, 0.45, 0.01)
    img_size = st.select_slider("Inference size (px, Detection)", options=[320, 416, 512, 640, 768], value=640)

# ---------------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def pil_to_bytes(pil_img: Image.Image, format: str = "PNG") -> bytes:
    buf = io.BytesIO()
    pil_img.save(buf, format=format)
    return buf.getvalue()

# ---------------------------------------------------------------------------------
# Step 1: YOLOv5 Detection (your original logic, intact)
# ---------------------------------------------------------------------------------
@st.cache_resource(show_spinner=True)
def load_yolo_model(choice: str):
    """Load YOLOv8 model (custom or demo)."""
    if choice.startswith("Custom"):
        weights_path = "models/acne.pt"
        if not os.path.exists(weights_path):
            st.error(
                "⚠️ Custom YOLOv8 acne model not found. Falling back to demo COCO model (not acne-specific)."
            )
            return YOLO("yolov8n.pt")  # demo model
        with st.spinner("Loading custom YOLOv8 acne detection model..."):
            model = YOLO(weights_path)
            return model
    else:
        st.warning("⚠️ Demo mode: Will detect COCO classes (not acne). Use custom model for acne detection.")
        return YOLO("yolov8n.pt")

def infer_and_render(model, pil_img: Image.Image, conf: float, iou: float, size: int):
    """Run YOLOv8 on a PIL image and return annotated image + detections dataframe."""
    results = model.predict(pil_img, conf=conf, iou=iou, imgsz=size)

    # First (and usually only) result
    result = results[0]

    # Convert detections to a DataFrame (YOLOv8 uses .to_df(), not .to_pandas())...now cobnverting to pandas
    df = result.to_df()   

    # If custom model: filter only "acne" class
    if hasattr(model, "names") and "acne" in model.names.values():
        df = df[df["name"] == "acne"]

    # Annotated image
    annotated_pil = result.plot(pil=True)
    return annotated_pil, df, result



# ---------------------------------------------------------------------------------
# Step 2: Chatbot (Local KB + RAG)
# ---------------------------------------------------------------------------------
KB_DIR = "kb"
KB_FILE = os.path.join(KB_DIR, "acne_knowledge.json")

@st.cache_resource(show_spinner=False)
def load_kb() -> List[Dict]:
    """Load knowledge base JSON."""
    with open(KB_FILE, "r", encoding="utf-8") as f:
        kb = json.load(f)
    return kb

@st.cache_resource(show_spinner=False)
def load_embedder(name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Load SentenceTransformer for embeddings."""
    return SentenceTransformer(name)

@st.cache_resource(show_spinner=False)
def load_generator(model_name: str = "google/flan-t5-small"):
    """Load a small summarization/instruction-tuned generator."""
    set_seed(42)
    if model_name.startswith("facebook/bart") or model_name.startswith("google/flan"):
        return pipeline("text2text-generation", model=model_name)
    else:
        return pipeline("text-generation", model=model_name)

@st.cache_resource(show_spinner=False)
def build_index(kb_items: List[Dict], embedder_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Embed KB and build FAISS index (or fallback). Returns (index_or_matrix, embeddings, meta)."""
    embedder = load_embedder(embedder_name)
    texts = [x.get("answer", "") for x in kb_items]
    embs = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    meta = [{"id": x.get("id"), "title": x.get("title"), "text": x.get("answer")} for x in kb_items]

    if FAISS_OK:
        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embs.astype(np.float32))
        return ("faiss", index, embs, meta, embedder_name)
    else:
        return ("numpy", embs, embs, meta, embedder_name)

def retrieve(k: int, query: str, index_pack):
    """Retrieve top-k items from KB for a query."""
    mode = index_pack[0]
    embs = index_pack[2]
    meta = index_pack[3]
    embedder_name = index_pack[4]

    embedder = load_embedder(embedder_name)
    q = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)

    if mode == "faiss":
        index = index_pack[1]
        sims, idxs = index.search(q, k)
        idxs = idxs[0].tolist()
        sims = sims[0].tolist()
    else:
        sims_all = (q @ embs.T)[0]
        idxs = np.argsort(-sims_all)[:k].tolist()
        sims = sims_all[idxs].tolist()

    results = []
    for i, s in zip(idxs, sims):
        results.append({"score": float(s), **meta[i]})
    return results

def clean_response(text: str) -> str:
    """Remove repeated lines and keep response concise."""
    lines = text.splitlines()
    seen = set()
    cleaned = []
    for line in lines:
        line = line.strip()
        if line and line not in seen:
            cleaned.append(line)
            seen.add(line)
    return " ".join(cleaned)

def rag_answer(user_query: str, retrieved: List[Dict], generator, model_name: str, detection_summary: str = None):
    """Construct a grounded prompt and generate."""
    kb_context = "\n\n".join([f"- {r['title']}: {r['text']}" for r in retrieved])
    det_line = f"\nDetected acne summary: {detection_summary}\n" if detection_summary else ""

    prompt = (
        "You are a friendly acne-care assistant. "
        "Answer the user clearly, in 3–5 sentences max. "
        "Give safe, practical skincare steps only. "
        "Do not repeat yourself, do not make diagnoses, and avoid hallucinations. "
        "If severe acne is suspected, recommend seeing a dermatologist.\n\n"
        f"Context:\n{kb_context}{det_line}\n\n"
        f"User: {user_query}\nAssistant:"
    )

    if model_name.startswith("facebook/bart") or model_name.startswith("google/flan"):
        out = generator(prompt, max_new_tokens=120, num_beams=4)
        text = out[0]["generated_text"]
    else:
        out = generator(prompt, max_new_tokens=150, do_sample=True, top_p=0.9, temperature=0.7)
        text = out[0]["generated_text"]

    if "Assistant:" in text:
        text = text.split("Assistant:", 1)[-1].strip()

    return clean_response(text), kb_context

# def rag_answer(user_query: str, retrieved: List[Dict], generator, model_name: str, detection_summary: str = None):
#     """Construct a grounded prompt and generate."""
#     # Build context from retrieved passages
#     kb_context = "\n\n".join([f"- {r['title']}: {r['text']}" for r in retrieved])

#     # (Optional) include last detection summary to personalize recommendations
#     det_line = f"\nDetected acne summary: {detection_summary}\n" if detection_summary else ""

#     if model_name == "facebook/bart-large-cnn":
#         # BART expects instruction-like input for text2text-generation
#         prompt = (
#             "You are an acne-care assistant. Using ONLY the context, write a concise, practical recommendation.\n"
#             f"Context:\n{kb_context}{det_line}\n\n"
#             f"Question: {user_query}\n"
#             "Answer:"
#         )
#         out = generator(prompt, max_new_tokens=180, do_sample=False, num_beams=4)
#         text = out[0]["generated_text"]
#     else:
#         # distilgpt2 style
#         prompt = (
#             "You are a cautious acne-care assistant. Use the provided context to answer the user.\n"
#             "Do not make medical diagnoses; recommend over-the-counter care and advise seeing a dermatologist for severe cases.\n"
#             "Cite steps plainly; avoid hallucinating chemicals not in context.\n\n"
#             f"Context:\n{kb_context}{det_line}\n\n"
#             f"User: {user_query}\nAssistant:"
#         )
#         out = generator(prompt, max_new_tokens=220, do_sample=True, top_p=0.92, temperature=0.7)
#         text = out[0]["generated_text"]

#         # Try to trim everything before "Assistant:" to keep it clean
#         if "Assistant:" in text:
#             text = text.split("Assistant:", 1)[-1].strip()

#     return text, kb_context

# ---------------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------------
tab_detect, tab_chat = st.tabs(["🩺 Detection", "💬 Chatbot (RAG)"])

# ===== Detection Tab =====
with tab_detect:
    st.caption("Upload a photo or take a snapshot. We'll detect acne and draw boxes.")
    col_left, col_right = st.columns([1.1, 0.9], gap="large")

    with col_left:
        st.subheader("1) Choose an input")
        mode = st.radio("Input source", ("📁 Upload image", "📷 Webcam snapshot"), horizontal=True)

        uploaded_file = None
        if mode.startswith("📁"):
            uploaded_file = st.file_uploader(
                "Upload a face image (JPG/PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=False
            )
        else:
            cam = st.camera_input("Take a photo", help="Use your webcam to capture a snapshot")
            uploaded_file = cam

        run_btn = st.button("🔍 Detect acne", type="primary")

    with col_right:
        st.subheader("2) Model")
        yolo_model = load_yolo_model(model_source)
        model_name = "custom acne.pt" if model_source.startswith("Custom") and os.path.exists("models/acne.pt") else "YOLOv8n (COCO)"
        st.info(f"Using model: **{model_name}**")

    st.markdown("---")

    if run_btn and uploaded_file is not None:
        with st.spinner("Running detection..."):
            pil_img = Image.open(uploaded_file).convert("RGB")
            annotated, df, result = infer_and_render(yolo_model, pil_img, conf_thres, iou_thres, img_size)

        # Results layout - Modified to show both images
        st.write("### Detection Results")
        img_col1, img_col2 = st.columns(2)
        
        with img_col1:
            st.write("Original Image")
            st.image(pil_img, use_column_width=True)
            
        with img_col2:
            st.write("Detected Acne")
            st.image(annotated, use_column_width=True)
            st.caption(f"Detections: {len(df)}")
            
            st.download_button(
                label="⬇️ Download annotated image",
                data=pil_to_bytes(annotated, format="PNG"),
                file_name="acne_detections.png",
                mime="image/png",
            )

        # Show detection table below images
        st.write("### Detections Table")

        boxes = result.boxes  # YOLOv8 native boxes
        n = len(boxes)

        if n == 0:
            st.info("No detections above the selected confidence threshold.")
            st.session_state.acne_detection_summary = "No clear acne regions detected at current threshold."
        else:
            names = yolo_model.names
            rows = []
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()
                rows.append({
                    "name": names[cls_id],
                    "confidence": conf,
                    "xmin": xyxy[0],
                    "ymin": xyxy[1],
                    "xmax": xyxy[2],
                    "ymax": xyxy[3],
                })

            st.dataframe(rows)

            confs = [r["confidence"] for r in rows]
            avg_conf = float(np.mean(confs)) if confs else None
            st.session_state.acne_detection_summary = (
                f"{n} regions detected"
                + (f" (avg confidence {avg_conf:.2f})" if avg_conf is not None else "")
            )


    elif run_btn and uploaded_file is None:
        st.warning("Please provide an image via upload or webcam.")

    # Setup instructions (as regular markdown, not inside a string)
    st.markdown("---")
    st.markdown("### 🧪 Setup & Requirements")
    st.markdown("""
Create a virtual environment and install dependencies:

```bash
python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\\Scripts\\activate
pip install --upgrade pip
pip install streamlit torch torchvision torchaudio pillow opencv-python
# Chatbot / RAG:
pip install sentence-transformers transformers faiss-cpu
```
    """)

# ---------------------------------------------------------------------------------
# Chatbot Tab
# ---------------------------------------------------------------------------------
with tab_chat:
    st.subheader("💬 Acne Treatment Assistant")

    # Load knowledge base and models
    kb = load_kb()
    index_pack = build_index(kb)
    generator = load_generator("google/flan-t5-small")  # or "facebook/bart-large-cnn"

    # Chat interface
    user_input = st.text_input(
        "Ask about acne treatment recommendations:",
        placeholder="Example: What treatment should I use for mild acne?",
    )

    if user_input:
        with st.spinner("Thinking..."):
            retrieved = retrieve(k=2, query=user_input, index_pack=index_pack)

            response, context = rag_answer(
                user_input,
                retrieved,
                generator,
                "google/flan-t5-small",
                st.session_state.acne_detection_summary
            )

            st.write("🤖 **Assistant:**")
            st.write(response)

            with st.expander("📚 Knowledge sources used"):
                st.write(context)

    if st.session_state.acne_detection_summary:
        st.info(f"📸 Last detection: {st.session_state.acne_detection_summary}")
