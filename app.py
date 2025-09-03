import streamlit as st
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

MODEL_ID = "rzyuanda/indonesianfoodvlm-epoch9"
TASK = "<CAPTION>"

@st.cache_resource(show_spinner=False)
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device)

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
    )

    return model, processor, device

def generate_caption(model, processor, device, image: Image.Image, max_new_tokens: int = 64):
    inputs = processor(text=TASK, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
        )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        generated_text,
        task=TASK,
        image_size=(image.width, image.height)
    )
    # Florence 2 biasanya mengembalikan dict dengan key TASK, mis. {"<CAPTION>": ["..."]}
    caption_list = parsed.get(TASK, [])
    return caption_list[0] if caption_list else ""

st.set_page_config(page_title="Indonesian Food Captioning", page_icon="🍜", layout="centered")
st.title("🍜 Indonesian Food Captioning (Florence 2)")
st.caption("Model: rzyuanda/indonesianfoodvlm-epoch9 • Upload gambar makanan, lalu dapatkan caption dalam Bahasa Indonesia.")

model, processor, device = load_model()

with st.sidebar:
    st.subheader("Pengaturan")
    max_new_tokens = st.slider("max_new_tokens", 8, 256, 64, 8)
    st.write(f"Device: **{device}**")

uploaded = st.file_uploader("Upload gambar (.jpg/.jpeg/.png)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Gambar yang diunggah", use_column_width=True)

    with st.spinner("Menghasilkan caption..."):
        try:
            caption = generate_caption(model, processor, device, image, max_new_tokens=max_new_tokens)
            if caption.strip():
                st.success("Caption berhasil dibuat:")
                st.markdown(f"### 📝 {caption}")
            else:
                st.warning("Tidak ada caption yang dihasilkan. Coba ubah parameter atau gambar lain.")
        except Exception as e:
            st.error(f"Terjadi kesalahan saat membuat caption: {e}")
else:
    st.info("Silakan unggah gambar untuk memulai.")
