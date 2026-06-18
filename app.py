from pyexpat import model

import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import torch.nn.functional as F

st.set_page_config(
    page_title="AI Görsel Dedektörü",
    page_icon="🧠",
    layout="centered"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}
.main-card {
    background: rgba(255,255,255,0.08);
    padding: 30px;
    border-radius: 25px;
    box-shadow: 0 0 30px rgba(0,0,0,0.35);
    text-align: center;
}
.title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 18px;
}
.result-ai {
    background: #7f1d1d;
    padding: 20px;
    border-radius: 18px;
    font-size: 26px;
    font-weight: bold;
    text-align: center;
}
.result-real {
    background: #14532d;
    padding: 20px;
    border-radius: 18px;
    font-size: 26px;
    font-weight: bold;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model():
    model = models.mobilenet_v3_small()
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    model.load_state_dict(torch.load("best_ai_detector_v2.pth", map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

st.markdown('<div class="title">🧠 AI Görsel Dedektörü</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Yüklediğiniz görselin yapay zekâ üretimi mi yoksa gerçek mi olduğunu analiz eder.</div>', unsafe_allow_html=True)
st.write("")

uploaded_file = st.file_uploader(
    "Bir görsel yükleyin",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Yüklenen Görsel", use_container_width=True)

    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        probs = F.softmax(output, dim=1)[0]

    # ImageFolder sırası genelde alfabetiktir: fake=0, real=1
    fake_prob = probs[0].item() * 100
    real_prob = probs[1].item() * 100

    if fake_prob > real_prob:
        st.markdown(
            f'<div class="result-ai">🤖 Bu görsel %{fake_prob:.2f} ihtimalle AI üretimi</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="result-real">📷 Bu görsel %{real_prob:.2f} ihtimalle gerçek</div>',
            unsafe_allow_html=True
        )

    st.write("")
    st.progress(int(max(fake_prob, real_prob)))

    st.write(f"🤖 AI olma ihtimali: %{fake_prob:.2f}")
    st.write(f"📷 Gerçek olma ihtimali: %{real_prob:.2f}")

    #streamlit run app.py