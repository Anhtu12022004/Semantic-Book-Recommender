# predict_category.py

from transformers import RobertaForSequenceClassification, AutoTokenizer
import torch
import torch.nn.functional as F
import pickle
import os

# ==== Load 1 lần khi file được import ====
MODEL_DIR = "XLM_ROBERTA"  # Đường dẫn thư mục chứa model/tokenizer/label_encoder

device = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ Load mô hình
model = RobertaForSequenceClassification.from_pretrained(MODEL_DIR, use_safetensors=True)
model = model.to(device)
model.eval()  # Đặt chế độ dự đoán

# ✅ Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

# ✅ Load label encoder
with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
    le = pickle.load(f)


# ==== Hàm gọi để dự đoán ====
def predict_category_topk(description: str, top_k: int = 3) -> list[str]:
    inputs = tokenizer(
        description,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=1).squeeze()

    topk_probs, topk_indices = torch.topk(probs, k=top_k)
    topk_labels = le.inverse_transform(topk_indices.cpu().numpy())

    return topk_labels.tolist()
