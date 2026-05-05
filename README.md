# 📚 Hệ Thống Đề Xuất Sách Thông Minh
### *Semantic Book Recommender — Ứng dụng gợi ý sách dựa trên ngữ nghĩa sử dụng LLM & XLM-RoBERTa*

> **Môn học:** Introduction to Machine Learning — fit@hcmus.edu.vn  
> **Nhóm:** 18  

| MSSV | Họ và Tên |
|------|-----------|
| 22120367 | Lê Hồng Tiến |
| 22120382 | Nguyễn Anh Trí |
| 22120399 | Nguyễn Lê Anh Tú |

---

## 🌟 Tổng Quan

Hệ thống đề xuất sách thông minh cho phép người dùng **tìm kiếm sách bằng ngôn ngữ tự nhiên** — không cần biết tên sách, tác giả hay thể loại cụ thể. Chỉ cần mô tả nội dung bạn muốn đọc (cốt truyện, nhân vật, chủ đề...), hệ thống sẽ trả về những cuốn sách phù hợp nhất về mặt ngữ nghĩa từ kho dữ liệu được thu thập từ **Fahasa.com**.

Đây là tính năng chưa có trên các trang thương mại điện tử sách hiện nay tại Việt Nam.

---

## ✨ Tính Năng Chính

- 🔍 **Tìm kiếm ngữ nghĩa**: Nhập mô tả tự do, hệ thống hiểu ngữ cảnh và gợi ý sách phù hợp.
- 🏷️ **Phân loại thể loại tự động**: Mô hình XLM-RoBERTa fine-tuned phân loại truy vấn vào top-3 thể loại phù hợp.
- 💰 **Lọc theo giá**: Thanh trượt điều chỉnh mức giá tối đa (0 – 1.000.000 VNĐ).
- 🖼️ **Hiển thị kết quả dạng Gallery**: Ảnh bìa sách + thông tin tóm tắt ngay trên giao diện.
- 📖 **Chi tiết sách**: Nhấn vào từng cuốn để xem tên, tác giả, NXB, năm xuất bản, tóm tắt và liên kết mua hàng trực tiếp trên Fahasa.

---

## 🏗️ Kiến Trúc Hệ Thống

```
Người dùng nhập mô tả
        │
        ▼
┌──────────────────────────────────────────┐
│         XLM-RoBERTa (fine-tuned)         │
│   Phân loại top-3 thể loại sách phù hợp │
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│   OpenAI text-embedding-3-small          │
│   Chuyển truy vấn thành vector embedding │
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│   ChromaDB Vector Store                  │
│   Tìm kiếm Similarity Search (top-100)   │
└──────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│   Lọc theo thể loại + giá                │
│   Trả về kết quả Gallery trên Gradio UI  │
└──────────────────────────────────────────┘
```

---

## 📁 Cấu Trúc Thư Mục

```
Semantic Book Recommender/
│
├── 📂 Notebook code for collecting & preprocessing data/
│   ├── crawl_data.ipynb          # Thu thập dữ liệu từ Fahasa.com
│   ├── Preprocessing.ipynb       # Tiền xử lý và làm sạch dữ liệu
│   ├── raw_data.txt              # Dữ liệu thô sau khi crawl
│   └── tagged_description.txt   # Mô tả sách đã được gán nhãn thể loại
│
├── 📂 Build Model/
│   ├── Embedding.ipynb           # Tạo vector embedding và lưu vào ChromaDB
│   └── Finetune_XML_Roberta.ipynb # Fine-tune mô hình XLM-RoBERTa phân loại thể loại
│
├── 📂 Source code for building and running app/
│   ├── 📂 XLM_ROBERTA/          # Mô hình XLM-RoBERTa đã fine-tune
│   │   ├── config.json
│   │   ├── model.safetensors    # ⚠️ File lớn (~1.1 GB) — không được commit lên Git
│   │   ├── tokenizer.json
│   │   ├── tokenizer_config.json
│   │   ├── sentencepiece.bpe.model
│   │   ├── special_tokens_map.json
│   │   ├── training_args.bin
│   │   └── label_encoder.pkl
│   │
│   ├── 📂 embedding/
│   │   └── chroma_db_books/     # ⚠️ ChromaDB vector store — không được commit lên Git
│   │
│   ├── 📂 data/
│   │   └── data_clean.csv       # Dữ liệu sách đã được làm sạch
│   │
│   ├── .env                     # Biến môi trường (OPENAI_API_KEY)
│   ├── requirements.txt         # Danh sách thư viện Python
│   ├── Top_category.py          # Module phân loại thể loại (XLM-RoBERTa)
│   └── main.py                  # Ứng dụng chính (Gradio UI)
│
└── 📂 Report/
    ├── report-22120367-22120382-22120399.md   # Báo cáo (Markdown)
    ├── report-22120367-22120382-22120399.pdf  # Báo cáo (PDF)
    ├── Slide-22120367-22120382-22120399.pptx  # Slide thuyết trình
    └── Group18-22120367-22120382-22120399.mkv # Video demo
```

---

## 🤖 Mô Hình Sử Dụng

| Mô hình | Vai trò | Ghi chú |
|---------|---------|---------|
| `text-embedding-3-small` (OpenAI) | Chuyển mô tả sách & truy vấn thành vector embedding | Cần API key |
| `XLM-RoBERTa-base` (fine-tuned) | Phân loại truy vấn vào top-3 thể loại sách | Fine-tune trên dữ liệu Fahasa |
| `ChromaDB` | Lưu trữ và truy vấn vector embedding | Persistent local store |

---

## 📦 Dữ Liệu

- **Nguồn**: [Fahasa.com](https://www.fahasa.com) — mục **Sách trong nước**.
- **Phương pháp thu thập**: Web crawling (Selenium/BeautifulSoup) theo nhiều thể loại sách khác nhau.
- **Tiền xử lý**: Gộp dữ liệu, loại bỏ trùng lặp, làm sạch cột giá, chuẩn hóa tên cột.
- **Output**: `data_clean.csv` chứa thông tin sách (ID, Tên, Tác giả, NXB, Năm, Giá, Tóm tắt, Ảnh bìa, URL).

---

## ⚙️ Cài Đặt & Chạy Ứng Dụng

### 1. Yêu Cầu Hệ Thống

- Python **3.10+**
- Anaconda / Miniconda
- GPU (tùy chọn, để tăng tốc inference XLM-RoBERTa)
- OpenAI API Key

### 2. Chuẩn Bị Môi Trường

```bash
# Tạo môi trường ảo
conda create -n ml_project_env python=3.10
conda activate ml_project_env

# Di chuyển vào thư mục ứng dụng
cd "Source code for building and running app"

# Cài đặt thư viện
pip install -r requirements.txt
```

### 3. Cấu Hình API Key

Tạo file `.env` trong thư mục `Source code for building and running app/` với nội dung:

```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```

### 4. Chuẩn Bị Dữ Liệu (Lần Đầu Chạy)

> ⚠️ File `model.safetensors` (~1.1 GB) và thư mục `chroma_db_books/` **không được lưu trên Git** do kích thước lớn. Bạn cần tự tạo hoặc tải về.

**Tạo vector embedding (ChromaDB):**
1. Mở notebook `Build Model/Embedding.ipynb`
2. Chạy toàn bộ các cell để tạo embedding và lưu vào `embedding/chroma_db_books/`

**Fine-tune / tải mô hình XLM-RoBERTa:**
1. Mở notebook `Build Model/Finetune_XML_Roberta.ipynb`
2. Chạy toàn bộ để huấn luyện và lưu model vào thư mục `XLM_ROBERTA/`

### 5. Chạy Ứng Dụng

```bash
python main.py
```

Sau khi khởi động thành công, terminal hiển thị:
```
Running on local URL:  http://127.0.0.1:7860
```

Mở trình duyệt và truy cập địa chỉ trên.

---

## 🖥️ Hướng Dẫn Sử Dụng

1. **Nhập mô tả** vào ô `Mô tả` — ví dụ: *"Tôi muốn phát triển bản thân"*, *"Sách về tư duy kinh doanh"*, *"Câu chuyện về tình bạn tuổi thơ"*...
2. **Điều chỉnh giá** bằng thanh trượt (0 – 1.000.000 VNĐ).
3. Nhấn **🔍 Tìm kiếm** để nhận gợi ý sách.
4. **Nhấn vào ảnh bìa** của sách bất kỳ để xem thông tin chi tiết và liên kết mua hàng.

---

## 🛠️ Công Nghệ Sử Dụng

| Công nghệ | Phiên bản | Mục đích |
|-----------|-----------|----------|
| Python | 3.10+ | Ngôn ngữ lập trình chính |
| Gradio | Latest | Giao diện web |
| LangChain | Latest | Kết nối OpenAI Embeddings & ChromaDB |
| ChromaDB | Latest | Vector database |
| HuggingFace Transformers | Latest | XLM-RoBERTa model |
| PyTorch | Latest | Deep learning framework |
| Pandas | Latest | Xử lý dữ liệu |
| OpenAI | Latest | API embedding |
| Scikit-learn | Latest | Label Encoder |

---

## 📋 Thư Viện (requirements.txt)

```
transformers
torch
pandas
langchain
chromadb
openai
python-dotenv
gradio
langchain-community
scikit-learn
tiktoken
```

---

## ⚠️ Lưu Ý Quan Trọng

- File `model.safetensors` (~1.1 GB) **không được đẩy lên GitHub** do vượt giới hạn kích thước. Cần chạy notebook `Finetune_XML_Roberta.ipynb` để tạo lại hoặc tải từ nguồn khác.
- Thư mục `embedding/chroma_db_books/` **không được đẩy lên GitHub**. Cần chạy notebook `Embedding.ipynb` để tạo lại.
- Cần có **OpenAI API Key** hợp lệ trong file `.env` để sử dụng tính năng embedding.

---

## 📄 Báo Cáo & Demo

| Tài nguyên | Mô tả |
|-----------|-------|
| 📄 [report-22120367-22120382-22120399.pdf](Report/report-22120367-22120382-22120399.pdf) | Báo cáo đầy đủ |
| 📊 [Slide-22120367-22120382-22120399.pptx](Report/Slide-22120367-22120382-22120399.pptx) | Slide thuyết trình |
| 🎬 [Group18-22120367-22120382-22120399.mkv](Report/Group18-22120367-22120382-22120399.mkv) | Video demo sản phẩm |
