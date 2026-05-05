from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
import pandas as pd
from dotenv import load_dotenv
import gradio as gr

from Top_category import predict_category_topk

# Load biến môi trường từ file .env nếu có
load_dotenv()

# Thiết lập đường dẫn
PERSIST_DIR = "embedding/chroma_db_books"
DATA_PATH = "data/data_clean.csv"

# Khởi tạo embedding và vector store
embedding = OpenAIEmbeddings()
db_books = Chroma(
    persist_directory=PERSIST_DIR,
    embedding_function=embedding
)

# Load thông tin sách
books_df = pd.read_csv(DATA_PATH)

# Làm sạch cột giá
books_df["Giá gốc (int)"] = (
    books_df["Giá gốc"].astype(str)
    .str.replace(r"[^\d]", "", regex=True)
    .replace("", "0")
    .astype(float)
)

books_df["Ảnh800"] = books_df["Ảnh"].fillna("cover-not-found.jpg")

# Format kết quả cho Gallery

def format_for_gallery(df: pd.DataFrame) -> tuple:
    gallery_items = []
    book_data = []
    for _, row in df.iterrows():
        # Caption
        authors = row["Tác giả"]
        if isinstance(authors, str):
            parts = authors.split(", ")
            if len(parts) == 2:
                author_str = f"{parts[0]} và {parts[1]}"
            elif len(parts) > 2:
                author_str = f"{', '.join(parts[:-1])}, và {parts[-1]}"
            else:
                author_str = authors
        else:
            author_str = ""

        caption = f"💰 {row['Giá gốc']}  📌 {row['Tên sách']}"
        gallery_items.append((row["Ảnh800"], caption))

        book_data.append({
            "Ảnh": row["Ảnh800"],
            "Tên sách": row["Tên sách"],
            "Tác giả": row["Tác giả"],
            "NXB": row["NXB"],
            "Năm": row["Năm XB"],
            "Giá": row["Giá gốc"],
            "Tóm tắt": row["Tóm tắt"],
            "URL": row["URL"]
        })
    return gallery_items, book_data

# Lọc kết quả dựa trên thể loại và giá
def filter_existing_results(query, book_df, max_price):
    if book_df is None or book_df.empty or not query:
        return [], []

    top_categories = predict_category_topk(query, top_k=3)
    book_df = book_df[book_df["Danh mục cấp 2"].isin(top_categories)]

    book_df = book_df[book_df["Giá gốc (int)"] <= max_price].head(100)
    return format_for_gallery(book_df)

# 
def filter_and_reset_detail(query, book_df, max_price):
    gallery_items, book_data = filter_existing_results(query, book_df, max_price)

    # Reset chi tiết sách
    return (
        gallery_items,
        book_data,
        None, "", "", "", "", "", "",  # selected_image, title, author, ...
        *[gr.update(visible=False)] * 9
    )

# Truy vấn khi có mô tả mới
def search_with_new_query(query, max_price):
    if not query:
        return [], query, pd.DataFrame(), [], None, "", "", "", "", "", "", "", *[gr.update(visible=False)] * 8

    top_categories = predict_category_topk(query, top_k=3)
    results = db_books.similarity_search(query, k=100)

    retrieved = []
    for doc in results:
        book_id = doc.page_content.split()[0].strip()
        matched = books_df[books_df["ID"].astype(str) == book_id]
        if not matched.empty:
            retrieved.append(matched)

    if not retrieved:
        return [], query, pd.DataFrame(), [], None, "", "", "", "", "", "", "", *[gr.update(visible=False)] * 8

    book_df = pd.concat(retrieved).drop_duplicates("ID").reset_index(drop=True)
    gallery_items, book_data = filter_existing_results(query, book_df, max_price)

    return gallery_items, query, book_df, book_data, None, "", "", "", "", "", "", "", *[gr.update(visible=False)] * 8

# Hiển thị chi tiết sách

def show_book_detail(evt: gr.SelectData, books):
    idx = evt.index
    if books is None or idx >= len(books):
        return (None, "", "", "", "", "", "", "") + (gr.update(visible=False),) * 8

    book = books[idx]
    return (
        book["Ảnh"],
        book["Tên sách"],
        book["Tác giả"],
        book["NXB"],
        str(book["Năm"]),
        book["Giá"],
        book["Tóm tắt"],
        f"[🔗 Mua sách tại đây]({book['URL']})",
        *[gr.update(visible=True)] * 8
    )

# ======= Giao diện Gradio ======= #
with gr.Blocks(theme=gr.themes.Glass()) as dashboard:
    gr.Markdown("# 📚 HỆ THỐNG ĐỀ XUẤT SÁCH THÔNG MINH")

    with gr.Row():
        user_query = gr.Textbox(label="Mô tả", placeholder="Tôi muốn phát triển bản thân")
        price_slider = gr.Slider(0, 1_000_000, 1_000_000, step=10000, label="Giá tối đa (VNĐ)")
        search_button = gr.Button("🔍 Tìm kiếm")

    gr.Markdown("## 📘 Danh sách gợi ý:")
    output = gr.Gallery(columns=5)

    gr.Markdown("## 📘 Thông tin chi tiết: ")
    with gr.Row():
        selected_image = gr.Image(label="Ảnh bìa", type="filepath", visible=False)
        with gr.Column():
            selected_title = gr.Textbox(label="📌 Tên sách", interactive=False, visible=False)
            selected_author = gr.Textbox(label="👤 Tác giả", interactive=False, visible=False)
            selected_publisher = gr.Textbox(label="🏢 Nhà xuất bản", interactive=False, visible=False)
            selected_year = gr.Textbox(label="📅 Năm xuất bản", interactive=False, visible=False)
            selected_price = gr.Textbox(label="💰 Giá gốc", interactive=False, visible=False)
            selected_summary = gr.Textbox(label="📝 Tóm tắt", interactive=False, visible=False)
            selected_link = gr.Markdown(visible=False)

    # Trạng thái
    query_state = gr.State()
    retrieved_books_state = gr.State()
    book_data_state = gr.State()

    search_button.click(
        fn=search_with_new_query,
        inputs=[user_query, price_slider],
        outputs=[
            output,
            query_state,
            retrieved_books_state,
            book_data_state,
            selected_image,
            selected_title,
            selected_author,
            selected_publisher,
            selected_year,
            selected_price,
            selected_summary,
            selected_link,
            selected_image,
            selected_title,
            selected_author,
            selected_publisher,
            selected_year,
            selected_price,
            selected_summary,
            selected_link,
        ]
    )

    price_slider.change(
        fn=filter_and_reset_detail,
        inputs=[query_state, retrieved_books_state, price_slider],
        outputs=[
            output,
            book_data_state,
            selected_image,
            selected_title,
            selected_author,
            selected_publisher,
            selected_year,
            selected_price,
            selected_summary,
            selected_link,
            selected_image,
            selected_title,
            selected_author,
            selected_publisher,
            selected_year,
            selected_price,
            selected_summary,
            selected_link,
        ]
    )

    output.select(
        fn=show_book_detail,
        inputs=[book_data_state],
        outputs=[
            selected_image,
            selected_title,
            selected_author,
            selected_publisher,
            selected_year,
            selected_price,
            selected_summary,
            selected_link,
            selected_image,
            selected_title,
            selected_author,
            selected_publisher,
            selected_year,
            selected_price,
            selected_summary,
            selected_link,
        ]
    )

if __name__ == "__main__":
    dashboard.launch()