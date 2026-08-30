import streamlit as st
import hashlib
from loader import load_pdf, split_docs, index_docs
from rag_chain import build_rag_chain, ask_question
from config import PERSIST_DIR, STATIC_DIR

st.set_page_config(
    page_title="社内文書検索·AI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="auto",
)

st.title("社内文書検索·AI")
st.caption("PDF·をアップロードして質問を入力すると·AI·が回答します")

uploaded_file = st. file_uploader(
    "PDFをアップロード",
    type=["pdf"],
    help="最大 10MB 程度まで推奨"
)

def pdf_hash(uploaded_file) -> str:
    """Rturn MD5 hash for an UploadedFile (content-based)"""
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()


if uploaded_file:
    st.success("PDF がアップロードされました!")
    st.write("アップロードされたファイル名:", uploaded_file.name)

    pdf_hash = pdf_hash(uploaded_file)

    if st.session_state.get("pdf_hash") == pdf_hash:
        st.info("既存インデックスを再利用しました")
    else:
        STATIC_DIR.mkdir(parents=True, exist_ok=True)
        save_path = STATIC_DIR / uploaded_file.name
        save_path.write_bytes(uploaded_file.getbuffer())

        with st.spinner("PDF を読み込み中..."):
            try:
                pages = load_pdf(save_path)
                chunks = split_docs(pages, 100, 20)
                db = index_docs(chunks, PERSIST_DIR)

                rag_chain = build_rag_chain(vectorstore=db)
                st.session_state.rag_chain = rag_chain
                st.session_state.pdf_hash = pdf_hash
                st.success("PDF の読み込みとインデックス化が完了しました!")
            except Exception as e:
                st.error(f"PDF·の読み込み中にエラーが発生しました :· {e}")

if "rag_chain" in st.session_state:
    question = st.text_input("質問を入力してください", key="user_question")

    if question:
        with st.spinner("回答を生成中..."):
            try:
                result = ask_question(st.session_state.rag_chain, question)
                answer = result["answer"]
                sources =result ["source"]

                # ·---· 回答を·Markdown·で表示
                st.markdown("#### **回答**")
                st.markdown (answer)

                # 参考文書を Expandersで表示
                st.markdown("#### ** 参考文書 ** ")
                for idx, doc in enumerate(sources, start=1):
                    excerpt = doc.page_content[:300].replace("\n"," ")
                    with st.expander(f"(#{idx})·ソース抜粋(クリックで展開)"):
                        st.markdown(excerpt)
                        #·メタデータ表示
                        meta = doc.metadata
                        if meta:
                            st.caption(f"page: {meta.get ('page', 'N/A' )}")
            except Exception as e:
                st.error(f"回答生成中にエラーが発生しました: {e}")
