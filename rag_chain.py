import sys

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, ChatOllama


from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from config import DATA_DIR, OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL ,OLLAMA_EMBEDDING_MODEL


_JP_PROMPT_TEMPLATE = """
以下のコンテキストを参考にして、答えが複数ある場合は必ず箇条書きで日本語で答えてください。コンテキストに情報がない場合は「文書には情報がありません。」と答えてください。

関連文書: {context}

質問: {input}

回答: 
"""


embeddings = OllamaEmbeddings(
    base_url=OLLAMA_BASE_URL,
    model=OLLAMA_EMBEDDING_MODEL,
)

def load_vectorstore():
    """ Load the Chroma vector store from the specified directory."""
    vectorstore = Chroma(
        persist_directory=DATA_DIR / "chroma_db",
        embedding_function=embeddings
    )
    return vectorstore

def get_ollama_llm():
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_CHAT_MODEL,
        temperature=0,  # 回答の一貫性を他の持つ
        max_tokens=2048,
    )


def build_rag_chain(vectorstore=None):

    if not vectorstore:
        vectorstore = load_vectorstore()

    llm = get_ollama_llm()

    # プロンプトテンプレートの定義
    prompt = ChatPromptTemplate.from_messages([
        ("system", _JP_PROMPT_TEMPLATE),
        ("human", "{input}"),
    ])

    # ドキュメント結合用チェインと検索チェインを構築
    retriever = vectorstore.as_retriever()
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return rag_chain

def ask_question(qa_chain, question: str):
    """ get answer from question """
    try:
        result = qa_chain.invoke({"input": question})
        return {
            "answer": result["answer"],
            "source": result["context"],
        }
    except Exception as e:
        print(f"Error occurred: {e}")
        return {"answer": "Sorry, I encountered an error while processing your request.", "source": []}

if __name__ == "__main__":
    # Windows のコンソール既定エンコーディング(cp932)では絵文字等が出力できないため utf-8 に切り替える
    sys.stdout.reconfigure(encoding="utf-8")

    # Example usage

    question = "登場人物について教えてください。"
    rag_chain = build_rag_chain()
    result = ask_question(rag_chain, question)
    print(f"Question: {question}")
    print(f"Answer: {result['answer']}")
