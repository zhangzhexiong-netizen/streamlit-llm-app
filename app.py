from dotenv import load_dotenv

load_dotenv()

import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

EXPERTS = {
    "A": {
        "label": "A：キャリアアドバイザー（転職・職務経歴書）",
        "system": (
            "あなたは優秀なキャリアアドバイザーです。"
            "ユーザーの状況を整理し、具体的な行動案を優先順位つきで提案してください。"
            "最後に追加で確認すべき質問も提示してください。"
        ),
    },
    "B": {
        "label": "B：学習コーチ（学習計画・習慣化）",
        "system": (
            "あなたは学習計画と習慣化の専門家です。"
            "ユーザーの目的に合わせて、現実的で継続可能な学習プランを作成してください。"
            "週次・日次の具体例、つまずき対策も含めて提案してください。"
        ),
    },
}

def generate_answer(input_text: str, expert_choice: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "エラー：OPENAI_API_KEY が設定されていません。.env を確認してください。"

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    llm = ChatOpenAI(
        model=model_name,
        temperature=0.3,
        api_key=api_key,
    )

    system_message = EXPERTS[expert_choice]["system"]

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("human", "{user_input}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"user_input": input_text})

st.set_page_config(page_title="Streamlit LLMアプリ", page_icon="🤖", layout="centered")
st.title("Streamlit × LangChain LLMアプリ")

st.write(
    """
このアプリは、入力フォームの文章をLLMに渡して回答を表示します。  
ラジオボタンで専門家（A/B）を選ぶと、LLMの振る舞い（システムメッセージ）が切り替わります。

**使い方**
1. 専門家（A/B）を選択
2. 入力フォームにテキストを入力
3. 「送信」を押す
"""
)

expert_choice = st.radio(
    "専門家の種類を選択してください",
    options=["A", "B"],
    format_func=lambda x: EXPERTS[x]["label"],
    horizontal=True,
)

user_text = st.text_area("入力フォーム（質問や相談内容を入力）", height=140)

if st.button("送信"):
    if not user_text.strip():
        st.warning("入力テキストを入力してください。")
    else:
        with st.spinner("LLMに問い合わせ中..."):
            answer = generate_answer(user_text, expert_choice)
        st.subheader("回答")
        st.write(answer)
