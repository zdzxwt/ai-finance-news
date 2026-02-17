import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import akshare as ak

# ================= 1. 配置与样式 =================
st.set_page_config(
    page_title="AI 财经挖掘终端",
    page_icon="📈",
    layout="wide"
)

# 隐藏 Streamlit 默认页眉页脚，让它更像小程序
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stButton>button {width: 100%; border-radius: 5px;}
    </style>
    """, unsafe_allow_html=True)

# ================= 2. 数据获取层 =================
@st.cache_data(ttl=300) # 缓存5分钟，防止频繁抓取被封IP
def get_news_data():
    try:
        df = ak.stock_info_global_cls()
        return df
    except Exception as e:
        st.error(f"数据获取失败: {e}")
        return None

# ================= 3. 核心逻辑 =================
def app():
    st.title("🤖 AI 新闻概念挖掘")
    
    # 这里填入你申请的智谱 API Key
    api_key = "0471...5ed8" # 请确保此处填入完整的 Key
    
    news_df = get_news_data()
    
    if news_df is None or news_df.empty:
        st.warning("正在努力加载实时新闻，请稍候...")
        return

    if 'selected_idx' not in st.session_state:
        st.session_state.selected_idx = 0

    # 布局：左侧新闻流，右侧详情分析
    col_list, col_detail = st.columns([4, 6])

    with col_list:
        st.subheader("📰 实时简讯")
        # 仅显示最近的 15 条新闻
        for idx, row in news_df.head(15).iterrows():
            is_selected = (idx == st.session_state.selected_idx)
            btn_label = f"{'▶ ' if is_selected else ''}{row['标题']}"
            
            if st.button(btn_label, key=f"news_{idx}"):
                st.session_state.selected_idx = idx
                st.rerun()

    with col_detail:
        current_news = news_df.iloc[st.session_state.selected_idx]
        
        # 新闻卡片
        with st.container(border=True):
            st.markdown(f"### {current_news['标题']}")
            st.caption(f"发布时间: {current_news['发布日期']} {current_news['发布时间']}")
            st.write(current_news['内容'])

        # AI 分析区域
        st.write("---")
        if st.button("✨ 深度挖掘概念个股", type="primary"):
            with st.spinner("GLM-4 正在分析逻辑链条..."):
                try:
                    llm = ChatOpenAI(
                        api_key=api_key,
                        base_url="https://open.bigmodel.cn/api/paas/v4/",
                        model="glm-4-flash",
                        temperature=0.2
                    )
                    
                    prompt = ChatPromptTemplate.from_messages([
                        ("system", "你是一位专业的财经分析师。请根据新闻内容，识别核心产业链概念，并列出3只相关的A股/港股龙头标的及其逻辑。请使用表格或清晰的列表格式。"),
                        ("user", "标题: {title}\n内容: {content}")
                    ])
                    
                    chain = prompt | llm | StrOutputParser()
                    result = chain.invoke({
                        "title": current_news['标题'],
                        "content": current_news['内容']
                    })
                    
                    st.success("分析完成")
                    st.markdown(result)
                    
                except Exception as e:
                    st.error(f"分析出错: {e}")

if __name__ == "__main__":
    app()

