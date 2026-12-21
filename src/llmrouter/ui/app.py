"""Streamlit entry point: ``streamlit run src/llmrouter/ui/app.py``.

The Router API must be running (``python -m llmrouter.api --config configs/serving/app.yaml``);
its URL is ``ui.api_url`` of the config named by ``LLMROUTER_CONFIG``
(default ``configs/serving/app.yaml``).
"""

from __future__ import annotations

import streamlit as st

from llmrouter.ui import pages


def main() -> None:
    st.set_page_config(page_title="llm-router", page_icon="🔀", layout="wide")
    navigation = st.navigation(
        [
            st.Page(pages.chat_page, title="Chat", icon="💬", url_path="chat", default=True),
            st.Page(pages.config_page, title="Cấu hình vai trò", icon="⚙️", url_path="config"),
            st.Page(pages.library_page, title="Thư viện model", icon="📚", url_path="library"),
            st.Page(pages.stats_page, title="Thống kê", icon="📊", url_path="stats"),
        ]
    )
    navigation.run()


main()
