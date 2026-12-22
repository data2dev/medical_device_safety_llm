"""The Phase 5 app: similar-event search and the trend view. Needs `make api` running.

make api   # terminal 1
make app   # terminal 2
"""

import streamlit as st

st.set_page_config(page_title="Device event signals", layout="wide")
st.navigation(
    [
        st.Page("search_app.py", title="Similar events", default=True),
        st.Page("trends_app.py", title="Trends", url_path="trends"),
    ]
).run()
