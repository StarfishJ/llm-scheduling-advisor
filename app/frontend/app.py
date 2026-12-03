# Front end (Streamlit, owner: Yifan Tian). Start the predictor and scheduler services first (zsh app/run_all.sh starts all three), then:  .venv/bin/streamlit run app/frontend/app.py
import streamlit as st

st.set_page_config(page_title="LLM Scheduling Advisor", layout="wide")
from common import ensure_backends
ensure_backends()   # starts the predictor and scheduler services if they are not running (e.g. on Streamlit Community Cloud)
# compact sidebar: small section titles, less padding, tighter gaps, so all controls fit on one screen
st.markdown("""<style>
[data-testid="stSidebarHeader"] {padding: 0.5rem 1rem 0; height: 2rem;}
[data-testid="stSidebarUserContent"] {padding-top: 0;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0.55rem;}
.side-title {font-weight: 700; font-size: 0.95rem; margin: 0.5rem 0 0.15rem; line-height: 1.3;}
/* top navigation: larger links, the current page as a blue pill, less empty space above the page title */
[data-testid="stTopNavLink"] {padding: 0.35rem 0.9rem; border-radius: 999px;}
[data-testid="stTopNavLink"] p {font-size: 1rem;}
[data-testid="stTopNavLink"][aria-current="page"] {background: rgba(42, 120, 214, 0.12);}
[data-testid="stTopNavLink"][aria-current="page"] p, [data-testid="stTopNavLink"][aria-current="page"] span {color: #2a78d6; font-weight: 600;}
[data-testid="stMainBlockContainer"] {padding-top: 4.5rem;}
</style>""", unsafe_allow_html=True)
st.logo(str(__import__("pathlib").Path(__file__).with_name("logo.svg")), size="large")
pages = [st.Page("prompt_page.py", title="Analyze a prompt", icon=":material/edit_note:", default=True),
         st.Page("scheduler_page.py", title="Scheduling advisor", icon=":material/tune:")]
st.navigation(pages, position="top").run()
