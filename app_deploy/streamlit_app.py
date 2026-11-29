"""Entry point for the hosted demo on Streamlit Community Cloud.

Community Cloud uses the full requirements.txt at the repository root.
Prepare shared data/search resources once per server process, then run the
same app.py used locally. Startup preparation makes no Groq calls.

Locally, keep using:  streamlit run app.py
"""
import runpy
import sys
import logging
import gzip
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.Data.ingesta import prepare_notebook_data
from src.config import PRESCRIPTIONS_FILE
from src.main import load_catalogue
from src.Rag.busqueda import load_search_resources


@st.cache_resource(show_spinner=False)
def prepare_demo():
    """Share one successful setup across sessions and Streamlit reruns."""
    catalogue = load_catalogue()
    registrations = sorted(entry.nregistro for entry in catalogue.values() if entry.ficha)
    # Cloud downloads of the official nomenclator can return HTTP 403.
    # Restore the same bundled snapshot instead; normal validation follows.
    snapshot = ROOT / "data" / "demo" / "prescriptions.json.gz"
    if not PRESCRIPTIONS_FILE.exists() and snapshot.exists():
        PRESCRIPTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        temporary = PRESCRIPTIONS_FILE.with_suffix(".json.tmp")
        try:
            temporary.write_bytes(gzip.decompress(snapshot.read_bytes()))
            temporary.replace(PRESCRIPTIONS_FILE)
        finally:
            temporary.unlink(missing_ok=True)
    report = prepare_notebook_data(registrations)
    # Check the collection and load E5 even when an existing index was reused.
    load_search_resources()
    return report


try:
    with st.spinner("Preparing medicine data and search resources. First startup may take several minutes..."):
        preparation = prepare_demo()
except Exception:
    logging.getLogger(__name__).exception("Hosted demo startup preparation failed")
    st.error("Demo setup could not finish. Check the server logs for the failed download or index preparation.")
    if st.button("Retry setup"):
        st.rerun()
    st.stop()

if preparation["still_missing"]:
    st.warning(
        "Some medicines have no prepared source fragments; checks involving them may be incomplete: "
        + ", ".join(preparation["still_missing"])
    )

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
