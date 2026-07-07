"""
Multi-table pipeline (single-file Streamlit)
==========================================

Tables used (must already exist in JamAI Base):
- x_ray      : input column -> image (file); output columns -> description (Text), diagonois (Text)
- audio_feed : input column -> audio (Audio/file); output column  -> transcription (Text)
- combined   : input columns -> audio_trans (Text), trans (Text); output column -> verdict (Text)

What this app does
------------------
1) Uploads an X-ray image and an audio file to JamAI Base.
2) Adds a row to **x_ray** to get the X-ray **description** (used as summary) and **diagonois**.
3) Adds a row to **audio_feed** to get **transcription**.
4) Adds a row to **combined** using:
   - audio_trans = transcription (from step 3)
   - trans = description + diagonois (from step 2)
5) Displays: the X-ray image preview, the X-ray summary (description), and the final **verdict** (streamed live).

Notes
-----
- Column IDs are **case-sensitive**. Adjust them in the sidebar if your IDs differ.
- This demo is for research/testing. Not medical advice.

Run locally
-----------
    pip install streamlit jamaibase
    streamlit run app.py
"""

from __future__ import annotations
import os
import tempfile
from typing import Optional, Dict, Any

import streamlit as st
from jamaibase import JamAI, types as t

# ==============================
# Configuration (edit defaults here)
# ==============================
PROJECT_ID = "proj_dfb598ea00dc3d0b7f4e4436"
PAT = "jamai_pat_599685b70be288c38d0f8b4af27b35ec0dcbd81b6a2ba776"

X_RAY_TABLE_ID = "xray"
AUDIO_FEED_TABLE_ID = "audi_feed"
COMBINED_TABLE_ID = "combined"

# Column IDs (change here if your schema uses different names/casing)
X_RAY_IMAGE_COL = "xray"        # file input
X_RAY_DESC_COL = "description"    # text output (used as summary)
X_RAY_DIAG_COL = "diagnosis"      # text output (intentional spelling per prompt)

AUDIO_INPUT_COL = "doc_notes"         # audio/file input
AUDIO_TRANS_OUT_COL = "transciption"  # text output

COMBINED_AUDIO_INPUT_COL = "xray"  # text input
COMBINED_TRANS_INPUT_COL = "audio_trans"   # text input
COMBINED_PATIENT_INFO_COL = "patient_info"  # third text input
COMBINED_VERDICT_COL = "summary"     # text output

st.set_page_config(page_title="🩻🔊 X-ray + Audio → Verdict", page_icon="🩻", layout="wide")

# ==============================
# Helpers
# ==============================

def get_client() -> JamAI:
    """Create JamAI client using constants above."""
    if not PROJECT_ID or not PAT:
        raise RuntimeError("Please set PROJECT_ID and PAT at the top of this file.")
    return JamAI(project_id=PROJECT_ID, token=PAT)


def _upload_file(client: JamAI, uploaded_file) -> Optional[str]:
    """Upload a file to JamAI and return its URI. Returns None if nothing uploaded."""
    if not uploaded_file:
        return None
    suffix = os.path.splitext(uploaded_file.name)[1] or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    try:
        resp = client.file.upload_file(tmp_path)
        return getattr(resp, "uri", None)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def _safe_text(cell: Any) -> str:
    try:
        return getattr(cell, "text", "") or ""
    except Exception:
        return ""


def run_xray(client: JamAI, image_uri: str) -> Dict[str, str]:
    """Send the X-ray image to the x_ray table and get description/diagonois."""
    req = t.MultiRowAddRequest(
        table_id=X_RAY_TABLE_ID,
        data=[{X_RAY_IMAGE_COL: image_uri}],
        stream=False,
    )
    res = client.table.add_table_rows(t.TableType.ACTION, req)
    row0 = res.rows[0] if getattr(res, "rows", None) else None
    cols = getattr(row0, "columns", {}) if row0 else {}
    description = _safe_text(cols.get(X_RAY_DESC_COL))
    diagonois = _safe_text(cols.get(X_RAY_DIAG_COL))
    return {"description": description, "diagonois": diagonois}


def run_audio_feed(client: JamAI, audio_uri: str) -> str:
    """Send the audio file to the audio_feed table and get transcription text."""
    req = t.MultiRowAddRequest(
        table_id=AUDIO_FEED_TABLE_ID,
        data=[{AUDIO_INPUT_COL: audio_uri}],
        stream=False,
    )
    res = client.table.add_table_rows(t.TableType.ACTION, req)
    row0 = res.rows[0] if getattr(res, "rows", None) else None
    cols = getattr(row0, "columns", {}) if row0 else {}
    return _safe_text(cols.get(AUDIO_TRANS_OUT_COL))


def run_combined(client: JamAI, *, audio_text: str, trans_text: str, patient_info: str, stream: bool = True) -> str:
    """Send merged inputs to combined table and return the final verdict (streams live)."""
    verdict_placeholder = st.empty()
    req = t.MultiRowAddRequest(
        table_id=COMBINED_TABLE_ID,
        data=[{
            COMBINED_AUDIO_INPUT_COL: audio_text,
            COMBINED_TRANS_INPUT_COL: trans_text,
            COMBINED_PATIENT_INFO_COL: patient_info,
        }],
        stream=stream,
    )

    if stream:
        verdict_accum = ""
        for chunk in client.table.add_table_rows(t.TableType.ACTION, req):
            # Stream LLM tokens only for the verdict output column
            name = getattr(chunk, "output_column_name", None)
            text = getattr(chunk, "text", "")
            if name == COMBINED_VERDICT_COL and text:
                verdict_accum += text
                verdict_placeholder.markdown(f"### Verdict\n{verdict_accum}")
        # Fetch final answer to ensure completeness
        final = client.table.add_table_rows(
            t.TableType.ACTION,
            t.MultiRowAddRequest(
                table_id=COMBINED_TABLE_ID,
                data=[{
            COMBINED_AUDIO_INPUT_COL: audio_text,
            COMBINED_TRANS_INPUT_COL: trans_text,
            COMBINED_PATIENT_INFO_COL: patient_info,
        }],
                stream=False,
            ),
        )
        row0 = final.rows[0] if getattr(final, "rows", None) else None
        cols = getattr(row0, "columns", {}) if row0 else {}
        return _safe_text(cols.get(COMBINED_VERDICT_COL))

    # Non-stream path
    res = client.table.add_table_rows(t.TableType.ACTION, req)
    row0 = res.rows[0] if getattr(res, "rows", None) else None
    cols = getattr(row0, "columns", {}) if row0 else {}
    return _safe_text(cols.get(COMBINED_VERDICT_COL))


# ==============================
# UI
# ==============================

st.title("🩻 + 🔊 Multi‑modal Verdict (Demo)")
st.caption("This demo chains three JamAI Action Tables to generate a final verdict from X‑ray + audio.")
st.info("Educational demo only — not medical advice.")

with st.sidebar:
    st.subheader("Settings")
    st.text_input("Project ID", value=PROJECT_ID, key="project_id")
    st.text_input("PAT", value=PAT, key="pat", type="password")
    st.text_input("X-ray table ID", value=X_RAY_TABLE_ID, key="xray_table")
    st.text_input("Audio table ID", value=AUDIO_FEED_TABLE_ID, key="audio_table")
    st.text_input("Combined table ID", value=COMBINED_TABLE_ID, key="combined_table")
    with st.expander("Column IDs (advanced)"):
        st.text_input("X-ray image col", value=X_RAY_IMAGE_COL, key="xray_img_col")
        st.text_input("X-ray description col", value=X_RAY_DESC_COL, key="xray_desc_col")
        st.text_input("X-ray diagonois col", value=X_RAY_DIAG_COL, key="xray_diag_col")
        st.text_input("Audio input col", value=AUDIO_INPUT_COL, key="audio_in_col")
        st.text_input("Audio transcription col", value=AUDIO_TRANS_OUT_COL, key="audio_trans_col")
        st.text_input("Combined audio_trans col", value=COMBINED_AUDIO_INPUT_COL, key="cmb_audio_col")
        st.text_input("Combined trans col", value=COMBINED_TRANS_INPUT_COL, key="cmb_trans_col")
        st.text_input("Combined patient info col", value=COMBINED_PATIENT_INFO_COL, key="cmb_patient_col")
        st.text_input("Combined verdict col", value=COMBINED_VERDICT_COL, key="cmb_verdict_col")

# Apply any temporary overrides
PROJECT_ID = st.session_state.get("project_id", PROJECT_ID)
PAT = st.session_state.get("pat", PAT)
X_RAY_TABLE_ID = st.session_state.get("xray_table", X_RAY_TABLE_ID)
AUDIO_FEED_TABLE_ID = st.session_state.get("audio_table", AUDIO_FEED_TABLE_ID)
COMBINED_TABLE_ID = st.session_state.get("combined_table", COMBINED_TABLE_ID)
X_RAY_IMAGE_COL = st.session_state.get("xray_img_col", X_RAY_IMAGE_COL)
X_RAY_DESC_COL = st.session_state.get("xray_desc_col", X_RAY_DESC_COL)
X_RAY_DIAG_COL = st.session_state.get("xray_diag_col", X_RAY_DIAG_COL)
AUDIO_INPUT_COL = st.session_state.get("audio_in_col", AUDIO_INPUT_COL)
AUDIO_TRANS_OUT_COL = st.session_state.get("audio_trans_col", AUDIO_TRANS_OUT_COL)
COMBINED_AUDIO_INPUT_COL = st.session_state.get("cmb_audio_col", COMBINED_AUDIO_INPUT_COL)
COMBINED_TRANS_INPUT_COL = st.session_state.get("cmb_trans_col", COMBINED_TRANS_INPUT_COL)
COMBINED_PATIENT_INFO_COL = st.session_state.get("cmb_patient_col", COMBINED_PATIENT_INFO_COL)
COMBINED_VERDICT_COL = st.session_state.get("cmb_verdict_col", COMBINED_VERDICT_COL)

# Client
try:
    client = get_client()
except Exception as e:
    st.error(f"Config error: {e}")
    st.stop()

left, right = st.columns(2)

with left:
    st.subheader("1) Upload X‑ray image")
    xray_file = st.file_uploader("X‑ray image", type=["jpg","jpeg","png","webp","gif"], key="xray_upl")
    if xray_file:
        st.image(xray_file, caption="Preview: uploaded X‑ray", use_column_width=True)

with right:
    st.subheader("2) Upload audio")
    audio_file = st.file_uploader("Audio file", type=["mp3","wav","m4a","ogg"], key="audio_upl")
    if audio_file:
        st.audio(audio_file)

st.subheader("3) Patient information")
patient_info = st.text_area(
    "Patient information / clinical note",
    placeholder="Example: 65-year-old male with chest pain and shortness of breath",
    key="patient_info",
)

run = st.button("Run end‑to‑end", type="primary")

# Output holders
summary_box = st.empty()
verdict_box = st.empty()

if run:
    if not xray_file or not audio_file or not patient_info.strip():
        st.warning("Please provide all 3 inputs: X-ray image, audio file, and patient information.")
        st.stop()

    with st.spinner("Uploading & processing X‑ray…"):
        x_uri = _upload_file(client, xray_file)
        x_out = run_xray(client, x_uri)
        x_summary = x_out.get("description", "")
        x_diag = x_out.get("diagonois", "")
        summary_box.markdown(f"### X‑ray Summary\n{x_summary}")

    with st.spinner("Uploading & transcribing audio…"):
        a_uri = _upload_file(client, audio_file)
        transcription = run_audio_feed(client, a_uri)

    # Combine for the final table
    combined_trans = (x_summary or "")
    if x_diag:
        combined_trans += f"\n\nDiagnosis: {x_diag}"

    with st.spinner("Generating final verdict…"):
        verdict = run_combined(
            client,
            audio_text=transcription,
            trans_text=combined_trans,
            patient_info=patient_info,
            stream=True,
        )
        verdict_box.markdown(f"### Verdict\n{verdict}")

    # Save result
    st.download_button(
        "Download report (.txt)",
        file_name="xray_audio_verdict.txt",
        mime="text/plain",
        data=(
            "# X‑ray + Audio Verdict\n\n"
            f"X‑ray summary: {x_summary}\n"
            f"X‑ray diagnosis: {x_diag}\n\n"
            f"Patient information: {patient_info}\n\n"
            f"Audio transcription: {transcription}\n\n"
            f"Final verdict: {verdict}\n"
        ),
    )
