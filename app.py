import streamlit as st
import numpy as np
from PIL import Image
from io import BytesIO
from astropy.io import fits
import time

st.set_page_config(
    page_title="SPAR-Net | Astronomical Image Processing",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# A restrained scientific-workstation interface:
# no generated starfield, neon glow, gradients, or remote hero assets.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #0b0d10;
  --surface: #11151a;
  --surface-2: #151a20;
  --line: #29313a;
  --text: #e6e9ed;
  --muted: #9aa4af;
  --accent: #b7c8d8;
  --green: #9bc5aa;
}
.stApp { background: var(--bg); color: var(--text); font-family: 'IBM Plex Sans', sans-serif; }
header[data-testid="stHeader"] { background: rgba(11,13,16,.96); }
.block-container { max-width: 1440px; padding-top: 1.3rem; padding-bottom: 3rem; }
h1,h2,h3,p,label,div { font-family: 'IBM Plex Sans', sans-serif; }
h1,h2,h3 { color: var(--text); letter-spacing: -.02em; }
p, .stMarkdown { color: #c0c7cf; }
small, .stCaption { color: var(--muted) !important; }
hr { border-color: var(--line); }
[data-testid="stFileUploader"], [data-testid="stExpander"],
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 4px;
}
[data-testid="stFileUploader"] { padding: 14px; }
[data-testid="stFileUploader"] section {
  background: #0e1217; border: 1px dashed #46515d; border-radius: 3px;
}
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color: #b5bec8; }
[data-testid="stMetric"] { padding: 12px 15px; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--text); }
.stButton > button, .stDownloadButton > button {
  border-radius: 3px; border: 1px solid #687785; background: #dce3e9;
  color: #111820; font-weight: 600; min-height: 2.65rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #aab8c4; background: #eef2f5; color: #111820;
}
.stSlider [data-baseweb="slider"] { color: #aab9c7; }
[data-testid="stAlert"] { border-radius: 3px; }
.spar-masthead {
  border-bottom: 1px solid var(--line); padding: 0 0 18px; margin-bottom: 28px;
  display: flex; justify-content: space-between; align-items: flex-end; gap: 20px;
}
.spar-wordmark { font-size: 13px; font-weight: 700; letter-spacing: .22em; color: #e7ebef; }
.spar-wordmark span { color: #9eabb8; font-weight: 400; }
.spar-build { color: #89939e; font: 10px 'IBM Plex Mono', monospace; letter-spacing: .08em; text-align: right; }
.spar-eyebrow { color: #9eabb8; font: 10px 'IBM Plex Mono', monospace; letter-spacing: .14em; text-transform: uppercase; margin-bottom: 10px; }
.spar-intro { padding: 8px 0 26px; border-bottom: 1px solid var(--line); margin-bottom: 28px; }
.spar-title { font-size: clamp(36px, 5vw, 58px); line-height: 1.02; font-weight: 600; letter-spacing: -.055em; color: #f0f2f4; margin: 0 0 12px; }
.spar-title span { color: #9eabb8; font-weight: 400; }
.spar-description { color: #aeb7c1; font-size: 15px; max-width: 720px; line-height: 1.65; }
.spar-meta { color: #7f8a96; font: 10px 'IBM Plex Mono', monospace; letter-spacing: .08em; text-transform: uppercase; margin-top: 22px; }
.spar-section {
  color: #aab7c3; font: 10px 'IBM Plex Mono', monospace; letter-spacing: .14em;
  text-transform: uppercase; border-bottom: 1px solid var(--line); padding-bottom: 9px; margin: 28px 0 15px;
}
.spar-step-row { display: flex; gap: 0; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); margin: 0 0 28px; }
.spar-step { flex: 1; padding: 13px 16px 13px 0; margin-right: 18px; border-right: 1px solid var(--line); }
.spar-step:last-child { border-right: 0; margin-right: 0; }
.spar-step b { display: block; color: #d9dfe5; font-size: 13px; font-weight: 600; margin: 4px 0; }
.spar-step small { color: #89939e; font-size: 11px; }
.spar-step-num { color: #8493a1; font: 10px 'IBM Plex Mono', monospace; }
.spar-note { color: #8e99a4; font-size: 12px; line-height: 1.6; }
.spar-footer { border-top: 1px solid var(--line); margin-top: 38px; padding-top: 15px; color: #78838e; font: 10px 'IBM Plex Mono', monospace; letter-spacing: .08em; }
div[data-testid="stImage"] img { border: 1px solid var(--line); border-radius: 2px; }
@media(max-width:760px) {
  .spar-masthead { align-items: flex-start; flex-direction: column; }
  .spar-build { text-align: left; }
  .spar-step-row { flex-direction: column; }
  .spar-step { border-right: 0; border-bottom: 1px solid var(--line); margin: 0; padding: 12px 0; }
  .spar-step:last-child { border-bottom: 0; }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="spar-masthead">
  <div class="spar-wordmark">SPAR-NET <span>/ IMAGE LABORATORY</span></div>
  <div class="spar-build">RESEARCH INTERFACE &nbsp;·&nbsp; BUILD 0.1<br>ASTRONOMICAL IMAGE ANALYSIS</div>
</div>
<div class="spar-intro">
  <div class="spar-eyebrow">Star-Preserving Astronomical Restoration Network</div>
  <div class="spar-title">Image <span>processing</span></div>
  <div class="spar-description">
    Inspect low-light astronomical observations, adjust intensity mapping,
    and compare the original data with a display-enhanced result.
  </div>
  <div class="spar-meta">FITS · FIT · FTS · JPEG · PNG &nbsp;&nbsp; / &nbsp;&nbsp; 2D FITS SUPPORTED</div>
</div>
<div class="spar-step-row">
  <div class="spar-step"><div class="spar-step-num">01 / INPUT</div><b>Load observation</b><small>Open a science frame or image.</small></div>
  <div class="spar-step"><div class="spar-step-num">02 / TRANSFORM</div><b>Map intensity</b><small>Set black point, white point and stretch.</small></div>
  <div class="spar-step"><div class="spar-step-num">03 / REVIEW</div><b>Compare & export</b><small>Inspect output and save the result.</small></div>
</div>
<div class="spar-section">01 — Observation input</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an observation file",
    type=["jpg", "jpeg", "png", "fit", "fits", "fts"],
    help="Supported formats: FITS, FIT, FTS, JPG and PNG. Maximum 200 MB per file."
)

if uploaded_file is None:
    st.markdown("""
    <div class="spar-note">
      No file loaded. Select an observation to begin. FITS files are read from
      the primary HDU; this build currently supports two-dimensional FITS data.
    </div>
    """, unsafe_allow_html=True)
    with st.expander("About this research build"):
        st.markdown("""
        **Available operations**
        - Read 2D astronomical FITS images and RGB photographs.
        - Display selected FITS header metadata.
        - Apply percentile normalization and inverse-hyperbolic-sine (Asinh) stretching.
        - Compare normalized input and stretched output.
        - Export PNG and, for FITS input, FITS output.

        **Scientific scope:** this pipeline performs display enhancement. It does not
        currently perform sensor-noise removal, calibration, reconstruction or AI
        restoration. The experimental Residual U-Net is not connected to this workflow.
        """)
    st.markdown('<div class="spar-footer">SPAR-NET &nbsp; / &nbsp; ASTRONOMICAL IMAGE RESEARCH</div>', unsafe_allow_html=True)
    st.stop()

# Read image
try:
    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()
    is_fits = filename.endswith((".fit", ".fits", ".fts"))
    original_header = None

    if is_fits:
        with fits.open(BytesIO(file_bytes)) as hdul:
            data = hdul[0].data
            if data is None:
                st.error("No image data found in the primary FITS HDU.")
                st.stop()
            source = np.asarray(data, dtype=np.float32)
            original_header = hdul[0].header.copy()
        if source.ndim != 2:
            st.error("This version currently supports 2D FITS images.")
            st.stop()
    else:
        image = Image.open(BytesIO(file_bytes)).convert("RGB")
        source = np.asarray(image, dtype=np.float32)

    if not np.isfinite(source).any():
        st.error("The uploaded image contains no valid pixel data.")
        st.stop()
    height, width = source.shape[:2]
except Exception as e:
    st.error(f"Unable to load observation: {e}")
    st.stop()

signature = (uploaded_file.name, len(file_bytes))
if st.session_state.get("spar_signature") != signature:
    for key in ["spar_result", "spar_original", "spar_time", "spar_low", "spar_high", "spar_header", "spar_is_fits"]:
        st.session_state.pop(key, None)
    st.session_state["spar_signature"] = signature

st.markdown('<div class="spar-section">Observation details</div>', unsafe_allow_html=True)
st.caption(f"Loaded file: {uploaded_file.name}")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Image dimensions", f"{width} × {height}")
m2.metric("File format", "FITS" if is_fits else "RGB image")
m3.metric("Image channels", "1" if is_fits else "3")
m4.metric("File size", f"{len(file_bytes)/1024/1024:.2f} MB")

if is_fits and original_header is not None:
    with st.expander("FITS header information"):
        metadata_keys = ["OBJECT", "IMAGETYP", "EXPTIME", "CCD-TEMP", "GAIN", "FILTER", "DATE-OBS"]
        found = False
        for key in metadata_keys:
            value = original_header.get(key)
            if value is not None:
                found = True
                st.write(f"**{key}:** {value}")
        if not found:
            st.caption("No commonly used observation fields were found in the primary header.")

st.markdown('<div class="spar-section">02 — Intensity mapping</div>', unsafe_allow_html=True)
st.subheader("Display transformation")
col1, col2 = st.columns(2)
with col1:
    lower_percentile = st.slider("Black point percentile", 0.0, 10.0, 1.0, 0.5)
with col2:
    upper_percentile = st.slider("White point percentile", 95.0, 100.0, 99.8, 0.1)
softening = st.slider(
    "Asinh stretch strength", 0.01, 1.0, 0.1, 0.01,
    help="Controls how faint and bright structures are distributed."
)
st.caption("Smaller softening values emphasize faint structures more strongly, but may also make background noise more visible.")

if upper_percentile <= lower_percentile:
    st.error("White point must be greater than black point.")
    st.stop()

if st.button("Apply intensity stretch", type="primary", use_container_width=True):
    with st.spinner("Applying display transformation..."):
        start = time.time()
        valid = source[np.isfinite(source)]
        low, high = np.percentile(valid, [lower_percentile, upper_percentile])
        if high <= low:
            st.error("Image has insufficient intensity variation.")
            st.stop()
        clean_source = np.nan_to_num(source, nan=low, posinf=high, neginf=low)
        normalized = np.clip((clean_source - low) / (high - low), 0, 1)
        enhanced = np.arcsinh(normalized / softening)
        enhanced /= np.arcsinh(1.0 / softening)
        enhanced = np.clip(enhanced, 0, 1).astype(np.float32)
        processing_time = time.time() - start

    st.session_state["spar_result"] = enhanced
    st.session_state["spar_original"] = normalized
    st.session_state["spar_time"] = processing_time
    st.session_state["spar_low"] = float(low)
    st.session_state["spar_high"] = float(high)
    st.session_state["spar_header"] = original_header
    st.session_state["spar_is_fits"] = is_fits
    st.success("Display transformation complete.")

if "spar_result" in st.session_state:
    enhanced = st.session_state["spar_result"]
    normalized = st.session_state["spar_original"]

    st.markdown('<div class="spar-section">03 — Image comparison</div>', unsafe_allow_html=True)
    st.subheader("Input and transformed output")
    left, right = st.columns(2)
    with left:
        st.caption("01 / PERCENTILE-NORMALIZED INPUT")
        st.image(normalized, caption="Normalized input", clamp=True, use_container_width=True)
    with right:
        st.caption("02 / ASINH-STRETCHED OUTPUT")
        st.image(enhanced, caption="Display-enhanced output", clamp=True, use_container_width=True)

    t1, t2 = st.columns(2)
    t1.metric("Processing time", f"{st.session_state['spar_time']:.3f} s")
    t2.metric("Intensity interval", f"{st.session_state['spar_low']:.4g} – {st.session_state['spar_high']:.4g}")

    st.markdown('<div class="spar-section">04 — Export</div>', unsafe_allow_html=True)
    png_buffer = BytesIO()
    if enhanced.ndim == 2:
        png_image = Image.fromarray((enhanced * 255).astype(np.uint8), mode="L")
    else:
        png_image = Image.fromarray((enhanced * 255).astype(np.uint8), mode="RGB")
    png_image.save(png_buffer, format="PNG")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download enhanced PNG",
            data=png_buffer.getvalue(),
            file_name="SPARNet_Enhanced.png",
            mime="image/png",
            use_container_width=True,
        )
    if st.session_state["spar_is_fits"]:
        fits_buffer = BytesIO()
        header = st.session_state["spar_header"].copy()
        header["HISTORY"] = "SPAR-Net Asinh display enhancement; normalized, not calibrated or denoised."
        fits.writeto(fits_buffer, enhanced.astype(np.float32), header=header, overwrite=True)
        with d2:
            st.download_button(
                "Download enhanced FITS",
                data=fits_buffer.getvalue(),
                file_name="SPARNet_Enhanced.fits",
                mime="application/fits",
                use_container_width=True,
            )

with st.expander("Processing notes"):
    st.markdown("""
    **Asinh intensity stretch**

    The inverse hyperbolic sine transformation redistributes normalized intensities
    so that faint structures can be inspected alongside brighter regions.

    `f(x) = asinh(x / a) / asinh(1 / a)`

    Here, `x` is normalized pixel intensity and `a` controls the stretch strength.

    **Current implementation status**
    - This workflow performs display enhancement.
    - It does not remove sensor noise or reconstruct missing detail.
    - The experimental Residual U-Net is not connected to this interface.
    """)
st.markdown('<div class="spar-footer">SPAR-NET &nbsp; / &nbsp; STAR-PRESERVING ASTRONOMICAL RESTORATION NETWORK &nbsp; / &nbsp; RESEARCH BUILD 2026</div>', unsafe_allow_html=True)
