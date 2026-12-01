"""AutoFoley AI — Production Video-to-Sound-Design Studio UI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.audio import AudioLDMSFXGenerator  # noqa: E402
from backend.main import run_autofoley_pipeline  # noqa: E402
from backend.retrieval import FeedbackReranker  # noqa: E402

st.set_page_config(
    page_title="AutoFoley AI · Sound Design Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp { background-color: #090D16; color: #E2E8F0; }
    section[data-testid="stSidebar"] {
        background-color: #0F1624;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    .af-header {
        background: linear-gradient(135deg, #111827 0%, #162033 100%);
        border: 1px solid rgba(168, 85, 247, 0.28);
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .af-title { font-size: 1.55rem; font-weight: 700; color: #F8FAFC; margin: 0; }
    .af-sub { font-size: 0.88rem; color: #94A3B8; margin-top: 4px; }
    .af-badge {
        background: rgba(168, 85, 247, 0.12);
        border: 1px solid rgba(168, 85, 247, 0.35);
        color: #D8B4FE;
        padding: 5px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-left: 6px;
    }
    .af-kpi {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 14px 16px;
    }
    .af-kpi-label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94A3B8; }
    .af-kpi-val { font-size: 1.5rem; font-weight: 700; color: #F8FAFC; margin-top: 4px; }
</style>
""",
    unsafe_allow_html=True,
)

input_dir = ROOT / "data" / "input"
input_dir.mkdir(parents=True, exist_ok=True)

with st.sidebar:
    st.markdown("### 🎬 AutoFoley Controls")
    uploaded = st.file_uploader("Upload Video Clip (.mp4 / .mov)", type=["mp4", "mov", "mkv"])
    if uploaded is not None:
        save_path = input_dir / uploaded.name
        save_path.write_bytes(uploaded.read())
        st.success(f"Saved {uploaded.name}")

    clips = sorted(input_dir.glob("*.mp4"))
    if not clips:
        st.warning("No `.mp4` clips in `data/input/`. Upload one above.")
        st.stop()

    clip_idx = st.selectbox(
        "Select Video Clip",
        range(len(clips)),
        format_func=lambda i: clips[i].name,
    )
    preset = st.selectbox(
        "Sound Design Preset",
        ["feel_good", "balanced", "cinematic", "fast_paced", "kinetic", "sound_engineering", "natural", "stylised"],
        index=0,
    )
    default_custom = r"C:\project files\prfile\Daxshn SFX 2\KAVANGUN SFX"
    sfx_mode = st.radio(
        "SFX Library Source",
        [
            "Hybrid: Freesound (Scene) + KAVANGUN (Transitions)",
            "My Custom SFX Folder (100% Local)",
            "Local CC0 Starter (wyzowl)",
        ],
        index=0,
    )
    custom_sfx_dir = None
    use_freesound = False
    if sfx_mode == "Hybrid: Freesound (Scene) + KAVANGUN (Transitions)":
        use_freesound = True
        custom_sfx_dir = default_custom if Path(default_custom).exists() else None
    elif sfx_mode == "My Custom SFX Folder (100% Local)":
        custom_sfx_dir = st.text_input("Custom SFX Folder Path", value=default_custom)

    use_vlm = st.checkbox("Scene-Aware BLIP Captions (4 GB GPU)", value=True)
    use_clap = st.checkbox("Semantic CLAP Audio-Text Matcher (4 GB GPU)", value=True)
    use_generative_sfx = st.checkbox("AudioLDM Fallback for Rare SFX (4 GB GPU)", value=False)
    multi_layer = st.checkbox("Multi-Layer Cuts (Riser → Hit → Boom)", value=True)
    generate_btn = st.button("⚡ Generate Sound Design", type="primary", use_container_width=True)

    reranker = FeedbackReranker(ROOT / "sfx_library" / "feedback")
    fb_stats = reranker.get_stats()
    ml_badge = "Active" if fb_stats["ml_active"] else "Collecting (need 4+ mixed)"
    st.caption(
        f"🧠 ML Reranker: **{ml_badge}** · 👍 {fb_stats['keeps']} · 👎 {fb_stats['rejects']}"
    )

selected_clip = clips[clip_idx]
out_dir = ROOT / "data" / "manifests" / selected_clip.stem

if generate_btn or not (out_dir / "event_manifest.json").exists():
    with st.spinner("Analyzing frames, captioning scenes, and mixing layered SFX..."):
        manifest = run_autofoley_pipeline(
            selected_clip,
            out_dir,
            preset=preset,
            use_freesound=use_freesound,
            custom_sfx_dir=custom_sfx_dir,
            use_vlm=use_vlm,
            multi_layer=multi_layer,
            use_clap=use_clap,
            use_generative_sfx=use_generative_sfx,
        )
else:
    manifest = json.loads((out_dir / "event_manifest.json").read_text(encoding="utf-8"))

st.markdown(
    f"""
<div class="af-header">
  <div>
    <div class="af-title">AutoFoley AI · Sound Design Studio</div>
    <div class="af-sub">Local-First Video-to-SFX Timeline · Clip: <b>{selected_clip.name}</b></div>
  </div>
  <div>
    <span class="af-badge">🎞️ {manifest['video']['duration_sec']:.2f}s · {manifest['video']['fps']} fps</span>
    <span class="af-badge">🎚️ Preset: {manifest['preset'].title()}</span>
    <span class="af-badge">● CC0 Local SFX</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# KPI Row
events = manifest["events"]
impacts = sum(1 for e in events if e["event_type"] == "action_impact")
transitions = sum(1 for e in events if e["event_type"] == "transition_whoosh")
movements = sum(1 for e in events if e["event_type"] == "movement_foley")

k1, k2, k3, k4 = st.columns(4)
k1.markdown(f'<div class="af-kpi"><div class="af-kpi-label">Total SFX Events</div><div class="af-kpi-val">{manifest["event_count"]}</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="af-kpi"><div class="af-kpi-label">Impacts</div><div class="af-kpi-val" style="color:#F87171;">{impacts}</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="af-kpi"><div class="af-kpi-label">Transitions</div><div class="af-kpi-val" style="color:#C084FC;">{transitions}</div></div>', unsafe_allow_html=True)
k4.markdown(f'<div class="af-kpi"><div class="af-kpi-label">Movement Cues</div><div class="af-kpi-val" style="color:#38BDF8;">{movements}</div></div>', unsafe_allow_html=True)

st.write("")

# Video + Mixed Audio Playback
col_vid, col_tl = st.columns([3, 2])
with col_vid:
    st.subheader("🔊 Synchronized Video Preview (Muxed SFX)")
    preview_mp4 = Path(manifest["preview_video_mp4"])
    if preview_mp4.exists():
        st.video(str(preview_mp4))
    mixed_wav = Path(manifest["mixed_audio_wav"])
    if mixed_wav.exists():
        st.caption("Master Mixed SFX Track (`mixed_sfx.wav`)")
        st.audio(str(mixed_wav))

with col_tl:
    st.subheader("📈 5-Track Audio Timeline")
    fig = go.Figure()
    color_map = {
        "room_ambience": "#64748B",
        "riser": "#FBBF24",
        "transition_whoosh": "#C084FC",
        "sub_boom": "#EC4899",
        "action_impact": "#F87171",
        "movement_foley": "#38BDF8",
    }
    for ev in events:
        dur = max(0.08, ev["end_time"] - ev["start_time"])
        track_lbl = ev.get("track", ev["event_type"])
        fig.add_trace(
            go.Bar(
                y=[track_lbl],
                x=[dur],
                base=[ev["start_time"]],
                orientation="h",
                marker_color=color_map.get(ev["event_type"], "#34D399"),
                name=ev["event_id"],
                hovertext=f"{ev['event_id']} ({ev['event_type']}): {ev['start_time']}s → {ev['end_time']}s · {ev.get('target_db', '')} dB",
                showlegend=False,
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        xaxis_title="Timeline (seconds)",
        height=380,
        margin=dict(l=10, r=10, t=20, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

# 5-Track Stems & Premiere XML Export
st.subheader("🎚️ 5-Track Stems & Premiere Pro Export")
stems = manifest.get("track_stems", {})
if stems:
    stem_cols = st.columns(len(stems))
    for idx_s, (t_name, t_path) in enumerate(stems.items()):
        stem_cols[idx_s].caption(t_name)
        if Path(t_path).exists():
            stem_cols[idx_s].audio(t_path)

dl1, dl2 = st.columns(2)
dl1.download_button(
    "Download Event Manifest (.json)",
    data=json.dumps(manifest, indent=2),
    file_name=f"{selected_clip.stem}_event_manifest.json",
    mime="application/json",
)
if manifest.get("premiere_xml") and Path(manifest["premiere_xml"]).exists():
    dl2.download_button(
        "Download Premiere Pro 5-Track XML",
        data=Path(manifest["premiere_xml"]).read_text(encoding="utf-8"),
        file_name=f"{selected_clip.stem}_premiere.xml",
        mime="application/xml",
    )

# Audition Individual Clips & ML Feedback
st.subheader("🎧 Individual SFX Clips (Rate to Train ML Reranker)")
for ev in events[:24]:
    c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
    c1.markdown(f"**{ev['event_id']}** · `{ev['event_type']}` ({ev['start_time']:.2f}s → {ev['end_time']:.2f}s)")
    cap_txt = f" · Scene: _{ev['visual_caption']}_" if ev.get("visual_caption") else ""
    hpf_txt = f" · HPF {int(ev['highpass_hz'])}Hz" if ev.get("highpass_hz") else " · Full Sub"
    c2.caption(f"`{ev.get('track', '')}` · `{ev.get('target_db', '')} dB`{hpf_txt} · `{ev['selected_asset']['asset_id']}`{cap_txt}")
    wav_p = Path(ev["selected_asset"]["output_wav"])
    if wav_p.exists():
        c3.audio(str(wav_p))
    b_keep, b_rej = c4.columns(2)
    if b_keep.button("👍", key=f"keep_{selected_clip.stem}_{ev['event_id']}", help="Keep this SFX match"):
        res = reranker.log_feedback(
            clip_name=selected_clip.name,
            event_id=ev["event_id"],
            event_type=ev["event_type"],
            visual_caption=ev.get("visual_caption", ""),
            retrieval_query=ev.get("retrieval_query", ""),
            asset_id=ev["selected_asset"]["asset_id"],
            asset_tags=ev["selected_asset"].get("tags", []),
            label=1,
            preset=manifest.get("preset", preset),
        )
        st.toast(f"Saved 👍 for {ev['selected_asset']['asset_id']} (Total: {res['total']})")
    if b_rej.button("👎", key=f"rej_{selected_clip.stem}_{ev['event_id']}", help="Reject this SFX match"):
        res = reranker.log_feedback(
            clip_name=selected_clip.name,
            event_id=ev["event_id"],
            event_type=ev["event_type"],
            visual_caption=ev.get("visual_caption", ""),
            retrieval_query=ev.get("retrieval_query", ""),
            asset_id=ev["selected_asset"]["asset_id"],
            asset_tags=ev["selected_asset"].get("tags", []),
            label=0,
            preset=manifest.get("preset", preset),
        )
        st.toast(f"Saved 👎 for {ev['selected_asset']['asset_id']} (Total: {res['total']})")

with st.expander("✨ Generate Custom SFX from Text (AudioLDM)"):
    sfx_prompt = st.text_input("Describe the SFX", placeholder="e.g. heavy footsteps on wooden floor")
    sfx_dur = st.slider("Duration (sec)", 1.0, 5.0, 2.5, 0.5)
    if st.button("Generate SFX") and sfx_prompt.strip():
        reusable_dir = ROOT / "sfx_library" / "reusable_sfx"
        gen = AudioLDMSFXGenerator(cache_dir=reusable_dir)
        with st.spinner("Generating SFX..."):
            try:
                out_p = gen.generate_sfx(sfx_prompt.strip(), reusable_dir / "custom_gen.wav", duration_sec=sfx_dur)
            finally:
                gen.unload()
        if out_p and out_p.exists():
            st.success(f"Saved to reusable library: {out_p.name}")
            st.audio(str(out_p))
        else:
            st.warning("AudioLDM weights are not fully cached yet; finish caching `cvssp/audioldm-s-full-v2` first.")
