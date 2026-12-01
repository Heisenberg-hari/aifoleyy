"""Export 5-track AutoFoley manifest as Premiere Pro-importable XMEML."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence


def export_premiere_xml(
    events: Sequence[dict[str, Any]],
    fps: float,
    duration_sec: float,
    out_xml: str | Path,
    sequence_name: str = "AutoFoley_5Track_Mix",
) -> Path:
    """Write a Premiere Pro-compatible XMEML v4 5-track audio timeline."""
    timebase = max(1, int(round(fps)))
    total_frames = max(1, int(round(duration_sec * timebase)))

    xmeml = ET.Element("xmeml", version="4")
    seq = ET.SubElement(xmeml, "sequence")
    ET.SubElement(seq, "name").text = sequence_name
    ET.SubElement(seq, "duration").text = str(total_frames)
    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(timebase)
    ET.SubElement(rate, "ntsc").text = "FALSE"

    media = ET.SubElement(seq, "media")
    audio = ET.SubElement(media, "audio")

    track_order = [
        "Audio 1 - Dialogue (Reserved)",
        "Audio 2 - Ambience",
        "Audio 3 - Foley",
        "Audio 4 - Hero SFX",
        "Audio 5 - Transitions & Weight",
    ]
    by_track: dict[str, list[dict[str, Any]]] = {t: [] for t in track_order}
    for ev in events:
        t_name = ev.get("track", "Audio 5 - Transitions & Weight")
        by_track.setdefault(t_name, []).append(ev)

    for t_name in track_order:
        tr = ET.SubElement(audio, "track")
        ET.SubElement(tr, "name").text = t_name
        for ev in by_track.get(t_name, []):
            start_f = max(0, int(round(float(ev["start_time"]) * timebase)))
            end_f = max(start_f + 1, int(round(float(ev["end_time"]) * timebase)))
            clip = ET.SubElement(tr, "clipitem", id=ev["event_id"])
            ET.SubElement(clip, "name").text = f"{ev['event_id']}_{ev['event_type']}"
            ET.SubElement(clip, "start").text = str(start_f)
            ET.SubElement(clip, "end").text = str(end_f)
            ET.SubElement(clip, "in").text = "0"
            ET.SubElement(clip, "out").text = str(end_f - start_f)
            file_el = ET.SubElement(clip, "file", id=f"file_{ev['event_id']}")
            ET.SubElement(file_el, "pathurl").text = Path(ev["selected_asset"]["output_wav"]).resolve().as_uri()

    out_path = Path(out_xml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(xmeml, space="  ")
    ET.ElementTree(xmeml).write(str(out_path), encoding="utf-8", xml_declaration=True)
    return out_path
