(function () {
  const cs = new CSInterface();
  const apiUrlEl = document.getElementById("apiUrl");
  const videoPathEl = document.getElementById("videoPath");
  const presetEl = document.getElementById("preset");
  const useVlmEl = document.getElementById("useVlm");
  const useClapEl = document.getElementById("useClap");
  const multiLayerEl = document.getElementById("multiLayer");
  const statusEl = document.getElementById("status");
  const eventsEl = document.getElementById("events");

  function setStatus(msg) {
    statusEl.textContent = msg;
  }

  function escapeJsStr(s) {
    return String(s).replace(/\\/g, "\\\\").replace(/'/g, "\\'");
  }

  document.getElementById("healthBtn").addEventListener("click", async () => {
    const base = apiUrlEl.value.replace(/\/$/, "");
    setStatus("Checking " + base + "/health ...");
    try {
      const r = await fetch(base + "/health");
      const j = await r.json();
      setStatus("Connected: " + JSON.stringify(j));
    } catch (e) {
      setStatus("Offline (" + e.message + "). Start FastAPI on port 8000.");
    }
  });

  document.getElementById("genSfxBtn").addEventListener("click", async () => {
    const base = apiUrlEl.value.replace(/\/$/, "");
    const prompt = document.getElementById("sfxPrompt").value.trim();
    if (!prompt) {
      setStatus("Enter an SFX description (e.g. 'heavy footsteps on wood').");
      return;
    }
    setStatus("Generating SFX from text: '" + prompt + "'...");
    const pluginSfxDir = await new Promise((resolve) => {
      cs.evalScript("getPluginStoragePath()", (res) => {
        try {
          const p = JSON.parse(res);
          resolve(p.ok ? p.sfxDir : null);
        } catch (_) {
          resolve(null);
        }
      });
    });
    try {
      const r = await fetch(base + "/generate-sfx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: prompt, duration_sec: 2.5, reusable_sfx_dir: pluginSfxDir })
      });
      const data = await r.json();
      if (!r.ok) {
        setStatus("Generate error: " + (data.detail || r.statusText));
        return;
      }
      const wavArg = escapeJsStr(data.wav_path);
      cs.evalScript(`importAndPlaceSingleSfx('${wavArg}', 2)`, (impRes) => {
        try {
          const imp = JSON.parse(impRes);
          setStatus(imp.placed ? ("Placed generated SFX at playhead: " + data.asset_id) : ("Saved SFX: " + data.asset_id));
        } catch (_) {
          setStatus("Saved SFX: " + data.asset_id);
        }
      });
    } catch (e) {
      setStatus("Generate failed: " + e.message);
    }
  });

  document.getElementById("runBtn").addEventListener("click", async () => {
    const base = apiUrlEl.value.replace(/\/$/, "");
    let vp = videoPathEl.value.trim();
    if (!vp) {
      setStatus("Detecting active sequence clip...");
      vp = await new Promise((resolve) => {
        cs.evalScript("getActiveSequenceInfo()", (res) => {
          try {
            const data = JSON.parse(res);
            resolve(data.ok && data.mediaPath ? data.mediaPath : "");
          } catch (_) {
            resolve("");
          }
        });
      });
    }
    if (!vp) {
      setStatus("No active video clip detected on V1. Open a sequence or set Clip Path under Connection.");
      return;
    }
    videoPathEl.value = vp;
    setStatus("Analyzing scenes and placing 5-track SFX automatically...");
    eventsEl.innerHTML = "";
    const pluginSfxDir = await new Promise((resolve) => {
      cs.evalScript("getPluginStoragePath()", (res) => {
        try {
          const p = JSON.parse(res);
          resolve(p.ok ? p.sfxDir : null);
        } catch (_) {
          resolve(null);
        }
      });
    });
    try {
      const r = await fetch(base + "/process-video", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_path: vp,
          preset: presetEl.value,
          use_freesound: true,
          use_vlm: useVlmEl.checked,
          use_clap: useClapEl.checked,
          multi_layer: multiLayerEl.checked,
          reusable_sfx_dir: pluginSfxDir
        })
      });
      const manifest = await r.json();
      if (!r.ok) {
        setStatus("Error: " + (manifest.detail || r.statusText));
        return;
      }
      setStatus("Generated " + manifest.event_count + " events. Importing into Premiere...");
      renderEvents(base, vp, manifest);

      const xmlArg = escapeJsStr(manifest.premiere_xml || "");
      const stemsArg = escapeJsStr(JSON.stringify(manifest.track_stems || {}));
      cs.evalScript(`importAutoFoleyOutputs('${xmlArg}', '${stemsArg}')`, (impRes) => {
        try {
          const imp = JSON.parse(impRes);
          if (imp.ok) {
            setStatus("Auto-placed " + imp.placedTracks + " SFX tracks onto your timeline!");
          } else {
            setStatus("Generated " + manifest.event_count + " events (Premiere note: " + imp.error + ")");
          }
        } catch (_) {
          setStatus("Generated " + manifest.event_count + " events.");
        }
      });
    } catch (e) {
      setStatus("Request failed: " + e.message);
    }
  });

  function renderEvents(base, videoPath, manifest) {
    const clipName = videoPath.split(/[\\/]/).pop() || "clip";
    (manifest.events || []).slice(0, 16).forEach((ev) => {
      const row = document.createElement("div");
      row.className = "ev";
      const assetId = (ev.selected_asset && ev.selected_asset.asset_id) || "";
      row.innerHTML = `
        <div class="ev-info">
          <b>${ev.event_id}</b> · ${ev.event_type} (${ev.start_time.toFixed(2)}s→${ev.end_time.toFixed(2)}s)<br/>
          <span>${assetId}</span>
        </div>
        <div class="ev-acts">
          <button data-lbl="1">👍</button>
          <button data-lbl="0">👎</button>
        </div>
      `;
      row.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const lbl = Number(btn.getAttribute("data-lbl"));
          await fetch(base + "/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              clip_name: clipName,
              event_id: ev.event_id,
              event_type: ev.event_type,
              visual_caption: ev.visual_caption || "",
              retrieval_query: ev.retrieval_query || "",
              asset_id: assetId,
              asset_tags: (ev.selected_asset && ev.selected_asset.tags) || [],
              label: lbl,
              preset: manifest.preset || presetEl.value
            })
          });
          setStatus((lbl ? "👍 Kept " : "👎 Rejected ") + assetId);
        });
      });
      eventsEl.appendChild(row);
    });
  }
})();
