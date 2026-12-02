(function () {
  const firebaseConfig = {
    apiKey: "AIzaSyDGWPH48z9J7xAu4_CMWagrtccDf192XJQ",
    authDomain: "aifoleyy.firebaseapp.com",
    projectId: "aifoleyy",
    storageBucket: "aifoleyy.firebasestorage.app",
    messagingSenderId: "241649976420",
    appId: "1:241649976420:web:077d7b05297ba88ce30b71",
    measurementId: "G-VYHZ5LV1DK"
  };

  const QUEUE_KEY = "autofoley_offline_sync_queue_v1";
  const USER_CACHE_KEY = "autofoley_cached_user_v1";

  let auth = null;
  let db = null;
  let currentUid = null;

  if (window.firebase) {
    if (!firebase.apps.length) {
      firebase.initializeApp(firebaseConfig);
    }
    auth = firebase.auth();
    db = firebase.firestore();
  }

  const cs = new CSInterface();
  const authGate = document.getElementById("authGate");
  const pluginApp = document.getElementById("pluginApp");
  const authStatus = document.getElementById("authStatus");
  const userBadge = document.getElementById("userBadge");
  const syncBadge = document.getElementById("syncBadge");
  const apiUrlEl = document.getElementById("apiUrl");
  const videoPathEl = document.getElementById("videoPath");
  const presetEl = document.getElementById("preset");
  const useVlmEl = document.getElementById("useVlm");
  const useClapEl = document.getElementById("useClap");
  const multiLayerEl = document.getElementById("multiLayer");
  const statusEl = document.getElementById("status");
  const eventsEl = document.getElementById("events");
  const progressWrap = document.getElementById("progressWrap");
  const progressFill = document.getElementById("progressFill");
  const progPctEl = document.getElementById("progPct");
  const progTimeEl = document.getElementById("progTime");

  let _progTimer = null;
  function _fmtSec(sec) {
    const s = Math.max(0, Math.round(sec));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return mm + ":" + ss;
  }

  function startProgress(base, jobId) {
    stopProgress();
    const t0 = Date.now();
    let pct = 5;
    progressWrap.classList.remove("hidden");
    progressFill.style.width = "5%";
    progPctEl.textContent = "5%";
    progTimeEl.textContent = "00:00 elapsed";

    _progTimer = setInterval(async () => {
      const elapsed = (Date.now() - t0) / 1000;
      if (jobId) {
        try {
          const r = await fetch(base + "/progress/" + encodeURIComponent(jobId));
          if (r.ok) {
            const p = await r.json();
            if (typeof p.percent === "number" && p.percent > pct) {
              pct = p.percent;
            }
            if (p.step) setStatus(p.step);
          }
        } catch (_) {}
      } else if (pct < 90) {
        pct = Math.min(90, pct + 4);
      }
      progressFill.style.width = pct + "%";
      progPctEl.textContent = pct + "%";
      if (pct >= 10 && pct < 100) {
        const eta = (elapsed * (100 - pct)) / pct;
        progTimeEl.textContent = _fmtSec(elapsed) + " elapsed · ~" + _fmtSec(eta) + " left";
      } else {
        progTimeEl.textContent = _fmtSec(elapsed) + " elapsed";
      }
    }, 500);
  }

  function stopProgress(donePct) {
    if (_progTimer) {
      clearInterval(_progTimer);
      _progTimer = null;
    }
    if (donePct === 100) {
      progressFill.style.width = "100%";
      progPctEl.textContent = "100%";
      setTimeout(() => progressWrap.classList.add("hidden"), 1500);
    } else {
      progressWrap.classList.add("hidden");
    }
  }

  function setStatus(msg) {
    statusEl.textContent = msg;
  }

  function escapeJsStr(s) {
    return String(s).replace(/\\/g, "\\\\").replace(/'/g, "\\'");
  }

  function readQueue() {
    try {
      return JSON.parse(localStorage.getItem(QUEUE_KEY) || "[]");
    } catch (_) {
      return [];
    }
  }

  function writeQueue(q) {
    localStorage.setItem(QUEUE_KEY, JSON.stringify(q));
    syncBadge.textContent = q.length > 0
      ? ("Offline queue: " + q.length + " pending")
      : "Synced";
    syncBadge.style.color = q.length > 0 ? "#d9a05b" : "#73c991";
  }

  async function syncRecordOrQueue(collectionName, payload) {
    const record = Object.assign({}, payload, {
      uid: currentUid || "offline_user",
      createdAt: new Date().toISOString()
    });
    if (!navigator.onLine || !db || !currentUid) {
      const q = readQueue();
      q.push({ collection: collectionName, data: record });
      writeQueue(q);
      return false;
    }
    try {
      const writeOp = db.collection("users").doc(currentUid).collection(collectionName).add(record);
      const timeoutOp = new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), 3000));
      await Promise.race([writeOp, timeoutOp]);
      return true;
    } catch (_) {
      const q = readQueue();
      q.push({ collection: collectionName, data: record });
      writeQueue(q);
      return false;
    }
  }

  async function flushOfflineQueue() {
    if (!navigator.onLine || !db || !currentUid) {
      writeQueue(readQueue());
      return;
    }
    const q = readQueue();
    if (!q.length) {
      writeQueue([]);
      return;
    }
    const remaining = [];
    for (let i = 0; i < q.length; i++) {
      try {
        const writeOp = db.collection("users").doc(currentUid).collection(q[i].collection).add(q[i].data);
        const timeoutOp = new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), 2500));
        await Promise.race([writeOp, timeoutOp]);
      } catch (_) {
        // Stop early on first timeout/error so 15 pending items don't stall the UI
        for (let k = i; k < q.length; k++) remaining.push(q[k]);
        break;
      }
    }
    writeQueue(remaining);
  }

  function saveSession(uid, email) {
    const payload = JSON.stringify({ uid: uid, email: email });
    localStorage.setItem(USER_CACHE_KEY, payload);
    if (typeof window.require === "function") {
      try {
        const fs = window.require("fs");
        const path = window.require("path");
        const sessFile = path.join(window.process.env.APPDATA || ".", "Adobe", "CEP", "extensions", "com.autofoley.ai", "session.json");
        fs.mkdirSync(path.dirname(sessFile), { recursive: true });
        fs.writeFileSync(sessFile, payload, "utf8");
      } catch (_) {}
    }
  }

  function loadSession() {
    try {
      const ls = JSON.parse(localStorage.getItem(USER_CACHE_KEY) || "null");
      if (ls && ls.uid) return ls;
    } catch (_) {}
    if (typeof window.require === "function") {
      try {
        const fs = window.require("fs");
        const path = window.require("path");
        const sessFile = path.join(window.process.env.APPDATA || ".", "Adobe", "CEP", "extensions", "com.autofoley.ai", "session.json");
        if (fs.existsSync(sessFile)) {
          const d = JSON.parse(fs.readFileSync(sessFile, "utf8"));
          if (d && d.uid) return d;
        }
      } catch (_) {}
    }
    return null;
  }

  function clearSession() {
    localStorage.removeItem(USER_CACHE_KEY);
    if (typeof window.require === "function") {
      try {
        const fs = window.require("fs");
        const path = window.require("path");
        const sessFile = path.join(window.process.env.APPDATA || ".", "Adobe", "CEP", "extensions", "com.autofoley.ai", "session.json");
        if (fs.existsSync(sessFile)) fs.unlinkSync(sessFile);
      } catch (_) {}
    }
  }

  function unlockUI(uid, email) {
    currentUid = uid;
    saveSession(uid, email);
    authGate.classList.add("hidden");
    pluginApp.classList.remove("hidden");
    userBadge.textContent = "AutoFoley Pro";
    flushOfflineQueue();
  }

  async function safeJson(resp) {
    const txt = await resp.text();
    try {
      return JSON.parse(txt);
    } catch (_) {
      throw new Error(txt || resp.statusText);
    }
  }

  async function ensureBackendRunning(base) {
    const ping = async () => {
      try {
        const r = await fetch(base + "/health");
        return r.ok;
      } catch (_) {
        return false;
      }
    };
    if (await ping()) return true;

    if ((base.includes("127.0.0.1") || base.includes("localhost")) && typeof window.require === "function") {
      setStatus("Starting local AutoFoley engine...");
      try {
        const cp = window.require("child_process");
        const child = cp.spawn(
          "C:\\Users\\harip\\Downloads\\autofoley_ai\\.venv\\Scripts\\python.exe",
          ["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
          {
            cwd: "C:\\Users\\harip\\Downloads\\autofoley_ai",
            env: Object.assign({}, window.process.env, { PYTHONPATH: "C:\\Users\\harip\\Downloads\\autofoley_ai" }),
            detached: true,
            stdio: "ignore",
            windowsHide: true
          }
        );
        child.unref();
      } catch (_) {}
      for (let i = 0; i < 15; i++) {
        await new Promise((res) => setTimeout(res, 1000));
        if (await ping()) return true;
      }
    }
    return false;
  }

  // Restore cached session immediately (persists across panel close/reopen & offline)
  const cachedSess = loadSession();
  if (cachedSess && cachedSess.uid) {
    unlockUI(cachedSess.uid, cachedSess.email);
  }

  if (auth) {
    auth.onAuthStateChanged((user) => {
      if (user) {
        unlockUI(user.uid, user.email || user.displayName || "Member");
      }
    });
  }

  window.addEventListener("online", flushOfflineQueue);
  window.addEventListener("offline", () => writeQueue(readQueue()));

  document.getElementById("loginBtn").addEventListener("click", async () => {
    if (!auth) return;
    const email = document.getElementById("authEmail").value.trim();
    const pass = document.getElementById("authPass").value;
    authStatus.textContent = "Signing in...";
    try {
      await auth.signInWithEmailAndPassword(email, pass);
    } catch (e) {
      authStatus.textContent = e.message;
    }
  });

  document.getElementById("signupBtn").addEventListener("click", async () => {
    if (!auth) return;
    const email = document.getElementById("authEmail").value.trim();
    const pass = document.getElementById("authPass").value;
    authStatus.textContent = "Creating account...";
    try {
      await auth.createUserWithEmailAndPassword(email, pass);
    } catch (e) {
      authStatus.textContent = e.message;
    }
  });

  document.getElementById("googleBtn").addEventListener("click", async () => {
    const base = apiUrlEl.value.replace(/\/$/, "");
    const sid = "af_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
    const url = "https://aifoleyy.web.app/?plugin_session=" + encodeURIComponent(sid) + "&api=" + encodeURIComponent(base);
    let opened = false;
    try {
      if (window.cep && window.cep.util && typeof window.cep.util.openURLInDefaultBrowser === "function") {
        window.cep.util.openURLInDefaultBrowser(url);
        opened = true;
      } else if (window.__adobe_cep__ && typeof window.__adobe_cep__.openURLInDefaultBrowser === "function") {
        window.__adobe_cep__.openURLInDefaultBrowser(url);
        opened = true;
      }
    } catch (_) {}
    if (!opened && typeof window.require === "function") {
      try {
        const cp = window.require("child_process");
        cp.exec('cmd /c start "" "' + url + '"');
        opened = true;
      } catch (_) {}
    }
    if (!opened) {
      window.open(url, "_blank");
    }
    authStatus.innerHTML = 'Complete Google Sign-In in your browser (<a href="' + url + '" target="_blank" style="color:#5aa9ff;">open link</a>) — unlocking automatically...';

    let tries = 0;
    const timer = setInterval(async () => {
      tries++;
      if (tries > 80) {
        clearInterval(timer);
        document.getElementById("tokenBox").classList.remove("hidden");
        authStatus.textContent = "Timed out waiting for browser. You can paste the Plugin Code above.";
        return;
      }
      try {
        const res = await fetch(base + "/plugin-auth/" + encodeURIComponent(sid));
        const data = await res.json();
        if (data && data.authenticated && data.uid) {
          clearInterval(timer);
          unlockUI(data.uid, data.email || "Member");
          authStatus.textContent = "";
        }
      } catch (_) {}
    }, 1500);
  });

  document.getElementById("applyTokenBtn").addEventListener("click", () => {
    const raw = document.getElementById("webTokenInput").value.trim();
    if (!raw) return;
    try {
      const parsed = JSON.parse(atob(raw));
      if (parsed && parsed.uid) {
        unlockUI(parsed.uid, parsed.email || "Google User");
        authStatus.textContent = "";
      } else {
        authStatus.textContent = "Invalid plugin code.";
      }
    } catch (_) {
      authStatus.textContent = "Invalid plugin code. Copy it from aifoleyy.web.app.";
    }
  });

  document.getElementById("logoutBtn").addEventListener("click", async () => {
    clearSession();
    currentUid = null;
    if (auth) await auth.signOut();
    authGate.classList.remove("hidden");
    pluginApp.classList.add("hidden");
  });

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
    if (!(await ensureBackendRunning(base))) {
      setStatus("Engine offline. Could not reach " + base);
      return;
    }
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
    startProgress(base, null);
    try {
      const r = await fetch(base + "/generate-sfx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: prompt, duration_sec: 2.5, reusable_sfx_dir: pluginSfxDir })
      });
      const data = await safeJson(r);
      if (!r.ok) {
        stopProgress(0);
        setStatus("Generate error: " + (data.detail || r.statusText));
        return;
      }
      stopProgress(100);
      syncRecordOrQueue("generated_sfx", { prompt: prompt, asset_id: data.asset_id }).catch(() => {});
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
      stopProgress(0);
      setStatus("Generate failed: " + e.message);
    }
  });

  document.getElementById("runBtn").addEventListener("click", async () => {
    const base = apiUrlEl.value.replace(/\/$/, "");
    let vp = videoPathEl.value.trim();
    let clipStartTicks = "0";
    let clipTimelineStartSec = 0;
    let clipInSec = null;
    let clipOutSec = null;
    let seqFps = null;
    let detectErr = "";
    if (!vp) {
      setStatus("Detecting active sequence clip...");
      const detected = await new Promise((resolve) => {
        cs.evalScript("getActiveSequenceInfo()", (res) => {
          try {
            const data = JSON.parse(res);
            resolve(data);
          } catch (_) {
            resolve({ ok: false, error: "CEP evalScript error: " + res });
          }
        });
      });
      if (detected && detected.ok && detected.mediaPath) {
        vp = detected.mediaPath;
        clipStartTicks = detected.startTicks || "0";
        clipTimelineStartSec = Number(detected.timelineStartSec) || 0;
        if (typeof detected.inPointSec === "number" && typeof detected.outPointSec === "number" && detected.outPointSec > detected.inPointSec) {
          clipInSec = detected.inPointSec;
          clipOutSec = detected.outPointSec;
        }
        if (typeof detected.sequenceFps === "number" && detected.sequenceFps > 0) {
          seqFps = detected.sequenceFps;
        }
      } else {
        detectErr = (detected && detected.error) || "No active clip detected.";
      }
    }
    if (!vp) {
      setStatus(detectErr + " (Or set Clip Path under Connection.)");
      return;
    }
    videoPathEl.value = vp;
    if (!(await ensureBackendRunning(base))) {
      setStatus("Engine offline. Could not reach " + base);
      return;
    }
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
    const jobId = "job_" + Date.now();
    startProgress(base, jobId);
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
          reusable_sfx_dir: pluginSfxDir,
          clip_in_sec: clipInSec,
          clip_out_sec: clipOutSec,
          sequence_fps: seqFps,
          render_preview: false,
          job_id: jobId
        })
      });
      const manifest = await safeJson(r);
      if (!r.ok) {
        stopProgress(0);
        setStatus("Error: " + (manifest.detail || r.statusText));
        return;
      }
      stopProgress(100);
      syncRecordOrQueue("renders", {
        clip_name: vp.split(/[\\/]/).pop() || "clip",
        preset: manifest.preset || presetEl.value,
        event_count: manifest.event_count
      }).catch(() => {});
      setStatus("Generated " + manifest.event_count + " events. Placing on Premiere timeline...");
      renderEvents(base, vp, manifest);

      const xmlArg = escapeJsStr(manifest.premiere_xml || "");
      const compactEvents = (manifest.events || []).map((ev) => ({
        wav: (ev.selected_asset && ev.selected_asset.output_wav) || "",
        track: ev.track || "Audio 5 - Transitions & Weight",
        start: ev.start_time || 0,
        end: ev.end_time || ((ev.start_time || 0) + 1.0)
      }));
      const eventsArg = escapeJsStr(JSON.stringify(compactEvents));
      const ticksArg = escapeJsStr(clipStartTicks);
      cs.evalScript(`importAutoFoleyOutputs('${xmlArg}', '${eventsArg}', '${ticksArg}', ${clipTimelineStartSec})`, (impRes) => {
        try {
          const imp = JSON.parse(impRes);
          if (imp.ok) {
            setStatus("Placed " + imp.placedClips + " individual SFX clips on empty audio tracks.");
          } else {
            setStatus("Generated " + manifest.event_count + " events (Premiere note: " + imp.error + ")");
          }
        } catch (_) {
          setStatus("Generated " + manifest.event_count + " events.");
        }
      });
    } catch (e) {
      stopProgress(0);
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
          <button data-lbl="1">Keep</button>
          <button data-lbl="0">Skip</button>
        </div>
      `;
      row.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const lbl = Number(btn.getAttribute("data-lbl"));
          const fbPayload = {
            clip_name: clipName,
            event_id: ev.event_id,
            event_type: ev.event_type,
            visual_caption: ev.visual_caption || "",
            retrieval_query: ev.retrieval_query || "",
            asset_id: assetId,
            asset_tags: (ev.selected_asset && ev.selected_asset.tags) || [],
            label: lbl,
            preset: manifest.preset || presetEl.value
          };
          await fetch(base + "/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(fbPayload)
          }).catch(() => {});
          await syncRecordOrQueue("feedback", fbPayload);
          setStatus((lbl ? "Kept " : "Skipped ") + assetId);
        });
      });
      eventsEl.appendChild(row);
    });
  }
})();
