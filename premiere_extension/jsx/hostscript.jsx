/**
 * AutoFoley AI — Premiere Pro ExtendScript Host
 * Detects active sequence/clip paths and imports 5-track XML + WAV stems.
 */

function _findOrCreateBin(parentBin, binName) {
  for (var i = 0; i < parentBin.children.numItems; i++) {
    var item = parentBin.children[i];
    if (item.type === ProjectItemType.BIN && item.name === binName) {
      return item;
    }
  }
  return parentBin.createBin(binName);
}

function getActiveSequenceInfo() {
  try {
    var seq = app.project.activeSequence;
    if (!seq) {
      return JSON.stringify({ ok: false, error: "No active sequence open in Premiere Pro." });
    }
    var mediaPath = "";
    if (seq.videoTracks && seq.videoTracks.numTracks > 0) {
      var vTrack = seq.videoTracks[0];
      if (vTrack.clips && vTrack.clips.numTracks === undefined && vTrack.clips.numItems > 0) {
        var firstClip = vTrack.clips[0];
        if (firstClip && firstClip.projectItem) {
          mediaPath = firstClip.projectItem.getMediaPath();
        }
      }
    }
    return JSON.stringify({
      ok: true,
      sequenceName: seq.name,
      projectPath: app.project.path || "",
      mediaPath: mediaPath || ""
    });
  } catch (e) {
    return JSON.stringify({ ok: false, error: String(e) });
  }
}

function getPluginStoragePath() {
  try {
    var base = new Folder(Folder.userData.fsName + "/Adobe/CEP/extensions/com.autofoley.ai/sfx_library");
    if (!base.exists) {
      base.create();
    }
    return JSON.stringify({ ok: true, sfxDir: base.fsName });
  } catch (e) {
    return JSON.stringify({ ok: false, error: String(e) });
  }
}

function openPluginSfxFolder() {
  try {
    var base = new Folder(Folder.userData.fsName + "/Adobe/CEP/extensions/com.autofoley.ai/sfx_library");
    if (!base.exists) {
      base.create();
    }
    base.execute();
    return JSON.stringify({ ok: true, sfxDir: base.fsName });
  } catch (e) {
    return JSON.stringify({ ok: false, error: String(e) });
  }
}

function importAutoFoleyOutputs(xmlPath, stemsJson) {
  try {
    var targetBin = _findOrCreateBin(app.project.rootItem, "AutoFoley SFX");
    var filesToImport = [];
    if (xmlPath) {
      filesToImport.push(xmlPath);
    }
    if (stemsJson) {
      var stems = JSON.parse(stemsJson);
      for (var k in stems) {
        if (stems.hasOwnProperty(k) && stems[k]) {
          filesToImport.push(stems[k]);
        }
      }
    }
    if (filesToImport.length === 0) {
      return JSON.stringify({ ok: false, error: "No output files provided to import." });
    }
    var ok = app.project.importFiles(filesToImport, true, targetBin, false);
    return JSON.stringify({ ok: Boolean(ok), importedCount: filesToImport.length, bin: "AutoFoley SFX" });
  } catch (e) {
    return JSON.stringify({ ok: false, error: String(e) });
  }
}
