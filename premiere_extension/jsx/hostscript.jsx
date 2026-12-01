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

function importAndPlaceSingleSfx(wavPath, trackIndex) {
  try {
    var seq = app.project.activeSequence;
    var targetBin = _findOrCreateBin(app.project.rootItem, "AutoFoley SFX");
    var before = targetBin.children.numItems;
    app.project.importFiles([wavPath], true, targetBin, false);
    var after = targetBin.children.numItems;
    var placed = false;
    if (after > before && seq && seq.audioTracks) {
      var idx = Math.min(Math.max(0, trackIndex || 2), seq.audioTracks.numTracks - 1);
      var projItem = targetBin.children[after - 1];
      var pos = seq.getPlayerPosition ? seq.getPlayerPosition() : 0;
      seq.audioTracks[idx].overwriteClip(projItem, pos);
      placed = true;
    }
    return JSON.stringify({ ok: true, placed: placed });
  } catch (e) {
    return JSON.stringify({ ok: false, error: String(e) });
  }
}

function importAutoFoleyOutputs(xmlPath, stemsJson) {
  try {
    var seq = app.project.activeSequence;
    var targetBin = _findOrCreateBin(app.project.rootItem, "AutoFoley SFX");
    var importedItems = [];
    if (stemsJson) {
      var stems = JSON.parse(stemsJson);
      var trackOrder = [
        "Audio 1 - Music",
        "Audio 2 - Ambience",
        "Audio 3 - Foley",
        "Audio 4 - Hero SFX",
        "Audio 5 - Transitions & Weight"
      ];
      for (var t = 0; t < trackOrder.length; t++) {
        var key = trackOrder[t];
        if (!stems.hasOwnProperty(key) || !stems[key]) continue;
        var before = targetBin.children.numItems;
        app.project.importFiles([stems[key]], true, targetBin, false);
        var after = targetBin.children.numItems;
        if (after > before && seq && seq.audioTracks && t < seq.audioTracks.numTracks) {
          var projItem = targetBin.children[after - 1];
          seq.audioTracks[t].overwriteClip(projItem, 0);
          importedItems.push(key);
        }
      }
    }
    if (xmlPath) {
      app.project.importFiles([xmlPath], true, targetBin, false);
    }
    return JSON.stringify({
      ok: true,
      placedTracks: importedItems.length,
      bin: "AutoFoley SFX"
    });
  } catch (e) {
    return JSON.stringify({ ok: false, error: String(e) });
  }
}
