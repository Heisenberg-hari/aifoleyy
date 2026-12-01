/**
 * AutoFoley AI — Premiere Pro ExtendScript Host
 * Detects active sequence/clip paths and places 5-track WAV stems aligned to the clip.
 */

function _esc(s) {
  return String(s || "")
    .replace(/\\/g, "\\\\")
    .replace(/"/g, '\\"')
    .replace(/\r/g, "")
    .replace(/\n/g, " ");
}

function _findOrCreateBin(parentBin, binName) {
  for (var i = 0; i < parentBin.children.numItems; i++) {
    var item = parentBin.children[i];
    if (item.type === ProjectItemType.BIN && item.name === binName) {
      return item;
    }
  }
  return parentBin.createBin(binName);
}

function _findClipMedia(seq) {
  var posSec = -1;
  try {
    posSec = seq.getPlayerPosition().seconds;
  } catch (_) {}

  var seqInSec = -1;
  var seqOutSec = -1;
  var seqInTicks = "0";
  try {
    var tIn = seq.getInPointAsTime();
    var tOut = seq.getOutPointAsTime();
    if (tIn && tOut && tOut.seconds > tIn.seconds) {
      seqInSec = tIn.seconds;
      seqOutSec = tOut.seconds;
      seqInTicks = tIn.ticks;
    }
  } catch (_) {}

  var fallback = null;
  for (var t = 0; t < seq.videoTracks.numTracks; t++) {
    var track = seq.videoTracks[t];
    if (!track.clips || track.clips.numItems === 0) continue;
    for (var c = 0; c < track.clips.numItems; c++) {
      var clip = track.clips[c];
      if (!clip || !clip.projectItem) continue;
      var mp = "";
      try {
        mp = clip.projectItem.getMediaPath() || "";
      } catch (_) {}
      if (!mp) continue;

      var cStart = clip.start ? clip.start.seconds : 0;
      var cEnd = clip.end ? clip.end.seconds : 0;
      var cIn = clip.inPoint ? clip.inPoint.seconds : 0;
      var cOut = clip.outPoint ? clip.outPoint.seconds : 0;

      // If sequence In-to-Out marks are set and overlap this clip, trim to that exact range
      var useIn = cIn;
      var useOut = cOut;
      var useTicks = clip.start ? clip.start.ticks : "0";
      var overlapsInOut = (seqInSec >= 0 && seqOutSec > seqInSec && cEnd > seqInSec && cStart < seqOutSec);
      if (overlapsInOut) {
        var offsetIn = Math.max(0, seqInSec - cStart);
        var span = Math.min(cEnd, seqOutSec) - Math.max(cStart, seqInSec);
        useIn = cIn + offsetIn;
        useOut = useIn + Math.max(0.2, span);
        useTicks = (seqInSec >= cStart) ? seqInTicks : useTicks;
      }

      var info = {
        mediaPath: mp,
        startTicks: useTicks,
        inPointSec: useIn,
        outPointSec: useOut
      };
      if (overlapsInOut) {
        return info;
      }
      try {
        if (clip.isSelected && clip.isSelected()) {
          return info;
        }
      } catch (_) {}
      if (posSec >= 0 && posSec >= cStart && posSec <= cEnd) {
        return info;
      }
      if (!fallback) {
        fallback = info;
      }
    }
  }
  return fallback;
}

function getActiveSequenceInfo() {
  try {
    var seq = app.project.activeSequence;
    if (!seq) {
      return '{"ok":false,"error":"No active sequence open in Premiere Pro."}';
    }
    var found = _findClipMedia(seq);
    if (!found) {
      return '{"ok":false,"error":"No video clip with a media file found in sequence ' + _esc(seq.name) + '."}';
    }
    return '{"ok":true,"sequenceName":"' + _esc(seq.name) + '","mediaPath":"' + _esc(found.mediaPath) + '","startTicks":"' + _esc(found.startTicks) + '","inPointSec":' + found.inPointSec + ',"outPointSec":' + found.outPointSec + '}';
  } catch (e) {
    return '{"ok":false,"error":"' + _esc(e) + '"}';
  }
}

function getPluginStoragePath() {
  try {
    var base = new Folder(Folder.userData.fsName + "/Adobe/CEP/extensions/com.autofoley.ai/sfx_library");
    if (!base.exists) {
      base.create();
    }
    return '{"ok":true,"sfxDir":"' + _esc(base.fsName) + '"}';
  } catch (e) {
    return '{"ok":false,"error":"' + _esc(e) + '"}';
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
    return '{"ok":true,"placed":' + (placed ? "true" : "false") + '}';
  } catch (e) {
    return '{"ok":false,"error":"' + _esc(e) + '"}';
  }
}

function importAutoFoleyOutputs(xmlPath, stemsJson, startTicks) {
  try {
    var seq = app.project.activeSequence;
    var targetBin = _findOrCreateBin(app.project.rootItem, "AutoFoley SFX");
    var stems = stemsJson ? eval("(" + stemsJson + ")") : {};
    var trackOrder = [
      "Audio 1 - Music",
      "Audio 2 - Ambience",
      "Audio 3 - Foley",
      "Audio 4 - Hero SFX",
      "Audio 5 - Transitions & Weight"
    ];
    var placedCount = 0;
    var placeAt = startTicks || "0";
    for (var t = 0; t < trackOrder.length; t++) {
      var key = trackOrder[t];
      if (!stems.hasOwnProperty(key) || !stems[key]) continue;
      var before = targetBin.children.numItems;
      app.project.importFiles([stems[key]], true, targetBin, false);
      var after = targetBin.children.numItems;
      if (after > before && seq && seq.audioTracks && t < seq.audioTracks.numTracks) {
        var projItem = targetBin.children[after - 1];
        seq.audioTracks[t].overwriteClip(projItem, placeAt);
        placedCount++;
      }
    }
    if (xmlPath) {
      app.project.importFiles([xmlPath], true, targetBin, false);
    }
    return '{"ok":true,"placedTracks":' + placedCount + ',"bin":"AutoFoley SFX"}';
  } catch (e) {
    return '{"ok":false,"error":"' + _esc(e) + '"}';
  }
}
