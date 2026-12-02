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

// Return tracks free during [rangeStartSec, rangeEndSec], starting right below the
// last busy track in that range so SFX stacks neatly underneath the clip's own audio.
function _getEmptyAudioTrackIndices(seq, count, rangeStartSec, rangeEndSec) {
  var indices = [];
  if (!seq || !seq.audioTracks) return indices;
  var hasRange = (typeof rangeStartSec === "number" && typeof rangeEndSec === "number" && rangeEndSec > rangeStartSec);
  var freeInRange = [];
  var lastBusyIdx = -1;
  for (var i = 0; i < seq.audioTracks.numTracks; i++) {
    var track = seq.audioTracks[i];
    if (!track || !track.clips) continue;
    var busy = false;
    if (track.clips.numItems > 0) {
      if (!hasRange) {
        busy = true;
      } else {
        for (var c = 0; c < track.clips.numItems; c++) {
          var clip = track.clips[c];
          if (!clip || !clip.start || !clip.end) continue;
          if (clip.end.seconds > rangeStartSec + 0.02 && clip.start.seconds < rangeEndSec - 0.02) {
            busy = true;
            break;
          }
        }
      }
    }
    if (busy) {
      lastBusyIdx = i;
    } else {
      freeInRange.push(i);
    }
  }
  for (var j = 0; j < freeInRange.length && indices.length < count; j++) {
    if (freeInRange[j] > lastBusyIdx) indices.push(freeInRange[j]);
  }
  for (var k = 0; k < freeInRange.length && indices.length < count; k++) {
    if (freeInRange[k] <= lastBusyIdx) indices.push(freeInRange[k]);
  }
  return indices;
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
    var seqFps = 0;
    try {
      var tb = Number(seq.timebase);
      if (tb > 0) {
        seqFps = Math.round((254016000000 / tb) * 1000) / 1000;
      }
    } catch (_) {}
    return '{"ok":true,"sequenceName":"' + _esc(seq.name) + '","mediaPath":"' + _esc(found.mediaPath) + '","startTicks":"' + _esc(found.startTicks) + '","inPointSec":' + found.inPointSec + ',"outPointSec":' + found.outPointSec + ',"sequenceFps":' + seqFps + '}';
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
      var empty = _getEmptyAudioTrackIndices(seq, 1);
      if (empty.length === 0) {
        return '{"ok":false,"placed":false,"error":"No empty audio track is available. Add an empty audio track and try again; existing audio was left untouched."}';
      }
      var idx = empty[0];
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

function _setClipVolumeDb(audioClip, targetDb) {
  try {
    if (!audioClip || !audioClip.components) return;
    var db = Number(targetDb);
    if (isNaN(db)) return;
    var clampedDb = Math.max(-48, Math.min(15, db));
    var linearVal = Math.pow(10, (clampedDb - 15) / 20);
    for (var i = 0; i < audioClip.components.numItems; i++) {
      var comp = audioClip.components[i];
      if (!comp || !comp.properties) continue;
      if (comp.matchName === "ADBE Volume" || comp.displayName === "Volume") {
        var lvlProp = null;
        for (var p = 0; p < comp.properties.numItems; p++) {
          if (comp.properties[p] && comp.properties[p].displayName === "Level") {
            lvlProp = comp.properties[p];
            break;
          }
        }
        if (!lvlProp && comp.properties.numItems > 1) {
          lvlProp = comp.properties[1];
        }
        if (lvlProp) {
          try { lvlProp.setTimeVarying(false); } catch (_) {}
          lvlProp.setValue(linearVal, true);
        }
        break;
      }
    }
  } catch (_) {}
}

function _isTrackRangeFree(track, startSec, endSec) {
  if (!track || !track.clips) return false;
  for (var c = 0; c < track.clips.numItems; c++) {
    var clip = track.clips[c];
    if (!clip || !clip.start || !clip.end) continue;
    if (clip.end.seconds > startSec + 0.02 && clip.start.seconds < endSec - 0.02) {
      return false;
    }
  }
  return true;
}

function importAutoFoleyOutputs(xmlPath, eventsJson, startTicks) {
  try {
    var seq = app.project.activeSequence;
    if (!seq || !seq.audioTracks) {
      return '{"ok":false,"placedClips":0,"error":"No active sequence audio tracks found."}';
    }
    var targetBin = _findOrCreateBin(app.project.rootItem, "AutoFoley SFX");
    var events = eventsJson ? eval("(" + eventsJson + ")") : [];
    // Sort chronologically so tracks pack tightly without false overlap triggers
    events.sort(function (a, b) {
      return (Number(a.start) || 0) - (Number(b.start) || 0);
    });

    var baseTime = new Time();
    baseTime.ticks = String(startTicks || "0");
    var baseSec = baseTime.seconds || 0;

    var maxEndSec = baseSec + 1.0;
    for (var ei0 = 0; ei0 < events.length; ei0++) {
      var evEnd0 = baseSec + (Number(events[ei0].end) || (Number(events[ei0].start) || 0) + 1.0);
      if (evEnd0 > maxEndSec) maxEndSec = evEnd0;
    }

    var emptyTracks = _getEmptyAudioTrackIndices(seq, 999, baseSec, maxEndSec);
    // Never fall back to busy tracks; add genuinely empty tracks via QE only if < 4 free tracks exist
    if (emptyTracks.length < 4) {
      try {
        app.enableQE();
        var qeSeqInit = qe.project.getActiveSequence();
        while (emptyTracks.length < 4 && qeSeqInit && qeSeqInit.addTracks) {
          qeSeqInit.addTracks(0, 0, 1);
          emptyTracks.push(seq.audioTracks.numTracks - 1);
        }
      } catch (_) {}
    }
    if (emptyTracks.length === 0) {
      return '{"ok":false,"placedClips":0,"error":"No empty audio tracks available."}';
    }

    var trackMap = {
      "Audio 2 - Ambience": emptyTracks[0],
      "Audio 3 - Foley": emptyTracks[Math.min(1, emptyTracks.length - 1)],
      "Audio 4 - Hero SFX": emptyTracks[Math.min(2, emptyTracks.length - 1)],
      "Audio 5 - Transitions & Weight": emptyTracks[Math.min(3, emptyTracks.length - 1)]
    };

    var trackEndSec = {};
    for (var ei = 0; ei < emptyTracks.length; ei++) {
      trackEndSec[emptyTracks[ei]] = -1;
    }

    var placedCount = 0;
    for (var i = 0; i < events.length; i++) {
      var ev = events[i];
      if (!ev || !ev.wav) continue;
      var before = targetBin.children.numItems;
      app.project.importFiles([ev.wav], true, targetBin, false);
      var after = targetBin.children.numItems;
      if (after > before) {
        var projItem = targetBin.children[after - 1];
        var evStart = Number(ev.start) || 0;
        var evEnd = Math.max(evStart + 0.1, Number(ev.end) || (evStart + 1.0));
        var absStart = baseSec + evStart;
        var absEnd = baseSec + evEnd;
        var prefIdx = trackMap.hasOwnProperty(ev.track) ? trackMap[ev.track] : emptyTracks[emptyTracks.length - 1];
        var chosenIdx = -1;
        if (trackEndSec[prefIdx] <= evStart + 0.04 && _isTrackRangeFree(seq.audioTracks[prefIdx], absStart, absEnd)) {
          chosenIdx = prefIdx;
        } else {
          for (var j = 0; j < emptyTracks.length; j++) {
            var cand = emptyTracks[j];
            if (trackEndSec[cand] <= evStart + 0.04 && _isTrackRangeFree(seq.audioTracks[cand], absStart, absEnd)) {
              chosenIdx = cand;
              break;
            }
          }
        }
        if (chosenIdx === -1) {
          // Dynamically add a new empty audio track via QE if all current tracks overlap
          try {
            app.enableQE();
            var qeSeq = qe.project.getActiveSequence();
            if (qeSeq && qeSeq.addTracks) {
              qeSeq.addTracks(0, 0, 1);
              var newIdx = seq.audioTracks.numTracks - 1;
              emptyTracks.push(newIdx);
              trackEndSec[newIdx] = -1;
              chosenIdx = newIdx;
            }
          } catch (_) {}
        }
        if (chosenIdx === -1) {
          // Skip rather than overwriting existing audio on a busy track
          continue;
        }
        var t = new Time();
        t.seconds = absStart;
        seq.audioTracks[chosenIdx].overwriteClip(projItem, t);
        if (typeof ev.target_db === "number") {
          var trk = seq.audioTracks[chosenIdx];
          for (var ci = trk.clips.numItems - 1; ci >= 0; ci--) {
            var placed = trk.clips[ci];
            if (placed && placed.start && Math.abs(placed.start.seconds - absStart) < 0.06) {
              _setClipVolumeDb(placed, ev.target_db);
              break;
            }
          }
        }
        trackEndSec[chosenIdx] = Math.max(trackEndSec[chosenIdx], evEnd);
        placedCount++;
      }
    }
    if (xmlPath) {
      app.project.importFiles([xmlPath], true, targetBin, false);
    }
    return '{"ok":true,"placedClips":' + placedCount + ',"bin":"AutoFoley SFX"}';
  } catch (e) {
    return '{"ok":false,"error":"' + _esc(e) + '"}';
  }
}
