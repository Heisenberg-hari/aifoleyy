/**
 * Lightweight Adobe CEP CSInterface bridge for AutoFoley AI.
 */
function CSInterface() {}

CSInterface.prototype.evalScript = function (script, callback) {
  if (window.__adobe_cep__ && typeof window.__adobe_cep__.evalScript === "function") {
    window.__adobe_cep__.evalScript(script, callback || function () {});
  } else if (callback) {
    callback(JSON.stringify({ ok: false, error: "Not running inside Adobe Premiere Pro CEP." }));
  }
};
