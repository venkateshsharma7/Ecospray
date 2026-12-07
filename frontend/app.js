const API = (window.ECOSPRAY_API_URL || "").replace(/\/$/, "");
const el = (id) => document.getElementById(id);
const state = { latest: null };

el("year").textContent = new Date().getFullYear();
function api(path, options) { return fetch(`${API}${path}`, options); }
function text(value) { return String(value || "").replace(/_/g, " ").replace(/___/g, " · "); }
function setMessage(message, isError = false) { el("form-message").textContent = message; el("form-message").classList.toggle("error", isError); }
function applyResult(record) {
  if (!record) return;
  state.latest = record;
  const severity = Math.max(0, Math.min(100, Number(record.severity) || 0));
  el("severity-value").textContent = `${severity}%`;
  el("severity-arc").style.strokeDashoffset = 327 - (327 * severity / 100);
  el("disease-value").textContent = text(record.disease || "No finding");
  el("result-description").textContent = record.prediction_source === "efficientnet_b0" ? "EfficientNet-B0 classification with visual damage screening." : "Visual damage screening; confidence threshold not met for model classification.";
  el("result-source").textContent = record.prediction_source === "efficientnet_b0" ? "AI CLASSIFIED" : "VISUAL SCREEN";
  const probabilities = record.probabilities || {};
  const entries = Object.entries(probabilities).sort((a, b) => Number(b[1]) - Number(a[1])).slice(0, 3);
  el("probabilities").innerHTML = `<p class="label">Confidence distribution</p>${entries.length ? entries.map(([name, confidence]) => `<div class="probability"><span>${text(name)}</span><span class="bar"><i style="width:${Math.min(100, Number(confidence) || 0)}%"></i></span><b>${Number(confidence).toFixed(1)}%</b></div>`).join("") : '<div class="empty-bars">No confidence detail available.</div>'}`;
  applyRecommendation(record.pesticide_recommendation);
}
function applyRecommendation(plan) {
  if (!plan) return;
  el("tier").textContent = plan.tier || "—";
  el("recommendation-summary").textContent = plan.summary || "—";
  el("water").textContent = `${plan.water_l_min}–${plan.water_l_max} L`;
  el("dose").textContent = plan.dose_ml_per_l_max ? `${plan.dose_ml_per_l_min}–${plan.dose_ml_per_l_max} ml` : "Monitor";
  el("total").textContent = plan.total_pesticide_ml_max ? `${plan.total_pesticide_ml_min}–${plan.total_pesticide_ml_max} ml` : "—";
}
function renderHistory(records) {
  el("history-list").innerHTML = records && records.length ? records.map((r, index) => `<article class="history-row"><span class="history-index">${String(index + 1).padStart(2, "0")}</span><div class="history-name">${text(r.disease || "Field scan")}<small>${new Date(r.timestamp || Date.now()).toLocaleString()}</small></div><span class="history-source">${r.prediction_source === "efficientnet_b0" ? "AI CLASSIFIED" : "VISUAL SCREEN"}</span><span class="history-severity">${Number(r.severity || 0)}%</span></article>`).join("") : '<div class="history-empty">Your completed scans will collect here.</div>';
}
async function refresh() {
  try {
    const health = await api("/health");
    if (!health.ok) throw new Error("API unavailable");
    const healthData = await health.json();
    el("api-status").classList.add("live");
    el("api-status").innerHTML = `<i></i>${healthData.ml_model_configured ? "Model connected" : "System online"}`;
    const dashboard = await api("/dashboard-data");
    if (!dashboard.ok) throw new Error("Unable to retrieve dashboard data");
    const data = await dashboard.json();
    applyResult(data.latest);
    el("total-upload").textContent = data.stats?.total_uploads || 0;
    el("average-severity").textContent = `${data.stats?.avg_severity || 0}%`;
    renderHistory(data.history || []);
  } catch (error) {
    el("api-status").innerHTML = "<i></i> API unavailable";
    console.warn(error);
  }
}
const zone = el("drop-zone"), input = el("image-input");
zone.addEventListener("click", () => input.click());
zone.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") input.click(); });
for (const eventName of ["dragenter", "dragover"]) zone.addEventListener(eventName, (event) => { event.preventDefault(); zone.classList.add("dragover"); });
for (const eventName of ["dragleave", "drop"]) zone.addEventListener(eventName, (event) => { event.preventDefault(); zone.classList.remove("dragover"); });
zone.addEventListener("drop", (event) => { if (event.dataTransfer.files[0]) { input.files = event.dataTransfer.files; showPreview(input.files[0]); } });
input.addEventListener("change", () => showPreview(input.files[0]));
function showPreview(file) { if (!file) return; if (!file.type.startsWith("image/")) return setMessage("Please select an image file.", true); const reader = new FileReader(); reader.onload = () => { el("preview").src = reader.result; zone.classList.add("has-image"); el("upload-title").textContent = file.name; el("upload-note").textContent = "Ready for analysis"; }; reader.readAsDataURL(file); }
el("scan-form").addEventListener("submit", async (event) => { event.preventDefault(); const file = input.files[0]; if (!file) return setMessage("Choose a clear leaf photo before analyzing.", true); const button = el("scan-button"); button.disabled = true; button.textContent = "Analyzing sample…"; setMessage("Uploading image and calculating field insight…"); try { const form = new FormData(); form.append("image", file); form.append("area", el("area").value || "100"); form.append("mode", el("mode").value); const response = await api("/upload", { method: "POST", body: form }); const payload = await response.json(); if (!response.ok) throw new Error(payload.error || "Analysis could not be completed."); applyResult(payload); setMessage("Assessment complete. Your field log has been updated."); await refresh(); } catch (error) { setMessage(error.message, true); } finally { button.disabled = false; button.innerHTML = "Analyze plant health <span>→</span>"; } });
refresh();
