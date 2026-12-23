const form = document.getElementById("predict-form");
const predictBtn = document.getElementById("predict-btn");
const probValue = document.getElementById("prob-value");
const predLabel = document.getElementById("pred-label");
const riskBadge = document.getElementById("risk-badge");
const gaugeFill = document.getElementById("gauge-fill");
const engineeredGrid = document.getElementById("engineered-grid");
const errorBox = document.getElementById("error-box");

const GAUGE_ARC_LENGTH = 251.33; // Half-circle circumference for r=80
let presetsCache = [];

function updateGauge(probPct, riskLevel, label, prediction) {
  const clamped = Math.max(0, Math.min(100, probPct));
  const offset = GAUGE_ARC_LENGTH * (1 - clamped / 100);
  gaugeFill.style.strokeDashoffset = offset.toFixed(2);

  probValue.textContent = `${clamped.toFixed(2)}%`;
  predLabel.textContent = `${label} of Heart Disease (${prediction})`;

  riskBadge.className = "badge";
  if (riskLevel === "Low Risk") {
    riskBadge.classList.add("badge-low");
    gaugeFill.style.stroke = "#059669";
  } else if (riskLevel === "Moderate Risk") {
    riskBadge.classList.add("badge-moderate");
    gaugeFill.style.stroke = "#d97706";
  } else {
    riskBadge.classList.add("badge-high");
    gaugeFill.style.stroke = "#e11d48";
  }
  riskBadge.textContent = riskLevel;
}

function renderEngineeredFeatures(eng) {
  const entries = [
    ["risk_chest-pain", eng.risk_chest_pain],
    ["high-thal", eng.high_thal],
    ["vessel_severity", eng.vessel_severity],
    ["risk-Slope of ST", eng.risk_slope_of_st],
    ["chol_high", eng.chol_high],
    ["bp_high", eng.bp_high],
    ["age_bp", eng.age_bp],
    ["age_chest_pain", eng.age_chest_pain],
  ];

  engineeredGrid.innerHTML = entries
    .map(
      ([k, v]) => `
      <div class="eng-item">
        <span class="eng-name">${k}</span>
        <span class="eng-val">${v}</span>
      </div>`
    )
    .join("");
}

function getFormPayload() {
  const fd = new FormData(form);
  return {
    age: Number(fd.get("age")),
    sex: Number(fd.get("sex")),
    chest_pain_type: Number(fd.get("chest_pain_type")),
    bp: Number(fd.get("bp")),
    cholesterol: Number(fd.get("cholesterol")),
    fbs_over_120: Number(fd.get("fbs_over_120")),
    ekg_results: Number(fd.get("ekg_results")),
    max_hr: Number(fd.get("max_hr")),
    exercise_angina: Number(fd.get("exercise_angina")),
    st_depression: Number(fd.get("st_depression")),
    slope_of_st: Number(fd.get("slope_of_st")),
    number_of_vessels_fluro: Number(fd.get("number_of_vessels_fluro")),
    thallium: Number(fd.get("thallium")),
  };
}

// FastAPI returns validation errors as an array of { loc, msg } objects.
function formatErrorDetail(detail) {
  if (Array.isArray(detail)) {
    return detail
      .map((d) => `${(d.loc || []).filter((p) => p !== "body").join(".")}: ${d.msg}`)
      .join("; ");
  }
  return typeof detail === "string" ? detail : "";
}

async function runPrediction() {
  errorBox.classList.add("hidden");
  predictBtn.disabled = true;
  predictBtn.textContent = "Running Ensemble Model...";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getFormPayload()),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(formatErrorDetail(data.detail) || `Prediction failed (HTTP ${res.status})`);
    }
    updateGauge(data.probability_pct, data.risk_level, data.label, data.prediction);
    renderEngineeredFeatures(data.engineered_features);
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Predict Heart Disease Risk";
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction();
});

// Preset buttons
document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const idx = Number(btn.dataset.preset);
    const preset = presetsCache[idx];
    if (!preset) return;
    Object.entries(preset.data).forEach(([key, val]) => {
      const el = form.elements.namedItem(key);
      if (el) el.value = String(val);
    });
    runPrediction();
  });
});

// EDA tabs
const edaImg = document.getElementById("eda-image");
const edaTitle = document.getElementById("eda-title");
const edaCaption = document.getElementById("eda-caption");

document.querySelectorAll(".eda-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".eda-tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    edaImg.src = tab.dataset.img;
    edaImg.alt = tab.dataset.title;
    edaTitle.textContent = tab.dataset.title;
    edaCaption.textContent = tab.dataset.caption;
  });
});

// Load project info (correlations + presets) and run initial prediction
async function init() {
  try {
    const res = await fetch("/api/project-info");
    const info = await res.json();
    presetsCache = info.presets || [];

    const corrBars = document.getElementById("corr-bars");
    corrBars.innerHTML = (info.correlations || [])
      .map(
        (item) => `
        <div class="corr-row">
          <span>${item.feature}</span>
          <strong>${item.corr.toFixed(4)}</strong>
          <div class="corr-bar-track">
            <div class="corr-bar-fill" style="width: ${Math.round(item.corr * 100)}%"></div>
          </div>
        </div>`
      )
      .join("");
  } catch (err) {
    console.error("Failed to load project info:", err);
  }

  await runPrediction();
}

init();
