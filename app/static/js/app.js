const AMENITY_OPTIONS = [
  { key: "has_wifi", label: "Wi-Fi" },
  { key: "has_ac", label: "AC" },
  { key: "has_kitchen", label: "Dapur" },
  { key: "has_parking", label: "Parkir" },
  { key: "has_tv", label: "TV" },
  { key: "has_washer", label: "Mesin Cuci" },
  { key: "has_dryer", label: "Pengering" },
  { key: "has_pool", label: "Kolam Renang" },
  { key: "has_elevator", label: "Lift" },
  { key: "has_gym", label: "Gym" },
];

const FEATURE_LABELS_ID = {
  "Max Guests (Accommodates)": "Kapasitas Tamu",
  "Bathrooms": "Kamar Mandi",
  "Bedrooms": "Kamar Tidur",
  "Beds": "Kasur",
  "Latitude (Location)": "Lokasi (Lat)",
  "Longitude (Location)": "Lokasi (Lon)",
  "Number of Reviews": "Jml Ulasan",
  "Review Rating (/100)": "Rating",
  "Host Response Rate (%)": "Respon Host",
  "Host Experience (Years)": "Lama Host",
  "Total Amenities Count": "Jml Fasilitas",
  "Guests per Bedroom": "Tamu/Kamar",
  "Beds per Bedroom": "Kasur/Kamar",
  "Description Length": "Deskripsi",
  "Cleaning Fee Included": "Cleaning Fee",
  "Host Profile Photo": "Foto Host",
  "Host Identity Verified": "Host Verified",
  "Instant Bookable": "Instant Book",
  "Has Existing Reviews": "Ada Ulasan",
  "Wi-Fi": "Wi-Fi",
  "Air Conditioning": "AC",
  "Kitchen": "Dapur",
  "Free Parking": "Parkir",
  "TV / Cable TV": "TV",
  "Washer": "Mesin Cuci",
  "Dryer": "Pengering",
  "Swimming Pool": "Kolam Renang",
  "Elevator": "Lift",
  "Gym / Fitness": "Gym",
  "City": "Kota",
  "Room Type": "Tipe Kamar",
  "Property Type": "Properti",
  "Bed Type": "Tipe Kasur",
  "Cancellation Policy": "Pembatalan",
};

const ROOM_LABELS_ID = {
  "Entire home/apt": "Seluruh Rumah",
  "Private room": "Kamar Pribadi",
  "Shared room": "Kamar Bersama",
};

const PLOT_ITEMS = [
  { file: "eda_target_distribution.png", title: "EDA — Distribusi Harga per Kota" },
  { file: "mlp_loss_curve.png", title: "Learning Curve — MLP (FNN)" },
  { file: "tabnet_loss_curve.png", title: "Learning Curve — TabNet" },
  { file: "actual_vs_predicted.png", title: "Actual vs Predicted (MLP & TabNet)" },
  { file: "tabnet_feature_importance.png", title: "TabNet Global Feature Importance" },
  { file: "shap_summary_mlp.png", title: "SHAP Summary — MLP" },
];

const USD_TO_IDR = 16000;
let currencyMode = "USD";
let appMetadata = null;
let lastPrediction = null;
let presetResults = [];
let activeLabel = "Cozy Manhattan Loft (NYC)";
let map = null;
let marker = null;

let donutChart = null;
let mlpXaiChart = null;
let tabnetXaiChart = null;
let metricsLogChart = null;
let metricsUsdChart = null;

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function createDiagonalStripePattern() {
  const c = document.createElement("canvas");
  c.width = 10;
  c.height = 10;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#18191c";
  ctx.fillRect(0, 0, 10, 10);
  ctx.strokeStyle = "#f4f4f5";
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.moveTo(-2, 10);
  ctx.lineTo(10, -2);
  ctx.moveTo(0, 12);
  ctx.lineTo(12, 0);
  ctx.stroke();
  return ctx.createPattern(c, "repeat");
}

function formatMoney(usd) {
  if (currencyMode === "IDR") {
    const idr = Math.round(usd * USD_TO_IDR);
    return "Rp " + idr.toLocaleString("id-ID");
  }
  return "$" + Number(usd).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function formatMoneySplitHtml(usd) {
  if (currencyMode === "IDR") {
    const m = (usd * USD_TO_IDR) / 1_000_000;
    const parts = m.toFixed(2).split(".");
    return `Rp ${parts[0]}<span class="price-dec">.${parts[1]} jt</span>`;
  }
  const [whole, dec] = Number(usd).toFixed(2).split(".");
  return `$${Number(whole).toLocaleString("en-US")}<span class="price-dec">.${dec}</span>`;
}

function getTier(usd) {
  if (usd < 100) return "Hemat";
  if (usd < 250) return "Menengah";
  if (usd < 450) return "Premium";
  return "Mewah";
}

function switchTab(tabName) {
  $$(".side-btn[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "predictor" && map) {
    setTimeout(() => map.invalidateSize(), 150);
  }
  if (tabName === "analytics") {
    setTimeout(() => {
      if (metricsLogChart) { metricsLogChart.resize(); metricsLogChart.update(); }
      if (metricsUsdChart) { metricsUsdChart.resize(); metricsUsdChart.update(); }
    }, 60);
  }
  if (tabName === "xai") {
    setTimeout(() => {
      if (mlpXaiChart) { mlpXaiChart.resize(); mlpXaiChart.update(); }
      if (tabnetXaiChart) { tabnetXaiChart.resize(); tabnetXaiChart.update(); }
    }, 60);
  }
}

function initNavigation() {
  $$(".side-btn[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  $$("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.jump));
  });
  $("#btn-open-full-form").addEventListener("click", () => switchTab("predictor"));

  $("#btn-currency").addEventListener("click", () => {
    currencyMode = currencyMode === "USD" ? "IDR" : "USD";
    $("#currency-label").textContent = currencyMode === "USD" ? "USD ($)" : "IDR (Rp)";
    if (lastPrediction) {
      updateAllViews(lastPrediction, collectPayload());
    }
    renderScenariosList();
  });

  $("#global-search").addEventListener("input", renderScenariosList);
}

function initMap(lat, lon) {
  map = L.map("map", { scrollWheelZoom: false }).setView([lat, lon], 12);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap",
    maxZoom: 18,
  }).addTo(map);
  marker = L.marker([lat, lon], { draggable: true }).addTo(map);

  marker.on("dragend", () => {
    const pos = marker.getLatLng();
    $("#latitude").value = pos.lat.toFixed(5);
    $("#longitude").value = pos.lng.toFixed(5);
    runPrediction();
  });
  map.on("click", (e) => {
    marker.setLatLng(e.latlng);
    $("#latitude").value = e.latlng.lat.toFixed(5);
    $("#longitude").value = e.latlng.lng.toFixed(5);
    runPrediction();
  });

  $("#map-expander").addEventListener("toggle", (e) => {
    if (e.target.open && map) {
      setTimeout(() => map.invalidateSize(), 120);
    }
  });
}

function populateSelect(id, options, labelMap = null) {
  $(`#${id}`).innerHTML = options
    .map((opt) => `<option value="${opt}">${labelMap?.[opt] || opt}</option>`)
    .join("");
}

function buildAmenitiesPills() {
  const container = $("#amenities-pills");
  container.innerHTML = AMENITY_OPTIONS.map(
    (item) => `<button type="button" class="amenity-pill" data-key="${item.key}">${item.label}</button>`
  ).join("");
  container.querySelectorAll(".amenity-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      btn.classList.toggle("active");
      runPrediction();
    });
  });
}

function syncQuickCardFromForm() {
  $("#q-city").value = $("#city").value;
  $("#q-guests").value = $("#accommodates").value;
  $("#q-room").value = $("#room_type").value;
  $("#q-bedrooms").value = $("#bedrooms").value;
}

function applyPreset(preset) {
  activeLabel = preset.label;
  $$(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.id === preset.id));

  $("#city").value = preset.city;
  $("#latitude").value = preset.latitude;
  $("#longitude").value = preset.longitude;
  if (map && marker) {
    marker.setLatLng([preset.latitude, preset.longitude]);
    map.setView([preset.latitude, preset.longitude], 12);
  }

  $("#property_type").value = preset.property_type;
  $("#room_type").value = preset.room_type;
  $("#bed_type").value = preset.bed_type;
  $("#cancellation_policy").value = preset.cancellation_policy;
  $("#accommodates").value = preset.accommodates;
  $("#bedrooms").value = preset.bedrooms;
  $("#beds").value = preset.beds;
  $("#bathrooms").value = preset.bathrooms;
  $("#review_scores_rating").value = preset.review_scores_rating;
  $("#rating-val").textContent = preset.review_scores_rating;
  $("#number_of_reviews").value = preset.number_of_reviews;
  $("#host_response_rate").value = preset.host_response_rate;
  $("#response-val").textContent = preset.host_response_rate;
  $("#host_tenure_years").value = preset.host_tenure_years;
  $("#description_len").value = preset.description_len;
  $("#cleaning_fee").checked = preset.cleaning_fee;
  $("#instant_bookable").checked = preset.instant_bookable;
  $("#host_identity_verified").checked = preset.host_identity_verified;
  $("#host_has_profile_pic").checked = preset.host_has_profile_pic;
  $("#amenities_count").value = preset.amenities_count;
  $("#amenities-count-val").textContent = preset.amenities_count;

  const selected = new Set(preset.amenities);
  $$(".amenity-pill").forEach((pill) => {
    pill.classList.toggle("active", selected.has(pill.dataset.key));
  });

  syncQuickCardFromForm();
}

function collectPayload() {
  return {
    city: $("#city").value,
    latitude: parseFloat($("#latitude").value),
    longitude: parseFloat($("#longitude").value),
    property_type: $("#property_type").value,
    room_type: $("#room_type").value,
    bed_type: $("#bed_type").value,
    cancellation_policy: $("#cancellation_policy").value,
    accommodates: parseInt($("#accommodates").value, 10) || 1,
    bedrooms: parseInt($("#bedrooms").value, 10) || 0,
    beds: parseInt($("#beds").value, 10) || 1,
    bathrooms: parseFloat($("#bathrooms").value) || 1,
    review_scores_rating: parseFloat($("#review_scores_rating").value),
    number_of_reviews: parseInt($("#number_of_reviews").value, 10) || 0,
    host_response_rate: parseFloat($("#host_response_rate").value),
    host_tenure_years: parseFloat($("#host_tenure_years").value) || 0,
    description_len: parseInt($("#description_len").value, 10) || 0,
    cleaning_fee: $("#cleaning_fee").checked,
    instant_bookable: $("#instant_bookable").checked,
    host_identity_verified: $("#host_identity_verified").checked,
    host_has_profile_pic: $("#host_has_profile_pic").checked,
    amenities: $$(".amenity-pill.active").map((el) => el.dataset.key),
    amenities_count: parseInt($("#amenities_count").value, 10),
  };
}

function renderDonut(tabnetLocal) {
  const top1 = tabnetLocal[0] || { label: "Room Type", attention_pct: 40 };
  const top2 = tabnetLocal[1] || { label: "City", attention_pct: 25 };
  const restPct = Math.max(5, +(100 - top1.attention_pct - top2.attention_pct).toFixed(1));

  const lbl1 = FEATURE_LABELS_ID[top1.label] || top1.label;
  const lbl2 = FEATURE_LABELS_ID[top2.label] || top2.label;

  $("#donut-top-pct").textContent = `${Math.round(top1.attention_pct)}%`;
  $("#donut-top-label").textContent = lbl1;

  $("#donut-legend").innerHTML = `
    <span class="donut-leg-item"><i class="leg-swatch striped"></i>${lbl1}</span>
    <span class="donut-leg-item"><i class="leg-swatch" style="background:#22c55e"></i>${lbl2}</span>
    <span class="donut-leg-item"><i class="leg-swatch" style="background:#facc15"></i>Lainnya</span>
  `;

  const stripePat = createDiagonalStripePattern();
  if (donutChart) donutChart.destroy();
  donutChart = new Chart($("#chart-donut-xai").getContext("2d"), {
    type: "doughnut",
    data: {
      labels: [lbl1, lbl2, "Lainnya"],
      datasets: [
        {
          data: [top1.attention_pct, top2.attention_pct, restPct],
          backgroundColor: [stripePat, "#22c55e", "#facc15"],
          borderColor: "#1a1b1e",
          borderWidth: 4,
          borderRadius: 12,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      cutout: "70%",
      plugins: { legend: { display: false } },
    },
  });
}

function renderCapsuleBars(data) {
  const items = [
    ...data.what_if_room_types.map((w) => ({
      label: w.room_type === "Entire home/apt" ? "Rumah" : w.room_type === "Private room" ? "Pribadi" : "Bersama",
      val: w.ensemble_usd,
    })),
    ...data.city_benchmarks.map((c) => ({
      label: c.city,
      val: c.ensemble_usd,
    })),
  ];

  const maxVal = Math.max(...items.map((i) => i.val), 100);
  $("#capsule-bars").innerHTML = items
    .map((item) => {
      const pct = Math.max(14, Math.min(100, (item.val / maxVal) * 100));
      const shortMoney = currencyMode === "IDR" ? `${((item.val * USD_TO_IDR) / 1e6).toFixed(1)}jt` : `$${Math.round(item.val)}`;
      return `
        <div class="cap-col">
          <span class="cap-val mono">${shortMoney}</span>
          <div class="cap-track">
            <div class="cap-fill" style="height: ${pct.toFixed(1)}%;"></div>
          </div>
          <span class="cap-lbl">${item.label}</span>
        </div>
      `;
    })
    .join("");
}

function renderXaiCharts(xai) {
  const topMlp = xai.mlp_local.slice(0, 7);
  const topTab = xai.tabnet_local.slice(0, 7);
  const textColor = "#9ca3af";
  const gridColor = "rgba(255,255,255,0.06)";

  if (mlpXaiChart) mlpXaiChart.destroy();
  mlpXaiChart = new Chart($("#chart-mlp-xai").getContext("2d"), {
    type: "bar",
    data: {
      labels: topMlp.map((d) => FEATURE_LABELS_ID[d.label] || d.label),
      datasets: [
        {
          data: topMlp.map((d) => d.impact),
          backgroundColor: topMlp.map((d) => (d.impact >= 0 ? "#22c55e" : "#facc15")),
          borderRadius: 8,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: gridColor }, ticks: { color: textColor, font: { family: "JetBrains Mono", size: 11 } } },
        y: { grid: { display: false }, ticks: { color: "#fff", font: { size: 12, weight: 600 } } },
      },
    },
  });

  if (tabnetXaiChart) tabnetXaiChart.destroy();
  tabnetXaiChart = new Chart($("#chart-tabnet-xai").getContext("2d"), {
    type: "bar",
    data: {
      labels: topTab.map((d) => FEATURE_LABELS_ID[d.label] || d.label),
      datasets: [
        {
          data: topTab.map((d) => d.attention_pct),
          backgroundColor: "#22c55e",
          borderRadius: 8,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: {
          beginAtZero: true,
          grid: { color: gridColor },
          ticks: { color: textColor, callback: (v) => `${v}%`, font: { family: "JetBrains Mono", size: 11 } },
        },
        y: { grid: { display: false }, ticks: { color: "#fff", font: { size: 12, weight: 600 } } },
      },
    },
  });
}

function updateAllViews(data, payload) {
  const { mlp, tabnet, ensemble } = data.predictions;
  const roomId = ROOM_LABELS_ID[payload.room_type] || payload.room_type;

  // Dashboard Hero
  $("#dash-ens-price").innerHTML = formatMoneySplitHtml(ensemble.usd);
  $("#dash-models-line").textContent = `MLP ${formatMoney(mlp.usd)} · TabNet ${formatMoney(tabnet.usd)}`;
  $("#dash-active-sub").textContent = `${payload.city} · ${roomId} · ${payload.accommodates} Tamu`;

  // Bars Hero
  $("#bars-hero-price").innerHTML = formatMoneySplitHtml(ensemble.usd);

  // Predictor Side
  $("#pred-ens-price").textContent = formatMoney(ensemble.usd);
  $("#pred-meta-line").textContent = `${payload.city} · ${roomId} · ${payload.bedrooms} Kamar`;
  $("#pred-mlp-price").textContent = formatMoney(mlp.usd);
  $("#pred-tabnet-price").textContent = formatMoney(tabnet.usd);

  $("#whatif-list").innerHTML = data.what_if_room_types
    .map((w) => {
      const active = w.room_type === payload.room_type ? "active" : "";
      return `
        <div class="whatif-row ${active}">
          <span>${ROOM_LABELS_ID[w.room_type] || w.room_type}</span>
          <strong class="mono">${formatMoney(w.ensemble_usd)}</strong>
        </div>
      `;
    })
    .join("");

  renderDonut(data.xai.tabnet_local);
  renderCapsuleBars(data);
  renderXaiCharts(data.xai);
}

function renderScenariosList() {
  const q = ($("#global-search").value || "").toLowerCase().trim();
  const filtered = presetResults.filter(
    (item) =>
      !q ||
      item.label.toLowerCase().includes(q) ||
      item.payload.city.toLowerCase().includes(q) ||
      item.payload.property_type.toLowerCase().includes(q)
  );

  $("#dash-scenarios-list").innerHTML = filtered
    .map(
      (item, idx) => `
      <div class="tx-item ${item.label === activeLabel ? "active" : ""}" data-idx="${idx}">
        <div class="tx-left">
          <div class="tx-avatar">${item.payload.city.slice(0, 3).toUpperCase()}</div>
          <div style="min-width:0">
            <div class="tx-name">${item.label.replace(/\s*\([^)]*\)/, "")}</div>
            <div class="tx-sub">${item.payload.city} · ${ROOM_LABELS_ID[item.payload.room_type] || item.payload.room_type}</div>
          </div>
        </div>
        <div class="tx-right">
          <div class="tx-price mono">${formatMoney(item.data.predictions.ensemble.usd)}</div>
          <div class="tx-tier">${getTier(item.data.predictions.ensemble.usd)}</div>
        </div>
      </div>
    `
    )
    .join("");

  $("#dash-scenarios-list").querySelectorAll(".tx-item").forEach((el) => {
    el.addEventListener("click", () => {
      const picked = filtered[parseInt(el.dataset.idx, 10)];
      if (picked) {
        applyPreset({ ...picked.payload, id: picked.id, label: picked.label });
        lastPrediction = picked.data;
        updateAllViews(picked.data, picked.payload);
        renderScenariosList();
      }
    });
  });
}

async function runPrediction() {
  try {
    const payload = collectPayload();
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction error");
    lastPrediction = data;
    updateAllViews(data, payload);
  } catch (err) {
    console.error(err);
  }
}

function renderAnalytics(metricsData) {
  const rows = metricsData.test_metrics;
  const textColor = "#9ca3af";
  const gridColor = "rgba(255,255,255,0.06)";

  $("#metrics-table tbody").innerHTML = rows
    .map(
      (r, idx) => `
      <tr class="${idx === 2 ? "highlight-row" : ""}">
        <td><strong>${r.Model}</strong></td>
        <td class="mono">${r["RMSE (log)"]}</td>
        <td class="mono">${r["MAE (log)"]}</td>
        <td class="mono">${r["R2 (log)"]}</td>
        <td class="mono">$${r["RMSE (USD)"]}</td>
        <td class="mono">$${r["MAE (USD)"]}</td>
        <td class="mono">${r["MAPE (%)"]}%</td>
        <td class="mono">${r["R2 (USD)"]}</td>
      </tr>
    `
    )
    .join("");

  const bestMlp = metricsData.mlp_tuning.reduce((a, b) => (a.val_rmse < b.val_rmse ? a : b));
  $("#mlp-tuning-table tbody").innerHTML = metricsData.mlp_tuning
    .map(
      (r) => `
      <tr class="${r.config === bestMlp.config ? "highlight-row" : ""}">
        <td>${r.config}</td>
        <td class="mono">${Number(r.val_rmse).toFixed(5)}</td>
        <td class="mono">${r.epochs}</td>
      </tr>
    `
    )
    .join("");

  const bestTab = metricsData.tabnet_tuning.reduce((a, b) => (a.val_rmse < b.val_rmse ? a : b));
  $("#tabnet-tuning-table tbody").innerHTML = metricsData.tabnet_tuning
    .map(
      (r) => `
      <tr class="${r.config === bestTab.config ? "highlight-row" : ""}">
        <td>${r.config}</td>
        <td class="mono">${Number(r.val_rmse).toFixed(5)}</td>
      </tr>
    `
    )
    .join("");

  const labels = rows.map((r) => r.Model);
  if (metricsLogChart) metricsLogChart.destroy();
  metricsLogChart = new Chart($("#chart-metrics-log").getContext("2d"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "RMSE (log)", data: rows.map((r) => r["RMSE (log)"]), backgroundColor: "#22c55e", borderRadius: 8 },
        { label: "MAE (log)", data: rows.map((r) => r["MAE (log)"]), backgroundColor: "#facc15", borderRadius: 8 },
        { label: "R² (log)", data: rows.map((r) => r["R2 (log)"]), backgroundColor: "#ffffff", borderRadius: 8 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#fff" } } },
      scales: {
        x: { grid: { display: false }, ticks: { color: textColor } },
        y: { beginAtZero: true, grid: { color: gridColor }, ticks: { color: textColor } },
      },
    },
  });

  if (metricsUsdChart) metricsUsdChart.destroy();
  metricsUsdChart = new Chart($("#chart-metrics-usd").getContext("2d"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "RMSE (USD)", data: rows.map((r) => r["RMSE (USD)"]), backgroundColor: "#22c55e", borderRadius: 8 },
        { label: "MAE (USD)", data: rows.map((r) => r["MAE (USD)"]), backgroundColor: "#facc15", borderRadius: 8 },
        { label: "MAPE (%)", data: rows.map((r) => r["MAPE (%)"]), backgroundColor: "#ffffff", borderRadius: 8 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#fff" } } },
      scales: {
        x: { grid: { display: false }, ticks: { color: textColor } },
        y: { beginAtZero: true, grid: { color: gridColor }, ticks: { color: textColor } },
      },
    },
  });

  const gallery = $("#plots-gallery");
  gallery.innerHTML = PLOT_ITEMS.map(
    (p) => `
      <div class="plot-item" data-src="/plots/${p.file}" data-title="${p.title}">
        <img src="/plots/${p.file}" alt="${p.title}" loading="lazy" />
        <div class="plot-item-title">${p.title}</div>
      </div>
    `
  ).join("");

  const openLightbox = (src, title) => {
    $("#lightbox-img").src = src;
    $("#lightbox-caption").textContent = title;
    $("#lightbox").hidden = false;
  };
  gallery.querySelectorAll(".plot-item").forEach((c) => {
    c.addEventListener("click", () => openLightbox(c.dataset.src, c.dataset.title));
  });
  $$(".lightbox-trigger").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.src, img.dataset.title));
  });
  $("#lightbox-close").addEventListener("click", () => ($("#lightbox").hidden = true));
  $("#lightbox .lightbox-backdrop").addEventListener("click", () => ($("#lightbox").hidden = true));
}

async function bootstrap() {
  initNavigation();
  buildAmenitiesPills();

  const res = await fetch("/api/metadata");
  appMetadata = await res.json();
  const { feature_metadata, metrics_comparison, presets } = appMetadata;

  populateSelect("city", feature_metadata.categorical_options.city_clean);
  populateSelect("q-city", feature_metadata.categorical_options.city_clean);
  populateSelect("room_type", feature_metadata.categorical_options.room_type_clean, ROOM_LABELS_ID);
  populateSelect("q-room", feature_metadata.categorical_options.room_type_clean, ROOM_LABELS_ID);
  populateSelect("property_type", feature_metadata.categorical_options.property_type_clean);
  populateSelect("bed_type", feature_metadata.categorical_options.bed_type_clean);
  populateSelect("cancellation_policy", feature_metadata.categorical_options.cancellation_policy_clean);

  const syncCityCoords = (cityVal) => {
    const centroid = feature_metadata.city_centroids[cityVal];
    if (centroid) {
      $("#latitude").value = centroid.latitude;
      $("#longitude").value = centroid.longitude;
      if (map && marker) {
        marker.setLatLng([centroid.latitude, centroid.longitude]);
        map.setView([centroid.latitude, centroid.longitude], 12);
      }
    }
  };

  $("#city").addEventListener("change", () => {
    syncCityCoords($("#city").value);
    syncQuickCardFromForm();
    runPrediction();
  });

  ["room_type", "property_type", "accommodates", "bedrooms", "beds", "bathrooms"].forEach((id) => {
    $(`#${id}`).addEventListener("change", () => {
      syncQuickCardFromForm();
      runPrediction();
    });
  });

  // Quick calculator on Dashboard syncs back to main form
  const runQuickCalc = () => {
    const qCity = $("#q-city").value;
    if ($("#city").value !== qCity) {
      $("#city").value = qCity;
      syncCityCoords(qCity);
    }
    $("#accommodates").value = $("#q-guests").value;
    $("#room_type").value = $("#q-room").value;
    $("#bedrooms").value = $("#q-bedrooms").value;
    activeLabel = "Custom";
    runPrediction();
  };
  $("#btn-quick-calc").addEventListener("click", runQuickCalc);
  $("#btn-quick-sync").addEventListener("click", runQuickCalc);

  $("#amenities_count").addEventListener("input", (e) => ($("#amenities-count-val").textContent = e.target.value));
  $("#review_scores_rating").addEventListener("input", (e) => ($("#rating-val").textContent = e.target.value));
  $("#host_response_rate").addEventListener("input", (e) => ($("#response-val").textContent = e.target.value));

  $("#preset-buttons").innerHTML = presets
    .map((p) => `<button type="button" class="preset-btn" data-id="${p.id}">${p.label}</button>`)
    .join("");
  $$(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = presets.find((p) => p.id === btn.dataset.id);
      if (preset) {
        applyPreset(preset);
        runPrediction();
      }
    });
  });

  $("#btn-reset-demo").addEventListener("click", () => {
    applyPreset(presets[0]);
    switchTab("dashboard");
    runPrediction();
  });

  initMap(presets[0].latitude, presets[0].longitude);
  applyPreset(presets[0]);

  $("#predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  renderAnalytics(metrics_comparison);

  // Seed all 4 preset cards cleanly
  presetResults = await Promise.all(
    presets.map(async (p) => {
      const r = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(p),
      });
      const data = await r.json();
      return { id: p.id, label: p.label, payload: p, data };
    })
  );

  lastPrediction = presetResults[0].data;
  updateAllViews(presetResults[0].data, presetResults[0].payload);
  renderScenariosList();
}

document.addEventListener("DOMContentLoaded", bootstrap);
