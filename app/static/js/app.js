const AMENITY_OPTIONS = [
  { key: "has_wifi", label: "Wi-Fi" },
  { key: "has_ac", label: "AC" },
  { key: "has_kitchen", label: "Dapur" },
  { key: "has_parking", label: "Parkir Gratis" },
  { key: "has_tv", label: "TV" },
  { key: "has_washer", label: "Mesin Cuci" },
  { key: "has_dryer", label: "Pengering" },
  { key: "has_pool", label: "Kolam Renang" },
  { key: "has_elevator", label: "Lift" },
  { key: "has_gym", label: "Gym" },
];

const CITY_INFO = {
  NYC: { name: "New York", region: "New York, AS", color: "#1d4ed8" },
  SF: { name: "San Francisco", region: "California, AS", color: "#dc2626" },
  LA: { name: "Los Angeles", region: "California, AS", color: "#d97706" },
  DC: { name: "Washington, D.C.", region: "District of Columbia", color: "#059669" },
  Boston: { name: "Boston", region: "Massachusetts, AS", color: "#7c3aed" },
  Chicago: { name: "Chicago", region: "Illinois, AS", color: "#0891b2" },
};

const ROOM_LABELS = {
  "Entire home/apt": "Seluruh Rumah/Apt",
  "Private room": "Kamar Pribadi",
  "Shared room": "Kamar Bersama",
};

const POLICY_LABELS = {
  flexible: "Fleksibel (Bebas Batal)",
  moderate: "Sedang (Moderate)",
  strict: "Ketat (Strict)",
  super_strict_30: "Super Ketat (30 Hari)",
  super_strict_60: "Super Ketat (60 Hari)",
};

const FEATURE_LABELS = {
  "Max Guests (Accommodates)": "Kapasitas Tamu",
  "Bathrooms": "Kamar Mandi",
  "Bedrooms": "Kamar Tidur",
  "Beds": "Jumlah Kasur",
  "Latitude (Location)": "Lokasi (Lintang)",
  "Longitude (Location)": "Lokasi (Bujur)",
  "Number of Reviews": "Jumlah Ulasan",
  "Review Rating (/100)": "Rating Ulasan",
  "Host Response Rate (%)": "Respon Host",
  "Host Experience (Years)": "Lama Host",
  "Total Amenities Count": "Jumlah Fasilitas",
  "Guests per Bedroom": "Tamu per Kamar",
  "Beds per Bedroom": "Kasur per Kamar",
  "Description Length": "Panjang Deskripsi",
  "Cleaning Fee Included": "Biaya Kebersihan",
  "Host Profile Photo": "Foto Profil Host",
  "Host Identity Verified": "Host Terverifikasi",
  "Instant Bookable": "Pesan Instan",
  "Has Existing Reviews": "Sudah Ada Ulasan",
  "Wi-Fi": "Wi-Fi",
  "Air Conditioning": "AC",
  "Kitchen": "Dapur",
  "Free Parking": "Parkir Gratis",
  "TV / Cable TV": "TV",
  "Washer": "Mesin Cuci",
  "Dryer": "Pengering",
  "Swimming Pool": "Kolam Renang",
  "Elevator": "Lift",
  "Gym / Fitness": "Gym",
  "City": "Kota",
  "Room Type": "Tipe Kamar",
  "Property Type": "Jenis Properti",
  "Bed Type": "Tipe Kasur",
  "Cancellation Policy": "Kebijakan Batal",
};

const VIEW_META = {
  dashboard: { title: "Dashboard", sub: "Estimasi tarif Airbnb per malam dari model MLP & TabNet" },
  predict: { title: "Prediksi Detail", sub: "Atur lokasi, kapasitas ruangan, dan fasilitas penginapan Anda" },
  analytics: { title: "Analitik Model", sub: "Evaluasi 11.117 data uji antara MLP, TabNet, dan Ensemble" },
  xai: { title: "Penjelasan AI (XAI)", sub: "Faktor yang memengaruhi harga pada properti aktif & secara global" },
  about: { title: "Tentang Proyek", sub: "UAP Machine Learning · Kelas 7B · Ilham Akbar Jamil (202310370311085)" },
};

const PLOT_ITEMS = [
  { file: "eda_target_distribution.png", title: "EDA — Distribusi Harga per Kota", cat: "eval" },
  { file: "mlp_loss_curve.png", title: "Kurva Belajar — MLP (FNN)", cat: "curve" },
  { file: "tabnet_loss_curve.png", title: "Kurva Belajar — TabNet", cat: "curve" },
  { file: "actual_vs_predicted.png", title: "Harga Asli vs Prediksi (MLP & TabNet)", cat: "eval" },
  { file: "tabnet_feature_importance.png", title: "Faktor Utama — TabNet Attention", cat: "xai" },
  { file: "shap_summary_mlp.png", title: "Faktor Utama — SHAP MLP", cat: "xai" },
];

const USD_TO_IDR = 16000;
let currencyMode = "USD";
let appMetadata = null;
let lastPrediction = null;
let map = null;
let marker = null;

let activeSensModel = "ensemble_usd";
let sensitivityChart = null;
let mlpXaiChart = null;
let tabnetXaiChart = null;
let activeAnMode = "usd";
let activePlotCat = "all";
let analyticsMainChart = null;

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function formatMoney(usd, decimals = 2) {
  if (currencyMode === "IDR") {
    const idr = Math.round(usd * USD_TO_IDR);
    return "Rp " + idr.toLocaleString("id-ID");
  }
  return "$" + Number(usd).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function getTier(usd) {
  if (usd < 100) return { label: "Hemat", cls: "t-hemat" };
  if (usd < 250) return { label: "Menengah", cls: "" };
  if (usd < 450) return { label: "Premium", cls: "" };
  return { label: "Mewah", cls: "t-mewah" };
}

function switchView(viewName) {
  $$(".nav-item[data-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));

  const meta = VIEW_META[viewName];
  if (meta) {
    $("#view-title").textContent = meta.title;
    $("#view-sub").textContent = meta.sub;
  }
  $("#btn-new-predict").hidden = viewName === "predict";

  if (viewName === "dashboard" && map) {
    setTimeout(() => map.invalidateSize(), 120);
  }
  if (viewName === "analytics") {
    setTimeout(() => {
      if (appMetadata) renderAnalyticsMainChart(appMetadata.metrics_comparison);
    }, 40);
  }
  if (viewName === "xai") {
    setTimeout(() => {
      if (lastPrediction) renderXaiCharts(lastPrediction.xai);
    }, 40);
  }
}

function initSidebarAndControls() {
  $$(".nav-item[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  $("#btn-new-predict").addEventListener("click", () => switchView("predict"));
  $$("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.goto));
  });
  $("#btn-jump-xai").addEventListener("click", () => switchView("xai"));
  $("#btn-back-dash").addEventListener("click", () => switchView("dashboard"));

  // Tactile + / - steppers
  $$(".stp-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = $(`#${btn.dataset.target}`);
      const step = parseFloat(btn.dataset.step);
      const min = parseFloat(input.min);
      const max = parseFloat(input.max);
      const cur = parseFloat(input.value) || 0;
      const next = Math.min(max, Math.max(min, +(cur + step).toFixed(1)));
      if (next !== cur) {
        input.value = next;
        runPrediction();
      }
    });
  });

  const setCurrency = (nextMode) => {
    currencyMode = nextMode;
    $("#currency-symbol").textContent = currencyMode === "USD" ? "$" : "Rp";
    $$("#side-currency-seg .cur-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.cur === currencyMode);
    });
    if (lastPrediction) {
      updateAllUI(lastPrediction, collectPayload());
    }
  };
  $("#btn-currency").addEventListener("click", () => setCurrency(currencyMode === "USD" ? "IDR" : "USD"));
  $$("#side-currency-seg .cur-btn").forEach((btn) => {
    btn.addEventListener("click", () => setCurrency(btn.dataset.cur));
  });

  // Custom dark-glass property selector dropdown
  const trigger = $("#preset-trigger");
  const menu = $("#preset-menu");
  const closeMenu = () => {
    menu.hidden = true;
    trigger.setAttribute("aria-expanded", "false");
  };
  trigger.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = menu.hidden;
    menu.hidden = !open;
    trigger.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#ws-wrap")) closeMenu();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeMenu();
  });

  $("#city-search").addEventListener("input", () => {
    if (lastPrediction) {
      renderCityTable(lastPrediction.city_room_matrix, collectPayload());
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && document.activeElement?.tagName !== "INPUT" && document.activeElement?.tagName !== "SELECT") {
      e.preventDefault();
      switchView("dashboard");
      $("#city-search").focus();
    }
  });
}

function initMap(lat, lon) {
  map = L.map("map", { zoomControl: false, scrollWheelZoom: false }).setView([lat, lon], 11);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap",
    maxZoom: 18,
  }).addTo(map);

  const pinIcon = L.divIcon({
    className: "",
    html: '<div class="pin"></div>',
    iconSize: [16, 16],
    iconAnchor: [8, 8],
  });

  marker = L.marker([lat, lon], { icon: pinIcon, draggable: true }).addTo(map);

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
}

function populateSelect(id, options, labelMap = null) {
  $(`#${id}`).innerHTML = options
    .map((opt) => `<option value="${opt}">${labelMap?.[opt] || opt}</option>`)
    .join("");
}

function updateAmenitiesBadge() {
  const activeCount = $$("#amenities-pills .chip.active").length;
  $("#amenities-selected-badge").textContent = `${activeCount} dipilih`;
  $("#amenities_count").value = Math.max(8 + activeCount, activeCount);
}

function buildAmenitiesPills() {
  const container = $("#amenities-pills");
  container.innerHTML = AMENITY_OPTIONS.map(
    (item) => `<button type="button" class="chip" data-key="${item.key}">${item.label}</button>`
  ).join("");
  container.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      btn.classList.toggle("active");
      updateAmenitiesBadge();
      runPrediction();
    });
  });
}

function applyPreset(preset) {
  $("#ws-name").textContent = preset.label.replace(/\s*\([^)]*\)/, "");
  $$("#preset-menu .ws-option").forEach((opt) => {
    opt.classList.toggle("selected", opt.dataset.id === preset.id);
  });

  $("#city").value = preset.city;
  $("#map-city").value = preset.city;
  $("#table-room").value = preset.room_type;
  $("#latitude").value = preset.latitude;
  $("#longitude").value = preset.longitude;
  if (map && marker) {
    marker.setLatLng([preset.latitude, preset.longitude]);
    map.setView([preset.latitude, preset.longitude], 11);
  }

  $("#property_type").value = preset.property_type;
  $("#room_type").value = preset.room_type;
  $$("#room-seg .room-opt").forEach((b) => b.classList.toggle("active", b.dataset.val === preset.room_type));
  $("#bed_type").value = preset.bed_type;
  $("#cancellation_policy").value = preset.cancellation_policy;
  $("#accommodates").value = preset.accommodates;
  $("#bedrooms").value = preset.bedrooms;
  $("#beds").value = preset.beds;
  $("#bathrooms").value = preset.bathrooms;
  $("#review_scores_rating").value = preset.review_scores_rating;
  $("#rating-val").textContent = `${preset.review_scores_rating} / 100`;
  $("#number_of_reviews").value = preset.number_of_reviews;
  $("#host_response_rate").value = preset.host_response_rate;
  $("#response-val").textContent = `${preset.host_response_rate}%`;
  $("#host_tenure_years").value = preset.host_tenure_years;
  $("#description_len").value = preset.description_len;
  $("#cleaning_fee").checked = preset.cleaning_fee;
  $("#instant_bookable").checked = preset.instant_bookable;
  $("#host_identity_verified").checked = preset.host_identity_verified;
  $("#host_has_profile_pic").checked = preset.host_has_profile_pic;
  $("#amenities_count").value = preset.amenities_count;

  const selected = new Set(preset.amenities);
  $$("#amenities-pills .chip").forEach((chip) => {
    chip.classList.toggle("active", selected.has(chip.dataset.key));
  });
  $("#amenities-selected-badge").textContent = `${selected.size} dipilih`;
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
    amenities: $$("#amenities-pills .chip.active").map((el) => el.dataset.key),
    amenities_count: parseInt($("#amenities_count").value, 10),
  };
}

function renderMiniBars(elId, values, activeIndex, colorClass) {
  const maxV = Math.max(...values, 1);
  $(`#${elId}`).innerHTML = values
    .map((v, idx) => {
      const h = Math.max(22, Math.round((v / maxV) * 100));
      const cls = idx === activeIndex ? colorClass : "";
      return `<span class="${cls}" style="height:${h}%"></span>`;
    })
    .join("");
}

function createDiagonalHatch(baseColor, stripeColor) {
  const c = document.createElement("canvas");
  c.width = 10;
  c.height = 10;
  const ctx = c.getContext("2d");
  ctx.fillStyle = baseColor;
  ctx.fillRect(0, 0, 10, 10);
  ctx.strokeStyle = stripeColor;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(-2, 10);
  ctx.lineTo(10, -2);
  ctx.moveTo(0, 12);
  ctx.lineTo(12, 0);
  ctx.stroke();
  return ctx.createPattern(c, "repeat");
}

function renderSensitivityChart(sensitivity, activeGuests) {
  const metricKey = activeSensModel;
  // Choose 8 dense guest steps (always including activeGuests) for chubby rounded pills
  let guestSteps = [1, 2, 3, 4, 5, 6, 7, 8];
  if (activeGuests > 8) {
    guestSteps = [1, 2, 4, 6, 8, 9, 10, 12];
    if (!guestSteps.includes(activeGuests)) {
      guestSteps[5] = activeGuests;
      guestSteps.sort((a, b) => a - b);
    }
  }
  const subset = guestSteps
    .map((g) => sensitivity.find((d) => d.guests === g))
    .filter(Boolean);

  const labels = subset.map((d) => `${d.guests} Tamu`);
  const values = subset.map((d) => d[metricKey]);
  const activeIdx = Math.max(0, subset.findIndex((d) => d.guests === activeGuests));

  const softHatch = createDiagonalHatch("#b8cf96", "rgba(255, 255, 255, 0.34)");
  const activeHatch = createDiagonalHatch("#84cc16", "rgba(217, 255, 79, 0.32)");
  const colors = values.map((_, i) => (i === activeIdx ? activeHatch : softHatch));

  // Custom plugin: circular dot with white ring + floating dark-lemon pill callout above active pill bar
  const overlayPlugin = {
    id: "capsuleCalloutOverlay",
    afterDatasetsDraw(chart) {
      const { ctx, chartArea } = chart;
      const meta = chart.getDatasetMeta(0);
      const bar = meta.data[activeIdx];
      if (!bar) return;

      ctx.save();
      const dotX = bar.x;
      const dotY = bar.y + 4;

      // White ring + vivid lime dot at crown of active capsule
      ctx.fillStyle = "#84cc16";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(dotX, dotY, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Floating dark obsidian pill with electric lemon-lime text
      const labelText = formatMoney(values[activeIdx], 0);
      ctx.font = "700 11px Manrope, sans-serif";
      const tw = ctx.measureText(labelText).width;
      const pw = tw + 20;
      const ph = 24;
      const px = Math.min(chartArea.right - pw, Math.max(chartArea.left, dotX - pw / 2));
      const py = Math.max(2, dotY - ph - 14);

      ctx.shadowColor = "rgba(17, 25, 12, 0.25)";
      ctx.shadowBlur = 10;
      ctx.shadowOffsetY = 3;
      ctx.fillStyle = "#111a0c";
      ctx.beginPath();
      ctx.roundRect(px, py, pw, ph, 999);
      ctx.fill();

      // Little downward triangle
      ctx.shadowBlur = 0;
      ctx.shadowOffsetY = 0;
      ctx.beginPath();
      ctx.moveTo(dotX - 4, py + ph - 1);
      ctx.lineTo(dotX + 4, py + ph - 1);
      ctx.lineTo(dotX, py + ph + 4);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = "#d4ff4d";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(labelText, px + pw / 2, py + ph / 2);
      ctx.restore();
    },
  };

  if (sensitivityChart) sensitivityChart.destroy();
  sensitivityChart = new Chart($("#chart-sensitivity").getContext("2d"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          data: values,
          backgroundColor: colors,
          borderRadius: 999,
          borderSkipped: false,
          barPercentage: 0.78,
          categoryPercentage: 0.84,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      layout: { padding: { top: 8 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#072413",
          titleColor: "#ffffff",
          bodyColor: "#d9ffe6",
          titleFont: { family: "Manrope", size: 12, weight: "700" },
          bodyFont: { family: "Manrope", size: 12, weight: "600" },
          padding: 10,
          cornerRadius: 10,
          displayColors: false,
          callbacks: {
            label: (ctx) => `Estimasi: ${formatMoney(ctx.raw)} / malam`,
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          border: { display: false },
          ticks: { color: "#68786e", font: { size: 11, weight: 700 } },
        },
        y: {
          beginAtZero: true,
          grace: "24%",
          border: { display: false, dash: [4, 4] },
          grid: { color: "rgba(16, 24, 19, 0.08)", tickLength: 0 },
          ticks: {
            color: "#7f8f85",
            padding: 10,
            font: { size: 10, weight: 600 },
            callback: (v) => (currencyMode === "IDR" ? `${Math.round((v * USD_TO_IDR) / 1e6)}jt` : `$${v}`),
          },
        },
      },
    },
    plugins: [overlayPlugin],
  });
}

function buildSparklineSvg(vals) {
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = maxV - minV || 1;
  const pts = vals
    .map((v, i) => {
      const x = 4 + i * 32;
      const y = 22 - ((v - minV) / span) * 16;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const up = vals[vals.length - 1] >= vals[0];
  const color = up ? "#65a30d" : "#e0474c";
  return `<svg width="74" height="26" viewBox="0 0 74 26" fill="none"><polyline points="${pts}" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

function renderCityTable(matrix, payload) {
  const selectedRoom = $("#table-room").value || payload.room_type;
  const q = ($("#city-search").value || "").toLowerCase().trim();
  const cities = Object.keys(matrix).filter((code) => {
    if (!q) return true;
    const info = CITY_INFO[code] || { name: code, region: "" };
    return code.toLowerCase().includes(q) || info.name.toLowerCase().includes(q) || info.region.toLowerCase().includes(q);
  });

  $("#city-tbody").innerHTML = cities
    .map((code) => {
      const info = CITY_INFO[code] || { name: code, region: "AS", color: "#65a30d" };
      const row = matrix[code][selectedRoom];
      const sparkVals = [
        matrix[code]["Shared room"]?.ensemble_usd || row.ensemble_usd,
        matrix[code]["Private room"]?.ensemble_usd || row.ensemble_usd,
        matrix[code]["Entire home/apt"]?.ensemble_usd || row.ensemble_usd,
      ];
      const tier = getTier(row.ensemble_usd);
      const activeCls = code === payload.city ? "current" : "";
      return `
        <tr class="${activeCls}" data-city="${code}">
          <td>
            <div class="city-cell">
              <span class="city-badge" style="background:${info.color}">${code.slice(0, 3).toUpperCase()}</span>
              <div>
                <div class="city-name">${info.name}</div>
                <div class="city-state">${info.region}</div>
              </div>
            </div>
          </td>
          <td>${formatMoney(row.mlp_usd, 0)}</td>
          <td>${formatMoney(row.tabnet_usd, 0)}</td>
          <td>${buildSparklineSvg(sparkVals)}</td>
          <td><span class="tier ${tier.cls}">${tier.label}</span></td>
          <td class="total">${formatMoney(row.ensemble_usd)}</td>
          <td><button type="button" class="dots-btn" title="Edit di Prediksi Detail">⋮</button></td>
        </tr>
      `;
    })
    .join("");

  $("#city-tbody").querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", (e) => {
      const code = tr.dataset.city;
      const centroid = appMetadata.feature_metadata.city_centroids[code];
      $("#city").value = code;
      $("#map-city").value = code;
      if (centroid) {
        $("#latitude").value = centroid.latitude;
        $("#longitude").value = centroid.longitude;
        if (map && marker) {
          marker.setLatLng([centroid.latitude, centroid.longitude]);
          map.setView([centroid.latitude, centroid.longitude], 11);
        }
      }
      runPrediction();
      if (e.target.closest(".dots-btn")) {
        switchView("predict");
      }
    });
  });
}

function renderXaiCharts(xai) {
  const topMlp = xai.mlp_local.slice(0, 7);
  const topTab = xai.tabnet_local.slice(0, 7);

  if (mlpXaiChart) mlpXaiChart.destroy();
  mlpXaiChart = new Chart($("#chart-mlp-xai").getContext("2d"), {
    type: "bar",
    data: {
      labels: topMlp.map((d) => FEATURE_LABELS[d.label] || d.label),
      datasets: [
        {
          data: topMlp.map((d) => d.impact),
          backgroundColor: topMlp.map((d) => (d.impact >= 0 ? "#84cc16" : "#e0474c")),
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#eef2ef" } },
        y: { grid: { display: false }, ticks: { color: "#101813", font: { weight: 600 } } },
      },
    },
  });

  if (tabnetXaiChart) tabnetXaiChart.destroy();
  tabnetXaiChart = new Chart($("#chart-tabnet-xai").getContext("2d"), {
    type: "bar",
    data: {
      labels: topTab.map((d) => FEATURE_LABELS[d.label] || d.label),
      datasets: [
        {
          data: topTab.map((d) => d.attention_pct),
          backgroundColor: "#14b8a6",
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { beginAtZero: true, grid: { color: "#eef2ef" }, ticks: { callback: (v) => `${v}%` } },
        y: { grid: { display: false }, ticks: { color: "#101813", font: { weight: 600 } } },
      },
    },
  });
}

function updateAllUI(data, payload) {
  const { mlp, tabnet, ensemble, delta_usd } = data.predictions;
  const tier = getTier(ensemble.usd);
  const info = CITY_INFO[payload.city] || { name: payload.city };

  // Top 3 KPIs
  const diffPctMlp = (((mlp.usd - tabnet.usd) / (tabnet.usd || 1)) * 100).toFixed(1);
  const diffPctTab = (((tabnet.usd - mlp.usd) / (mlp.usd || 1)) * 100).toFixed(1);

  $("#kpi-ens").textContent = formatMoney(ensemble.usd);
  $("#kpi-ens-trend").textContent = `Kelas ${tier.label} · ${info.name}`;
  $("#kpi-mlp").textContent = formatMoney(mlp.usd);
  $("#kpi-mlp-trend").textContent = `${diffPctMlp >= 0 ? "+" : ""}${diffPctMlp}% vs TabNet · R² 0.64`;
  $("#kpi-tabnet").textContent = formatMoney(tabnet.usd);
  $("#kpi-tabnet-trend").textContent = `${diffPctTab >= 0 ? "+" : ""}${diffPctTab}% vs MLP · Attention`;

  const kpiMlpEl = $("#kpi-mlp-trend");
  const kpiTabEl = $("#kpi-tabnet-trend");
  kpiMlpEl.className = `kpi-trend ${mlp.usd >= tabnet.usd ? "up" : "down"}`;
  kpiTabEl.className = `kpi-trend ${tabnet.usd >= mlp.usd ? "up" : "down"}`;

  // Mini bars inside the 3 KPI cards
  const sens6 = data.guest_sensitivity.slice(0, 6);
  const activeBarIdx = Math.min(5, Math.max(0, payload.accommodates - 1));
  renderMiniBars("mini-ens", sens6.map((s) => s.ensemble_usd), activeBarIdx, "g");
  renderMiniBars("mini-mlp", sens6.map((s) => s.mlp_usd), activeBarIdx, "g");
  renderMiniBars("mini-tabnet", sens6.map((s) => s.tabnet_usd), activeBarIdx, tabnet.usd >= mlp.usd ? "g" : "r");

  // Map Glass Card
  $("#mg-city").textContent = info.name;
  $("#mg-tier").textContent = tier.label;
  $("#mg-price").textContent = `${formatMoney(ensemble.usd, 0)} ↗`;

  // Predict View Side & Live Room-Tier Prices
  $("#res-ens").textContent = formatMoney(ensemble.usd);
  $("#res-tier-pill").textContent = `Kelas ${tier.label}`;
  $("#res-meta").textContent = `${info.name} · ${ROOM_LABELS[payload.room_type] || payload.room_type} · ${payload.accommodates} tamu`;
  $("#res-mlp").textContent = formatMoney(mlp.usd);
  $("#res-mlp-sub").textContent = `${diffPctMlp >= 0 ? "+" : ""}${diffPctMlp}% vs TabNet`;
  $("#res-tabnet").textContent = formatMoney(tabnet.usd);
  $("#res-tabnet-sub").textContent = `${diffPctTab >= 0 ? "+" : ""}${diffPctTab}% vs MLP`;

  (data.what_if_room_types || []).forEach((w) => {
    const opt = document.querySelector(`#room-seg .room-opt[data-val="${w.room_type}"] .room-opt-price`);
    if (opt) opt.textContent = `${formatMoney(w.ensemble_usd, 0)} /mlm`;
  });

  const top4 = (data.xai?.tabnet_local || []).slice(0, 4);
  const maxAtt = Math.max(...top4.map((f) => f.attention_pct), 1);
  $("#pred-top-factors").innerHTML = top4
    .map(
      (f) => `
      <div class="tf-item">
        <div class="tf-top">
          <span>${FEATURE_LABELS[f.label] || f.label}</span>
          <span>${f.attention_pct}%</span>
        </div>
        <div class="tf-bar"><div class="tf-fill" style="width:${Math.round((f.attention_pct / maxAtt) * 100)}%"></div></div>
      </div>
    `
    )
    .join("");

  renderSensitivityChart(data.guest_sensitivity, payload.accommodates);
  renderCityTable(data.city_room_matrix, payload);
  renderXaiCharts(data.xai);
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
    updateAllUI(data, payload);
  } catch (err) {
    console.error(err);
  }
}

function renderAnalyticsMainChart(metricsData) {
  const canvas = $("#chart-analytics-main");
  if (!canvas || !metricsData?.test_metrics) return;

  const rows = metricsData.test_metrics;
  const labels = rows.map((r) => {
    if (r.Model.includes("Ensemble")) return "Ensemble (Gabungan)";
    if (r.Model.includes("MLP")) return "MLP (FNN)";
    return "TabNet";
  });

  const subEl = $("#an-chart-sub");
  let datasets = [];
  let yTickFmt = (v) => v;
  let tooltipFmt = (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y}`;
  let ySuggestedMax = undefined;

  if (activeAnMode === "usd") {
    if (subEl) subEl.textContent = "Selisih rata-rata (MAE) & penalti outlier (RMSE) dalam USD — makin rendah makin akurat";
    datasets = [
      {
        label: "MAE (USD)",
        data: rows.map((r) => r["MAE (USD)"]),
        backgroundColor: "#9be520",
        borderRadius: 10,
        borderSkipped: false,
        barPercentage: 0.65,
        categoryPercentage: 0.58,
      },
      {
        label: "RMSE (USD)",
        data: rows.map((r) => r["RMSE (USD)"]),
        backgroundColor: "#122119",
        borderRadius: 10,
        borderSkipped: false,
        barPercentage: 0.65,
        categoryPercentage: 0.58,
      },
    ];
    yTickFmt = (v) => `$${v}`;
    tooltipFmt = (ctx) => `${ctx.dataset.label}: $${Number(ctx.parsed.y).toFixed(2)}`;
  } else if (activeAnMode === "log") {
    if (subEl) subEl.textContent = "Error prediksi pada skala log_price (target training) — makin rendah makin presisi";
    datasets = [
      {
        label: "RMSE (log)",
        data: rows.map((r) => r["RMSE (log)"]),
        backgroundColor: "#122119",
        borderRadius: 10,
        borderSkipped: false,
        barPercentage: 0.65,
        categoryPercentage: 0.58,
      },
      {
        label: "MAE (log)",
        data: rows.map((r) => r["MAE (log)"]),
        backgroundColor: "#9be520",
        borderRadius: 10,
        borderSkipped: false,
        barPercentage: 0.65,
        categoryPercentage: 0.58,
      },
    ];
    yTickFmt = (v) => Number(v).toFixed(2);
    tooltipFmt = (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(4)}`;
  } else {
    if (subEl) subEl.textContent = "Persentase variasi tarif yang dijelaskan model (%) — makin tinggi makin akurat";
    datasets = [
      {
        label: "R² Skala Log (%)",
        data: rows.map((r) => Number((r["R2 (log)"] * 100).toFixed(2))),
        backgroundColor: "#9be520",
        borderRadius: 10,
        borderSkipped: false,
        barPercentage: 0.65,
        categoryPercentage: 0.58,
      },
      {
        label: "R² Skala USD (%)",
        data: rows.map((r) => Number((r["R2 (USD)"] * 100).toFixed(2))),
        backgroundColor: "#14b8a6",
        borderRadius: 10,
        borderSkipped: false,
        barPercentage: 0.65,
        categoryPercentage: 0.58,
      },
    ];
    ySuggestedMax = 80;
    yTickFmt = (v) => `${v}%`;
    tooltipFmt = (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(2)}%`;
  }

  if (analyticsMainChart) analyticsMainChart.destroy();
  analyticsMainChart = new Chart(canvas.getContext("2d"), {
    type: "bar",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          position: "bottom",
          labels: {
            usePointStyle: true,
            pointStyle: "circle",
            padding: 16,
            color: "#3f4b44",
            font: { family: "Manrope, sans-serif", size: 12, weight: "600" },
          },
        },
        tooltip: {
          backgroundColor: "#111a0e",
          titleColor: "#c4ff3a",
          bodyColor: "#ffffff",
          padding: 10,
          cornerRadius: 10,
          callbacks: { label: tooltipFmt },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          border: { display: false },
          ticks: {
            color: "#111810",
            font: { family: "Manrope, sans-serif", size: 12, weight: "600" },
          },
        },
        y: {
          beginAtZero: true,
          suggestedMax: ySuggestedMax,
          border: { display: false },
          grid: { color: "rgba(15, 23, 18, 0.06)", tickBorderDash: [4, 4] },
          ticks: {
            color: "#6b7770",
            font: { family: "Inter, sans-serif", size: 11 },
            callback: yTickFmt,
          },
        },
      },
    },
  });
}

function openLightbox(src, title) {
  $("#lightbox-img").src = src;
  $("#lightbox-caption").textContent = title;
  $("#lightbox").hidden = false;
}

function renderPlotsGallery() {
  const gallery = $("#plots-gallery");
  if (!gallery) return;
  const items = activePlotCat === "all" ? PLOT_ITEMS : PLOT_ITEMS.filter((p) => p.cat === activePlotCat);
  gallery.innerHTML = items
    .map(
      (p) => `
      <figure data-src="/plots/${p.file}" data-title="${p.title}">
        <img src="/plots/${p.file}" alt="${p.title}" loading="lazy" />
        <figcaption>${p.title}</figcaption>
      </figure>
    `
    )
    .join("");

  gallery.querySelectorAll("figure").forEach((fig) => {
    fig.addEventListener("click", () => openLightbox(fig.dataset.src, fig.dataset.title));
  });
}

function renderAnalytics(metricsData) {
  const rows = metricsData.test_metrics;
  const bestRmseLog = Math.min(...rows.map((r) => r["RMSE (log)"]));
  const bestR2Log = Math.max(...rows.map((r) => r["R2 (log)"]));
  const bestMaeUsd = Math.min(...rows.map((r) => r["MAE (USD)"]));
  const bestRmseUsd = Math.min(...rows.map((r) => r["RMSE (USD)"]));
  const bestMape = Math.min(...rows.map((r) => r["MAPE (%)"]));

  const fmtBest = (val, text, isBest) => (isBest ? `<span class="best-cell">${text}</span>` : text);

  $("#metrics-table tbody").innerHTML = rows
    .map((r) => {
      const isEns = r.Model.includes("Ensemble");
      const modelHtml = isEns
        ? `<strong>Ensemble</strong><span class="sub-tag">MLP + TabNet</span>`
        : `<strong>${r.Model}</strong>`;
      return `
      <tr class="${isEns ? "best" : ""}">
        <td>${modelHtml}</td>
        <td>${fmtBest(r["RMSE (log)"], r["RMSE (log)"].toFixed(4), r["RMSE (log)"] === bestRmseLog)}</td>
        <td>${fmtBest(r["R2 (log)"], `${(r["R2 (log)"] * 100).toFixed(1)}%`, r["R2 (log)"] === bestR2Log)}</td>
        <td>${fmtBest(r["MAE (USD)"], `$${r["MAE (USD)"].toFixed(2)}`, r["MAE (USD)"] === bestMaeUsd)}</td>
        <td>${fmtBest(r["RMSE (USD)"], `$${r["RMSE (USD)"].toFixed(2)}`, r["RMSE (USD)"] === bestRmseUsd)}</td>
        <td>${fmtBest(r["MAPE (%)"], `${r["MAPE (%)"].toFixed(1)}%`, r["MAPE (%)"] === bestMape)}</td>
      </tr>
    `;
    })
    .join("");

  const bestMlp = metricsData.mlp_tuning.reduce((a, b) => (a.val_rmse < b.val_rmse ? a : b));
  const bestTab = metricsData.tabnet_tuning.reduce((a, b) => (a.val_rmse < b.val_rmse ? a : b));

  const combinedRows = [
    ...metricsData.mlp_tuning.map((r) => ({
      config: r.config,
      meta: `MLP · ${r.epochs} epoch`,
      val_rmse: Number(r.val_rmse),
      isBest: r.config === bestMlp.config,
    })),
    ...metricsData.tabnet_tuning.map((r) => ({
      config: r.config,
      meta: "TabNet · Attention",
      val_rmse: Number(r.val_rmse),
      isBest: r.config === bestTab.config,
    })),
  ];

  $("#tuning-combined-table tbody").innerHTML = combinedRows
    .map(
      (r) => `
      <tr class="${r.isBest ? "best" : ""}">
        <td>
          <strong>${r.config}</strong>
          <span class="sub-tag">${r.meta}</span>
        </td>
        <td><code>${r.val_rmse.toFixed(5)}</code></td>
        <td>
          <span class="status-pill ${r.isBest ? "is-best" : ""}">
            ${r.isBest ? "Terpilih ✓" : "Pembanding"}
          </span>
        </td>
      </tr>
    `
    )
    .join("");

  $$("#an-metric-seg .cseg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#an-metric-seg .cseg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeAnMode = btn.dataset.mode;
      renderAnalyticsMainChart(metricsData);
    });
  });

  $$("#plot-filter-seg .cseg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#plot-filter-seg .cseg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activePlotCat = btn.dataset.cat;
      renderPlotsGallery();
    });
  });

  renderAnalyticsMainChart(metricsData);
  renderPlotsGallery();

  $$(".zoomable").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.src, img.dataset.title));
  });
  $("#lightbox-close").addEventListener("click", () => ($("#lightbox").hidden = true));
  $("#lightbox .lb-backdrop").addEventListener("click", () => ($("#lightbox").hidden = true));
}

async function bootstrap() {
  initSidebarAndControls();
  buildAmenitiesPills();

  const res = await fetch("/api/metadata");
  appMetadata = await res.json();
  const { feature_metadata, metrics_comparison, presets } = appMetadata;

  // Populate custom property dropdown menu
  const presetMenu = $("#preset-menu");
  presetMenu.innerHTML = presets
    .map(
      (p) => `
      <button type="button" class="ws-option" role="option" data-id="${p.id}">
        <span>
          <span class="ws-opt-title">${p.label.replace(/\s*\([^)]*\)/, "")}</span>
          <span class="ws-opt-sub">${p.city} · ${ROOM_LABELS[p.room_type] || p.room_type} · ${p.accommodates} tamu</span>
        </span>
        <span class="ws-opt-check">✓</span>
      </button>
    `
    )
    .join("");
  presetMenu.querySelectorAll(".ws-option").forEach((opt) => {
    opt.addEventListener("click", () => {
      const found = presets.find((p) => p.id === opt.dataset.id);
      if (found) {
        applyPreset(found);
        runPrediction();
      }
      presetMenu.hidden = true;
      $("#preset-trigger").setAttribute("aria-expanded", "false");
    });
  });
  populateSelect("city", feature_metadata.categorical_options.city_clean);
  populateSelect("map-city", feature_metadata.categorical_options.city_clean);
  populateSelect("room_type", feature_metadata.categorical_options.room_type_clean, ROOM_LABELS);
  const roomSubs = {
    "Entire home/apt": "Privasi penuh 1 unit",
    "Private room": "Kamar privat + area bersama",
    "Shared room": "Berbagi kamar hemat",
  };
  $("#room-seg").innerHTML = feature_metadata.categorical_options.room_type_clean
    .map(
      (rt) => `
      <button type="button" class="room-opt" data-val="${rt}">
        <span class="room-opt-title">${ROOM_LABELS[rt] || rt}</span>
        <span class="room-opt-sub">${roomSubs[rt] || ""}</span>
        <span class="room-opt-price">—</span>
      </button>
    `
    )
    .join("");
  $$("#room-seg .room-opt").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#room_type").value = btn.dataset.val;
      $$("#room-seg .room-opt").forEach((b) => b.classList.toggle("active", b === btn));
      runPrediction();
    });
  });
  populateSelect("table-room", feature_metadata.categorical_options.room_type_clean, ROOM_LABELS);
  populateSelect("property_type", feature_metadata.categorical_options.property_type_clean);
  populateSelect("bed_type", feature_metadata.categorical_options.bed_type_clean);
  populateSelect("cancellation_policy", feature_metadata.categorical_options.cancellation_policy_clean, POLICY_LABELS);

  const syncCity = (cityCode) => {
    const centroid = feature_metadata.city_centroids[cityCode];
    $("#city").value = cityCode;
    $("#map-city").value = cityCode;
    if (centroid) {
      $("#latitude").value = centroid.latitude;
      $("#longitude").value = centroid.longitude;
      if (map && marker) {
        marker.setLatLng([centroid.latitude, centroid.longitude]);
        map.setView([centroid.latitude, centroid.longitude], 11);
      }
    }
    runPrediction();
  };

  $("#city").addEventListener("change", () => syncCity($("#city").value));
  $("#map-city").addEventListener("change", () => syncCity($("#map-city").value));

  $("#table-room").addEventListener("change", () => {
    if (lastPrediction) renderCityTable(lastPrediction.city_room_matrix, collectPayload());
  });

  $$("#sens-seg .cseg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSensModel = btn.dataset.model;
      $$("#sens-seg .cseg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (lastPrediction) renderSensitivityChart(lastPrediction.guest_sensitivity, collectPayload().accommodates);
    });
  });
  $("#btn-chart-analytics").addEventListener("click", () => switchView("analytics"));

  ["room_type", "property_type", "cancellation_policy", "bed_type", "number_of_reviews", "host_tenure_years", "cleaning_fee", "instant_bookable", "host_identity_verified", "host_has_profile_pic"].forEach((id) => {
    $(`#${id}`).addEventListener("change", runPrediction);
  });

  $("#review_scores_rating").addEventListener("input", (e) => ($("#rating-val").textContent = `${e.target.value} / 100`));
  $("#review_scores_rating").addEventListener("change", runPrediction);
  $("#host_response_rate").addEventListener("input", (e) => ($("#response-val").textContent = `${e.target.value}%`));
  $("#host_response_rate").addEventListener("change", runPrediction);

  $("#btn-reset-predict").addEventListener("click", () => {
    applyPreset(presets[0]);
    runPrediction();
  });

  $("#predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  initMap(presets[0].latitude, presets[0].longitude);
  applyPreset(presets[0]);
  renderAnalytics(metrics_comparison);
  await runPrediction();
}

document.addEventListener("DOMContentLoaded", bootstrap);
