(() => {
  const node = document.getElementById("dashboard-data");
  if (!node) return;
  const data = JSON.parse(node.textContent || "{}");
  const set = (id, value) => {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
  };
  set("current-glucose", data.latest);
  set("current-status", data.status);
  set("tir-value", `${data.timeInRange}%`);
  set("reading-count", Number(data.count || 0).toLocaleString());
  set("mean-value", data.mean);
  set("forecast-30", data.forecast30);
  set("forecast-60", data.forecast60);
  set("forecast-30-status", data.forecast30Status);
  set("forecast-60-status", data.forecast60Status);
  set("rmse-30", data.rmse30);
  set("mae-30", data.mae30);
  set("rmse-60", data.rmse60);
  set("mae-60", data.mae60);
  set("gmi-value", `${data.gmi}%`);
  set("model-chip", `${data.model} · ${data.interval}-MIN CGM`);
  set("updated-time", data.updated || "");

  const ring = document.getElementById("range-ring");
  if (ring) ring.style.setProperty("--progress", `${Math.max(0, Math.min(100, data.timeInRange))}%`);

  const status = document.getElementById("current-status");
  if (status) status.classList.add(`status-${data.statusKey || "normal"}`);

  const chartCanvas = document.getElementById("glucoseChart");
  if (chartCanvas && window.Chart) {
    const labels = (data.trend?.labels || []).map((v, i) => {
      if (i % 30 !== 0) return "";
      const d = new Date(v);
      return Number.isNaN(d.getTime()) ? `${i}` : d.toLocaleTimeString([], {hour:"2-digit", minute:"2-digit"});
    });
    const values = data.trend?.values || [];
    new Chart(chartCanvas, {
      type: "line",
      data: {
        labels,
        datasets: [{
          label: "Glucose",
          data: values,
          borderColor: "#9be1cf",
          backgroundColor: (ctx) => {
            const chart = ctx.chart;
            const {ctx: c, chartArea} = chart;
            if (!chartArea) return "rgba(155,225,207,.08)";
            const gradient = c.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
            gradient.addColorStop(0, "rgba(155,225,207,.24)");
            gradient.addColorStop(1, "rgba(155,225,207,0)");
            return gradient;
          },
          fill: true, tension: .38, borderWidth: 2.4, pointRadius: 0,
          pointHitRadius: 10
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false, resizeDelay: 100, animation: false,
        plugins: {legend: {display:false}, tooltip: {backgroundColor:"#171922", titleColor:"#fff", bodyColor:"#d9dbe5", padding:12}},
        scales: {
          x: {grid:{display:false}, ticks:{color:"#858899", maxTicksLimit:6, font:{size:10}}},
          y: {min:40, max:260, grid:{color:"rgba(255,255,255,.07)", borderDash:[4,5]}, ticks:{color:"#858899", font:{size:10}}}
        }
      }
    });
  }

  const evaluationRows = document.getElementById("evaluation-rows");
  if (evaluationRows && Array.isArray(data.metrics)) {
    evaluationRows.replaceChildren();
    data.metrics.forEach((metric) => {
      const row = document.createElement("tr");
      const keys = [
        "Forecast horizon", "RMSE (mg/dL)", "MAE (mg/dL)",
        "Alert precision", "Alert sensitivity", "Alert F1"
      ];
      keys.forEach((key) => {
        const cell = document.createElement("td");
        cell.textContent = metric[key] == null ? "—" : String(metric[key]);
        row.appendChild(cell);
      });
      evaluationRows.appendChild(row);
    });
  }

  const list = document.getElementById("feature-list");
  if (list && Array.isArray(data.features) && data.features.length) {
    const max = Math.max(...data.features.map(x => x.value), 0.00001);
    list.innerHTML = data.features.map(item => {
      const width = Math.max(2, (item.value / max) * 100);
      const row = document.createElement("div");
      row.className = "feature-row";
      const label = document.createElement("span");
      label.className = "feature-name";
      label.textContent = item.label;
      const track = document.createElement("div");
      track.className = "feature-track";
      const bar = document.createElement("i");
      bar.style.width = `${width}%`;
      track.appendChild(bar);
      const value = document.createElement("b");
      value.textContent = item.value.toFixed(3);
      row.append(label, track, value);
      return row.outerHTML;
    }).join("");
  }
})();