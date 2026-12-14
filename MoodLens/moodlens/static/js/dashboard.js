document.addEventListener("DOMContentLoaded", () => {
  const payloadEl = document.getElementById("dashboard-metrics");
  if (!payloadEl || typeof Chart === "undefined") {
    return;
  }

  let metrics;
  try {
    metrics = JSON.parse(payloadEl.textContent);
  } catch {
    return;
  }

  const countsCanvas = document.getElementById("sentiment-counts-chart");
  if (countsCanvas) {
    new Chart(countsCanvas, {
      type: "doughnut",
      data: {
        labels: ["Positive", "Negative", "Neutral"],
        datasets: [
          {
            data: [
              metrics.counts.Positive || 0,
              metrics.counts.Negative || 0,
              metrics.counts.Neutral || 0,
            ],
            backgroundColor: ["#16a34a", "#dc2626", "#64748b"],
            borderWidth: 2,
            borderColor: "#ffffff",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "bottom",
          },
        },
      },
    });
  }

  const trendCanvas = document.getElementById("polarity-trend-chart");
  if (trendCanvas) {
    new Chart(trendCanvas, {
      type: "line",
      data: {
        labels: metrics.trend.labels || [],
        datasets: [
          {
            label: "Average Polarity",
            data: metrics.trend.values || [],
            borderColor: "#3b5bfd",
            backgroundColor: "rgba(59, 91, 253, 0.14)",
            fill: true,
            tension: 0.25,
            pointRadius: 4,
            pointHoverRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: -1,
            max: 1,
            ticks: {
              stepSize: 0.5,
            },
          },
        },
        plugins: {
          legend: {
            display: false,
          },
        },
      },
    });
  }
});
