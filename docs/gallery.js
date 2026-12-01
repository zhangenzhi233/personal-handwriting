"use strict";

const measurements = JSON.parse(document.getElementById("trial-data").textContent);
const methods = [
  {key: "before", label: "动笔前预测"},
  {key: "forms", label: "只换字形"},
  {key: "spacing", label: "只调字距"},
  {key: "after", label: "同时校准"}
];
const comparison = new Image();
const controls = document.querySelectorAll("[data-method]");
const select = document.getElementById("held-row");
let selected = 0;

function drawStrip(id, row) {
  const canvas = document.getElementById(id);
  const context = canvas.getContext("2d");
  if (context && comparison.complete && comparison.naturalWidth === 1210) {
    // All nine lines in the published board share the same scale and left anchor.
    context.drawImage(comparison, 154, 144 + row * 80, 744, 76, 0, 0, 744, 76);
  }
}

function refresh() {
  const method = methods[selected];
  const predicted = measurements.predictions[method.key];
  const repetition = Number(select.value);
  const actual = measurements.observations.find(row => row.repetition === repetition);
  drawStrip("prediction", selected);
  drawStrip("handwritten", 3 + repetition);
  document.getElementById("pred-label").textContent = method.label;
  document.getElementById("pred-width").textContent = predicted.width_px + " px";
  document.getElementById("real-width").textContent = actual.width_px + " px";
  document.getElementById("width-error").textContent = predicted.width_mae_px + " px";
  document.getElementById("gap-error").textContent = predicted.gap_mae_px.toFixed(2) + " px";
  controls.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.method === method.key)));
}

controls.forEach(button => button.addEventListener("click", () => {
  selected = methods.findIndex(method => method.key === button.dataset.method);
  refresh();
}));
select.addEventListener("change", refresh);
comparison.addEventListener("load", refresh);
comparison.src = "assets/chinese-holdout.png";
refresh();
