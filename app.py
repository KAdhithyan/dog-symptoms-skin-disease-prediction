import os
import tempfile
from flask import Flask, render_template_string, request
from werkzeug.utils import secure_filename

from predict import predict_multimodal

app = Flask(__name__)

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dog Disease Detection</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      background: linear-gradient(135deg, #f3f6fb 0%, #e9eef7 100%);
      min-height: 100vh;
      margin: 0;
      padding: 40px 16px;
      color: #1f2937;
    }
    .card {
      max-width: 680px;
      margin: 0 auto;
      background: #ffffff;
      border-radius: 12px;
      padding: 32px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    }
    h1 {
      margin: 0 0 6px;
      font-size: 26px;
      color: #0f172a;
    }
    p.subtitle {
      margin: 0 0 22px;
      color: #475569;
      font-size: 14px;
    }
    label {
      display: block;
      font-weight: 600;
      margin: 18px 0 8px;
      font-size: 14px;
      color: #1e293b;
    }
    .drop-zone {
      border: 2px dashed #cbd5e1;
      border-radius: 10px;
      padding: 24px 16px;
      text-align: center;
      background: #f8fafc;
      cursor: pointer;
      transition: border-color 0.2s, background 0.2s;
    }
    .drop-zone:hover,
    .drop-zone.dragover {
      border-color: #2563eb;
      background: #eff6ff;
    }
    .drop-zone-title {
      font-weight: 600;
      font-size: 15px;
      color: #1e293b;
      margin-bottom: 4px;
    }
    .drop-zone-hint {
      font-size: 13px;
      color: #64748b;
    }
    .drop-zone-hint kbd {
      background: #e2e8f0;
      border-radius: 4px;
      padding: 1px 6px;
      font-size: 12px;
      font-family: inherit;
      color: #334155;
    }
    .file-input-hidden {
      display: none;
    }
    .preview-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 12px;
    }
    .preview-item {
      position: relative;
      width: 92px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      overflow: hidden;
      background: #f8fafc;
    }
    .preview-item img {
      width: 92px;
      height: 74px;
      object-fit: cover;
      display: block;
    }
    .preview-name {
      font-size: 11px;
      padding: 4px 6px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      color: #475569;
    }
    .preview-remove {
      position: absolute;
      top: 4px;
      right: 4px;
      width: 20px;
      height: 20px;
      border-radius: 50%;
      border: none;
      background: rgba(15, 23, 42, 0.72);
      color: #ffffff;
      font-size: 13px;
      line-height: 20px;
      text-align: center;
      cursor: pointer;
      padding: 0;
    }
    .preview-remove:hover {
      background: #dc2626;
    }
    input[type="text"] {
      width: 100%;
      padding: 11px 13px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      font-size: 14px;
      transition: border-color 0.2s, box-shadow 0.2s;
    }
    input[type="text"]:focus {
      outline: none;
      border-color: #2563eb;
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    .submit-btn {
      margin-top: 22px;
      background: #2563eb;
      color: #ffffff;
      border: none;
      padding: 11px 22px;
      border-radius: 8px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s;
    }
    .submit-btn:hover {
      background: #1d4ed8;
    }
    .submit-btn:disabled {
      background: #93c5fd;
      cursor: wait;
    }
    .error {
      margin-top: 14px;
      padding: 10px 12px;
      border-radius: 6px;
      background: #fef2f2;
      border: 1px solid #fecaca;
      color: #b91c1c;
      font-size: 14px;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>Dog Skin Disease Predictor</h1>
    <p class="subtitle">Select, drag &amp; drop, or paste image(s) and optionally include symptoms.</p>

    <form id="predictForm" action="/predict" method="post" enctype="multipart/form-data">
      <label for="images">Upload or Paste Image(s)</label>
      <div id="dropZone" class="drop-zone" tabindex="0">
        <div class="drop-zone-title">Click to select image(s), drag &amp; drop, or paste (<kbd>Ctrl+V</kbd>)</div>
        <div class="drop-zone-hint">Supports JPG, PNG, BMP, WEBP</div>
      </div>
      <input id="images" class="file-input-hidden" type="file" name="images" accept="image/*" multiple>
      <div id="previewGrid" class="preview-grid"></div>

      <label for="symptoms">Symptoms (optional)</label>
      <input id="symptoms" type="text" name="symptoms" placeholder="e.g. itching, redness, bumps, hair loss">

      <button id="submitBtn" class="submit-btn" type="submit">Predict Disease</button>
    </form>

    {% if error %}
      <div class="error">{{ error }}</div>
    {% endif %}
  </div>

  <script>
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("images");
    const previewGrid = document.getElementById("previewGrid");
    const form = document.getElementById("predictForm");
    const submitBtn = document.getElementById("submitBtn");

    let selectedFiles = [];
    let pasteCounter = 1;

    function syncInputFiles() {
      const dt = new DataTransfer();
      selectedFiles.forEach(file => dt.items.add(file));
      fileInput.files = dt.files;
    }

    function renderPreviews() {
      previewGrid.innerHTML = "";
      selectedFiles.forEach((file, index) => {
        const item = document.createElement("div");
        item.className = "preview-item";

        const img = document.createElement("img");
        const url = URL.createObjectURL(file);
        img.src = url;
        img.onload = () => URL.revokeObjectURL(url);

        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "preview-remove";
        removeBtn.title = "Remove image";
        removeBtn.textContent = "×";
        removeBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          selectedFiles.splice(index, 1);
          syncInputFiles();
          renderPreviews();
        });

        const name = document.createElement("div");
        name.className = "preview-name";
        name.title = file.name;
        name.textContent = file.name;

        item.appendChild(img);
        item.appendChild(removeBtn);
        item.appendChild(name);
        previewGrid.appendChild(item);
      });
    }

    function addFiles(files) {
      for (const file of files) {
        if (!file.type || file.type.startsWith("image/")) {
          selectedFiles.push(file);
        }
      }
      syncInputFiles();
      renderPreviews();
    }

    dropZone.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        addFiles(e.target.files);
      }
    });

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("dragover");
    });

    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer && e.dataTransfer.files.length > 0) {
        addFiles(e.dataTransfer.files);
      }
    });

    document.addEventListener("paste", (e) => {
      // Never intercept paste inside text inputs (e.g. Symptoms field)
      const active = document.activeElement;
      if (
        (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) ||
        (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA"))
      ) {
        return;
      }

      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;

      const pasted = [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            const ext = (blob.type.split("/")[1] || "png").replace("jpeg", "jpg");
            const named = new File([blob], `pasted_image_${pasteCounter++}.${ext}`, {
              type: blob.type || "image/png"
            });
            pasted.push(named);
          }
        }
      }
      if (pasted.length > 0) {
        e.preventDefault();
        addFiles(pasted);
      }
    });

    form.addEventListener("submit", () => {
      submitBtn.disabled = true;
      submitBtn.textContent = "Analyzing...";
    });
  </script>
</body>
</html>
"""

RESULT_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prediction Results - Dog Disease Detection</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      background: linear-gradient(135deg, #f3f6fb 0%, #e9eef7 100%);
      min-height: 100vh;
      margin: 0;
      padding: 36px 16px;
      color: #111827;
    }
    .card {
      max-width: 760px;
      margin: 0 auto;
      background: #ffffff;
      border-radius: 12px;
      padding: 32px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    }
    h1 {
      margin: 0 0 18px;
      font-size: 24px;
      color: #0f172a;
    }
    .top-disease {
      color: #dc2626;
      font-size: 28px;
      font-weight: 700;
      margin: 0 0 6px;
    }
    .confidence {
      font-size: 14px;
      font-weight: 600;
      color: #334155;
      margin-bottom: 18px;
    }
    .section {
      border-top: 1px solid #e2e8f0;
      padding: 16px 0;
    }
    h2 {
      font-size: 17px;
      margin: 0 0 10px;
      color: #1e293b;
    }
    .filename {
      font-weight: 700;
      font-size: 14px;
      margin: 10px 0 4px;
      color: #334155;
    }
    ul {
      margin: 6px 0 6px 20px;
      padding: 0;
    }
    li {
      margin: 5px 0;
      font-size: 14px;
      color: #334155;
    }
    a.back-link {
      display: inline-block;
      margin-top: 16px;
      padding: 9px 16px;
      background: #2563eb;
      color: #ffffff;
      text-decoration: none;
      border-radius: 8px;
      font-size: 14px;
      font-weight: 600;
    }
    a.back-link:hover {
      background: #1d4ed8;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>Prediction Results</h1>

    {% if result.top_pred %}
      <div class="top-disease">{{ result.top_pred.disease }}</div>
      <div class="confidence">Confidence: {{ "%.1f"|format(result.top_pred.score * 100) }}%</div>
    {% else %}
      <div class="top-disease">No disease predicted</div>
      <div class="confidence">Please upload an image or enter symptoms.</div>
    {% endif %}

    {% if result.image_results.aggregate %}
      <div class="section">
        <h2>Aggregated Image Probabilities</h2>
        <ul>
          {% for item in result.image_results.aggregate %}
            <li>{{ item.class }} — {{ "%.1f"|format(item.score * 100) }}%</li>
          {% endfor %}
        </ul>
      </div>
    {% endif %}

    {% if result.image_results.per_image %}
      <div class="section">
        <h2>Per Image Predictions</h2>
        {% for img in result.image_results.per_image %}
          <div class="filename">{{ img.filename }}</div>
          <ul>
            {% for p in img.preds %}
              <li>{{ p.class }} — {{ "%.1f"|format(p.prob * 100) }}%</li>
            {% endfor %}
          </ul>
        {% endfor %}
      </div>
    {% endif %}

    {% if result.fused %}
      <div class="section">
        <h2>Final Ranked Predictions (Fusion)</h2>
        <ul>
          {% for item in result.fused %}
            <li>{{ item.disease }} — {{ "%.1f"|format(item.score * 100) }}% ({{ item.reason }})</li>
          {% endfor %}
        </ul>
      </div>
    {% endif %}

    {% if result.symptom_results %}
      <div class="section">
        <h2>Symptom Matches</h2>
        <ul>
          {% for item in result.symptom_results %}
            <li>{{ item.disease }} — {{ "%.1f"|format(item.score * 100) }}%</li>
          {% endfor %}
        </ul>
      </div>
    {% endif %}

    <a class="back-link" href="/">Try another image</a>
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML)


@app.route("/predict", methods=["POST"])
def predict():
    files = request.files.getlist("images")
    symptoms_text = request.form.get("symptoms", "").strip()

    saved_paths = []
    uploaded_names = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, f in enumerate(files):
            if not f or not f.filename:
                continue
            safe_name = secure_filename(f.filename) or f"upload_{idx}.jpg"
            dest = os.path.join(tmpdir, f"{idx}_{safe_name}")
            f.save(dest)
            saved_paths.append(dest)
            uploaded_names[dest] = f.filename

        if not saved_paths and not symptoms_text:
            return render_template_string(
                INDEX_HTML, error="Please upload or paste at least one image, or enter symptoms."
            )

        result = predict_multimodal(saved_paths, symptoms_text, uploaded_names)

    return render_template_string(RESULT_HTML, result=result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
