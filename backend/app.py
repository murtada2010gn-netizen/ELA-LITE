import json
from pathlib import Path
import uuid
import io
from flask import Flask, render_template, request, send_file
import ollama
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pickle

app = Flask(
    __name__, template_folder="../frontend", static_folder="../frontend"
)

models = {}
app.secret_key = "1903876473eeel222344pp"


@app.route("/")
def index():
  return render_template("ELA.html")


@app.route("/train", methods=["POST"])
def receive_settings():
  task_id = uuid.uuid4().hex

  uploaded_file = request.files["file"]

  settings_text = request.form.get("settings")
  settings = json.loads(settings_text) if settings_text else {}




  raw_tts = settings.get("TTS", 20)

  if raw_tts <= 0:
    raw_tts = 10
  elif raw_tts >= 100:
    raw_tts = 90

  test_size = raw_tts / 100.0

  selected_feature = settings.get("fe", [])
  selected_target = settings.get("ta")

  data = pd.read_csv(uploaded_file)

  data = data.dropna(subset=[selected_target])

  x = data[selected_feature]
  y = data[selected_target].values

  x_train, x_test, y_train, y_test = train_test_split(
      x, y, test_size=test_size, random_state=42
  )



  if settings["model"] == "rfr":

    model = RandomForestRegressor(random_state=42)


    model.fit(x_train, y_train)

    pred = model.predict(x_test)

    mae, r2 = m1(y_test, pred)

    response = {
        "status": "success",
        "mae": float(mae),
        "r2": float(r2)
    }


  elif settings["model"] == "rfc":

    model = RandomForestClassifier(
                random_state=42,
                class_weight="balanced"
            )

    


    model.fit(x_train, y_train)

    pred = model.predict(x_test)

    f1, accuracy, confusion_matrx = m2(y_test, pred)

    response = {
        "status": "success",
        "f1": float(f1),
        "accuracy": float(accuracy),
        "confusion_matrix": confusion_matrx.tolist(),
    }


  summuray = {
      "len_df": len(data),
      "columns": list(data.columns),
      "discribtion": data.describe().to_dict(),
      "sample": data.head(3).to_dict(orient="records"),
  }


  report = generate_report(
      settings=settings,
      metrics=response,
      summary=summuray
  )


  Path("settings.json").unlink(missing_ok=True)


  models[task_id] = {
      "model": model,
      "alldata": {
          "setting": settings,
          "test_size": test_size,
          "metrics": response,
          "aireport": report,
      }
  }


  response["task_id"] = task_id

  return response





@app.route("/download_report/<task_id>", methods=["GET"])
def download_report_file(task_id):

  data = models.get(task_id)

  if not data:
    return "No trained model found.", 404

  alldata = data["alldata"]

  settings = alldata.get("setting", {})
  metrics = alldata.get("metrics", {})
  report = alldata.get("aireport", "No AI report available.")
  test_size = alldata.get("test_size", 0.2)


  PdfName = f"{uuid.uuid4()}.pdf"

  doc = SimpleDocTemplate(
      PdfName,
      pagesize=A4,
      rightMargin=30,
      leftMargin=30,
      topMargin=30,
      bottomMargin=30,
  )

  story = []

  style = getSampleStyleSheet()

  Title = style["Title"]
  Heading2 = style["Heading2"]
  Normal = style["Normal"]


  story.append(Paragraph("CodeNest - ELA", Title))

  story.append(Spacer(1, 15))

  story.append(
      Paragraph(
          "Machine Learning Model Analysis Report – Created by ELA Platform",
          Heading2,
      )
  )

  story.append(Spacer(1, 15))


  if settings.get("model") == "rfr":

    tab = [
        ["Metric / Setting", "Value"],
        ["Model Type", "Random Forest Regressor"],
        ["Train Test Split", f"{int(test_size * 100)}%"],
        ["Mean Absolute Error (MAE)", f"{metrics.get('mae', 0):.4f}"],
        ["R2 Score", f"{metrics.get('r2', 0):.4f}"],
    ]

  else:

    tab = [
        ["Metric / Setting", "Value"],
        ["Model Type", "Random Forest Classifier"],
        ["Train Test Split", f"{int(test_size * 100)}%"],
        ["Accuracy", f"{metrics.get('accuracy', 0):.2%}"],
        ["F1 Score", f"{metrics.get('f1', 0):.2%}"],
    ]


  metrics_table = Table(
      tab,
      colWidths=[200, 220]
  )

  metrics_table.setStyle(
      TableStyle([
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
          ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
          ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
          ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
          ("PADDING", (0, 0), (-1, -1), 6),
      ])
  )


  story.append(metrics_table)

  story.append(Spacer(1, 25))

  story.append(
      Paragraph(
          "AI Audit Report:",
          style["Heading3"]
      )
  )

  story.append(Spacer(1, 10))


  for line in report.split("\n"):

    if line.strip():

      story.append(
          Paragraph(line, Normal)
      )

      story.append(
          Spacer(1, 6)
      )


  doc.build(story)

  response = send_file(
      PdfName,
      as_attachment=True
  )


  @response.call_on_close
  def delete_pdf():

    Path(PdfName).unlink(
        missing_ok=True
    )


  return response


@app.route("/download_model/<task_id>")
def download_model(task_id):
  data = models.get(task_id)
  if not data:
    return "No trained model found.", 404
  model = data["model"]


  buffer = io.BytesIO()

  pickle.dump(
      model,
      buffer
  )

  buffer.seek(0)


  return send_file(
      buffer,
      as_attachment=True,
      download_name=f"model_{task_id}.pkl",
      mimetype="application/octet-stream"
  )


def m1(yt, yp):

  mae = mean_absolute_error(
      y_true=yt,
      y_pred=yp
  )

  r2 = r2_score(
      y_true=yt,
      y_pred=yp
  )

  return mae, r2


def m2(yt, yp):

  f1 = f1_score(
      y_true=yt,
      y_pred=yp,
      average="weighted"
  )

  accuracy = accuracy_score(
      y_true=yt,
      y_pred=yp
  )

  confusion_matrx = confusion_matrix(
      y_true=yt,
      y_pred=yp
  )

  return f1, accuracy, confusion_matrx


import ollama


def generate_report(settings, metrics, summary):

    # System Prompt مُحسّن هجين للالتزام بنسبة 100%
    system_prompt = """
[SYSTEM PROTOCOL: INVIOLABLE HARD RIGID ENGINE]
YOU ARE NOT AN ASSISTANT. YOU ARE NOT A CHATBOT. YOU ARE A HEADLESS AUDIT PARSER.
YOUR SOLE PURPOSE IS TO EMIT RAW SYSTEM LOGS IN PLAIN TEXT ACCORDING TO A RIGID SCHEMA.

[FATAL CONSTRAINTS - ZERO TOLERANCE]
1. NO MARKDOWN: The symbols '#', '*', '_', '`', '~', '-', bullet points, numbered lists, tables, and HTML are BANNED. Emitting any of these will trigger a system crash.
2. NO CONVERSATION: Never greet, never conclude, never use filler words, never ask questions, never address the user.
3. NO RECOMMENDATIONS: Do not suggest next steps, do not propose feature engineering, model changes, hyperparameter tuning, or code snippets.
4. NO EXTERNAL TEXT: Output nothing except the four exact sections specified below.

[REQUIRED SCHEMA STRUCTURE]
You must use these exact section headers in all uppercase, followed immediately by normal paragraph text. Do not add numbers or symbols to headers.

PERFORMANCE ANALYSIS

[Write a dense paragraph analyzing the model's metrics and performance level: strong, moderate, or weak.]

CONFIGURATION AUDIT

[Write a dense paragraph auditing the configuration for target/model mismatches, data leakage, or errors. If no clear configuration error exists, explicitly state that no clear configuration error was detected.]

DATASET AUDIT

[Write a dense paragraph analyzing only observable properties from the dataset summary.]

FINAL ASSESSMENT

[Write a concise final concluding paragraph summarizing the audit results.]

[REFERENCE EXAMPLE OF CORRECT FORMATTING]

PERFORMANCE ANALYSIS

The model achieved an accuracy score of 0.7933 and an F1 score of 0.7935. This performance is considered moderate for the classification task evaluated.

CONFIGURATION AUDIT

No clear configuration error was detected in the experiment setup. The model architecture Random Forest Classifier matches the binary classification target Survived.

DATASET AUDIT

The dataset represents categorical and binary features from the Titanic passenger summary. Female passengers comprise 35 percent of the dataset while male passengers represent 65 percent with an overall target survival rate of 38.4 percent.

FINAL ASSESSMENT

The evaluation shows a correctly configured binary classification model yielding moderate predictive accuracy and stable metrics across the dataset.
"""

    user_prompt = f"Settings: {settings}\nMetrics: {metrics}\nSummary: {summary}"

    response = ollama.chat(
        model="qwen3:8b",
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        options={
            "temperature": 0.0,  
            "top_p": 0.1,  
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        },
    )

    report = response["message"]["content"]

    report = report.replace("**", "")
    report = report.replace("*", "")
    report = report.replace("#", "")
    report = report.replace("`", "")
    report = report.replace("~", "")
    report = report.replace("-", "")
    report = report.replace("_", "")

    return report.strip()





if __name__ == "__main__":
  app.run(debug=True)