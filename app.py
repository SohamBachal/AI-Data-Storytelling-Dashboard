from flask import Flask, jsonify, render_template, request, send_file
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBClassifier

from fpdf import FPDF
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.io as pio
import os

from chart_recommender import (
    recommend_charts,
    generate_chart
)

# PDF
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter

# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

# =========================================================
# ROUTES
# =========================================================

@app.route('/')
def firstpage():

    return render_template("Firstpage.html")


@app.route('/dashboard')
def dashboard():

    return render_template("index.html")

# =========================================================
# IMPORTANT COLUMNS
# =========================================================

def get_important_columns(df):

    important_numeric = []
    important_categorical = []
    relations = []

    numeric_cols = df.select_dtypes(
        include=['int64', 'float64']
    ).columns

    categorical_cols = df.select_dtypes(
        include=['object', 'category']
    ).columns

    for col in numeric_cols:

        if df[col].nunique() > 5:

            important_numeric.append(col)

    for col in categorical_cols:

        unique_ratio = df[col].nunique() / len(df)

        if unique_ratio < 0.5:

            important_categorical.append(col)

    if len(numeric_cols) > 1:

        corr_matrix = df[numeric_cols].corr()

        for i in range(len(numeric_cols)):

            for j in range(i + 1, len(numeric_cols)):

                if abs(corr_matrix.iloc[i, j]) > 0.5:

                    relations.append([
                        numeric_cols[i],
                        numeric_cols[j]
                    ])

    return {

        "important_numeric": important_numeric,
        "important_categorical": important_categorical,
        "relations": relations
    }

# =========================================================
# AI INSIGHTS
# =========================================================

def get_ai_insights(df, important):

    insights = []

    # ======================================
    # IGNORE USELESS COLUMNS
    # ======================================

    ignore_keywords = [

        "id",
        "sr",
        "serial",
        "roll",
        "postal",
        "pin",
        "zipcode",
        "zip",
        "order",
        "invoice",
        "customerid",
        "productid"
    ]

    # ======================================
    # NUMERIC INSIGHTS
    # ======================================

    for col in important["important_numeric"]:

        col_lower = col.lower().replace(" ", "")

        # Skip unwanted columns

        if any(word in col_lower for word in ignore_keywords):

            continue

        # Skip highly unique columns

        unique_ratio = df[col].nunique() / len(df)

        if unique_ratio > 0.90:

            continue

        insights.append(

            f"{col} average is "
            f"{df[col].mean():.2f}"
        )

        # Skewness insight

        skewness = df[col].skew()

        if skewness > 1:

            insights.append(

                f"{col} is highly positively skewed"
            )

        elif skewness < -1:

            insights.append(

                f"{col} is highly negatively skewed"
            )

    # ======================================
    # CATEGORICAL INSIGHTS
    # ======================================

    for col in important["important_categorical"]:

        col_lower = col.lower().replace(" ", "")

        if any(word in col_lower for word in ignore_keywords):

            continue

        unique_ratio = df[col].nunique() / len(df)

        if unique_ratio > 0.90:

            continue

        top = df[col].value_counts().idxmax()

        insights.append(

            f"Most common value in "
            f"{col} is '{top}'"
        )

    # ======================================
    # RELATIONSHIP INSIGHTS
    # ======================================

    for pair in important["relations"]:

        col1 = pair[0].lower()
        col2 = pair[1].lower()

        if any(word in col1 for word in ignore_keywords):

            continue

        if any(word in col2 for word in ignore_keywords):

            continue

        insights.append(

            f"{pair[0]} and "
            f"{pair[1]} are strongly related"
        )

    business_insights = [
        ]


    # ======================================
    # COMBINE INSIGHTS
    # ======================================

    final_insights = insights[:5] + business_insights

    # Remove duplicates

    final_insights = list(dict.fromkeys(final_insights))

    # ======================================
    # FINAL OUTPUT
    # ======================================

    return {

        "insights": final_insights[:15]
    }
# =========================================================
# CLEANING REPORT
# =========================================================

def generate_cleaning_report(before_df, after_df):

    return {

        "duplicates_removed":
            int(before_df.duplicated().sum()),

        "missing_before":
            int(before_df.isnull().sum().sum()),

        "missing_after":
            int(after_df.isnull().sum().sum())
    }

# =========================================================
# EDA FUNCTION
# =========================================================

def perform_eda(df):

    eda = {}

    numeric_cols = df.select_dtypes(
        include=['int64', 'float64']
    ).columns

    cat_cols = df.select_dtypes(
        include=['object', 'category']
    ).columns

    outliers = {}

    for col in numeric_cols:

        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        count = df[
            (df[col] < lower) |
            (df[col] > upper)
        ].shape[0]

        outliers[col] = int(count)

    eda["outliers"] = outliers

    top_categories = {}

    for col in cat_cols:

        top_categories[col] = (
            df[col]
            .value_counts()
            .head(5)
            .to_dict()
        )

    eda["top_categories"] = top_categories

    if len(numeric_cols) > 1:

        corr = (
            df[numeric_cols]
            .corr()
            .round(2)
        )

        eda["correlation"] = (
            corr.fillna(0).to_dict()
        )

    else:

        eda["correlation"] = {}

    return eda

# =========================================================
# ML MODEL
# =========================================================

def train_ml_model(df):

    try:

        from sklearn.ensemble import (
            RandomForestRegressor,
            RandomForestClassifier
        )

        from sklearn.model_selection import train_test_split

        from sklearn.preprocessing import LabelEncoder

        from sklearn.metrics import (
            r2_score,
            accuracy_score
        )

        # ======================================
        # COPY DATA
        # ======================================

        model_df = df.copy()

        # ======================================
        # REMOVE EMPTY COLUMNS
        # ======================================

        model_df.dropna(
            axis=1,
            how='all',
            inplace=True
        )

        # ======================================
        # REMOVE DATETIME COLUMNS
        # ======================================

        for col in model_df.columns:

            if (
                'date' in col.lower()
                or pd.api.types.is_datetime64_any_dtype(model_df[col])
            ):

                model_df.drop(
                    col,
                    axis=1,
                    inplace=True
                )

        # ======================================
        # ENCODE CATEGORICAL COLUMNS
        # ======================================

        le = LabelEncoder()

        for col in model_df.select_dtypes(
            include=['object']
        ).columns:

            model_df[col] = le.fit_transform(
                model_df[col].astype(str)
            )

        # ======================================
        # KEEP ONLY NUMERIC
        # ======================================

        model_df = model_df.select_dtypes(
            include=['int64', 'float64']
        )

        # ======================================
        # FILL MISSING VALUES
        # ======================================

        model_df = model_df.fillna(
            model_df.median(numeric_only=True)
        )

        # ======================================
        # REMOVE HIGH UNIQUE ID COLUMNS
        # ======================================

        drop_cols = []

        for col in model_df.columns:

            unique_ratio = (
                model_df[col].nunique() / len(model_df)
            )

            if unique_ratio > 0.95:

                drop_cols.append(col)

        model_df.drop(
            columns=drop_cols,
            inplace=True,
            errors='ignore'
        )

        # ======================================
        # DATASET SIZE CHECK
        # ======================================

        if len(model_df) < 30:

            return {

                "ml_message":
                    "Dataset too small for ML training"
            }
        
        # ======================================
        # AUTO TARGET COLUMN SELECTION
        # ======================================

        target_col = None

        priority_targets = [
            "sales",
            "revenue",
            "profit",
            "price",
            "target",
            "output",
            "label"
        ]

        for col in model_df.columns:
            if col.lower() in priority_targets:
                target_col = col
                break

        # If no business target found, use last column
        if target_col is None:
            target_col = model_df.columns[-1]

        # ======================================
        # FEATURES & TARGET
        # ======================================

        X = model_df.drop(
            target_col,
            axis=1
        )

        y = model_df[target_col]

        # ======================================
        # FEATURE CHECK
        # ======================================

        if X.shape[1] == 0:
            return {
                "ml_message": "Not enough features for prediction"
            }
        # ======================================
        # TRAIN TEST SPLIT
        # ======================================

        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=0.2,

            random_state=42
        )

        # ======================================
        # DETECT MODEL TYPE
        # ======================================

        unique_values = y.nunique()

        # ======================================
        # CLASSIFICATION MODEL
        # ======================================

        if unique_values <= 15:

            model = RandomForestClassifier(

                n_estimators=200,

                max_depth=10,

                random_state=42
            )

            model.fit(
                X_train,
                y_train
            )

            preds = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                preds
            ) * 100

            model_type = "Classification"

            train_score = model.score(
                X_train,
                y_train
            ) * 100

            test_score = model.score(
                X_test,
                y_test
            ) * 100

        # ======================================
        # REGRESSION MODEL
        # ======================================

        else:

            model = RandomForestRegressor(

                n_estimators=300,

                max_depth=15,

                min_samples_split=3,

                min_samples_leaf=1,

                random_state=42
            )

            model.fit(
                X_train,
                y_train
            )

            preds = model.predict(X_test)

            score = r2_score(
                y_test,
                preds
            )

            accuracy = max(
                round(score * 100, 2),
                0
            )

            model_type = "Regression"

            train_score = model.score(
                X_train,
                y_train
            ) * 100

            test_score = model.score(
                X_test,
                y_test
            ) * 100

        # ======================================
        # OVERFITTING CHECK
        # ======================================

        if train_score - test_score > 10:

            warning = "Possible overfitting detected"

        elif accuracy > 80:

            warning = "Excellent model performance"

        elif accuracy > 50:

            warning = "Good model performance"

        elif accuracy > 30:

            warning = "Average model performance"

        else:

            warning = (
                "Low accuracy. Dataset may not "
                "contain strong prediction patterns."
            )

        # ======================================
        # FEATURE IMPORTANCE
        # ======================================

        importance = {}

        for feature, value in zip(

            X.columns,
            model.feature_importances_
        ):

            importance[feature] = round(
                float(value),
                4
            )

        importance = dict(

            sorted(

                importance.items(),

                key=lambda x: x[1],

                reverse=True
            )[:5]
        )

        # ======================================
        # RETURN RESULTS
        # ======================================

        return {

            "model_type":
                model_type,

            "target_column":
                target_col,

            "ml_accuracy":
                round(float(accuracy), 2),

            "train_score":
                round(float(train_score), 2),

            "test_score":
                round(float(test_score), 2),

            "model_warning":
                warning,

            "ml_prediction_sample":
                round(float(preds[0]), 2),

            "feature_importance":
                importance,

            "ml_message":

                f"{model_type} model trained "
                f"successfully using "
                f"'{target_col}' column"
        }

    except Exception as e:

        return {

            "ml_message":
                f"ML Error: {str(e)}"
        }


# =========================
# PDF REPORT FUNCTION
# =========================

def generate_pdf_report(
    df,
    charts=None,
    y_test=None,
    y_pred=None,
    model_name=None
):

    from sklearn.metrics import r2_score

    # =========================
    # SAFE TEXT
    # =========================

    def safe_text(text):

        return str(text).encode(
            'latin-1',
            'replace'
        ).decode('latin-1')

    # =========================
    # CREATE PDF
    # =========================

    pdf = FPDF()

    pdf.set_auto_page_break(
        auto=True,
        margin=15
    )

    pdf.add_page()

    # =========================
    # TITLE
    # =========================

    pdf.set_font("Arial", 'B', 22)

    pdf.cell(

        0,
        15,

        safe_text(
            "Auto Data StoryLytics AI Report"
        ),

        ln=True,
        align='C'
    )

    pdf.ln(10)

    # =========================
    # DATASET OVERVIEW
    # =========================

    pdf.set_font("Arial", 'B', 16)

    pdf.cell(
        0,
        10,
        safe_text("Dataset Overview"),
        ln=True
    )

    pdf.set_font("Arial", '', 12)

    pdf.cell(
        0,
        8,
        safe_text(f"Rows: {df.shape[0]}"),
        ln=True
    )

    pdf.cell(
        0,
        8,
        safe_text(f"Columns: {df.shape[1]}"),
        ln=True
    )

    pdf.ln(8)

    # =========================
    # KEY INSIGHTS
    # =========================

    pdf.set_font("Arial", 'B', 16)

    pdf.cell(
        0,
        10,
        "Key Insights",
        ln=True
    )

    pdf.set_font("Arial", '', 12)

    important = get_important_columns(df)

    insights = get_ai_insights(
        df,
        important
    )["insights"]

    for insight in insights:

        pdf.multi_cell(
            0,
            8,
            safe_text(f"â€¢ {insight}")
        )
    # =========================
    # CORRELATION ANALYSIS
    # =========================

    pdf.set_font("Arial", 'B', 16)

    pdf.cell(
        0,
        10,
        safe_text("Correlation Analysis"),
        ln=True
    )

    corr = df.corr(
        numeric_only=True
    )

    if not corr.empty:

        cols = corr.columns

        pdf.set_font("Arial", '', 12)

        added = 0

        for i in range(len(cols)):

            for j in range(i + 1, len(cols)):

                value = corr.iloc[i, j]

                # Ignore weak correlations

                if abs(value) >= 0.5:

                    relation = (
                        "Positive Correlation"
                        if value > 0
                        else "Negative Correlation"
                    )

                    text = (

                        f"{cols[i]} â†” {cols[j]}\n"
                        f"{relation}\n"
                        f"{round(value, 2)}"
                    )

                    pdf.multi_cell(
                        0,
                        10,
                        safe_text(text)
                    )

                    pdf.ln(2)

                    added += 1

        if added == 0:

            pdf.multi_cell(
                0,
                8,
                safe_text(
                    "No strong correlations found."
                )
            )

    pdf.ln(8)

    # =========================
    # ML MODEL SECTION
    # =========================

    if y_test is not None and y_pred is not None:

        try:

            accuracy = r2_score(
                y_test,
                y_pred
            )

            pdf.set_font(
                "Arial",
                'B',
                16
            )

            pdf.cell(
                0,
                10,
                safe_text(
                    "ML Prediction Summary"
                ),
                ln=True
            )

            pdf.set_font(
                "Arial",
                '',
                12
            )

            pdf.cell(
                0,
                8,
                safe_text(
                    f"Model Type: {model_name}"
                ),
                ln=True
            )

            pdf.cell(
                0,
                8,
                safe_text(
                    f"Accuracy: {round(accuracy * 100, 2)}%"
                ),
                ln=True
            )

        except Exception as e:

            print(
                "ML PDF Error:",
                e
            )

    # =========================
    # SAVE PDF
    # =========================

    output_path = "static/AI_Report.pdf"

    pdf.output(output_path)

    return output_path
# =========================================================
# SAFE JSON CONVERTER
# =========================================================

def make_json_safe(obj):

    if isinstance(obj, dict):

        new_dict = {}

        for k, v in obj.items():

            new_key = str(k)

            new_dict[new_key] = make_json_safe(v)

        return new_dict

    elif isinstance(obj, list):

        return [make_json_safe(i) for i in obj]

    elif isinstance(obj, tuple):

        return tuple(make_json_safe(i) for i in obj)

    elif isinstance(obj, (
        np.integer,
        np.int32,
        np.int64
    )):

        return int(obj)

    elif isinstance(obj, (
        np.floating,
        np.float32,
        np.float64
    )):

        return float(obj)

    elif isinstance(obj, (
        pd.Timestamp,
        np.datetime64
    )):

        return str(obj)

    else:

        return obj
# =========================================================
# FILE UPLOAD ROUTE
# =========================================================

@app.route('/upload', methods=['POST'])
def upload_file():

    file = request.files.get('file')
    
    if not file:

        return jsonify({
            "error": "No file uploaded"
        }), 400

    try:

        # ================= READ FILE =================

        if file.filename.endswith('.csv'):

            df = pd.read_csv(file)

        elif file.filename.endswith('.xlsx'):

            df = pd.read_excel(file)

        else:

            return jsonify({
                "error": "Invalid file type"
            }), 400

        # ================= CLEANING =================

        before_cleaning = df.copy()

        df = df.drop_duplicates()

        df = df.ffill()

        cleaning_report = generate_cleaning_report(
            before_cleaning,
            df
        )

        # ================= INSIGHTS =================

        important = get_important_columns(df)

        insights_data = get_ai_insights(
            df,
            important
        )

        insights = insights_data.get(
            "insights",
            []
        )

        # ================= EDA =================

        eda_results = perform_eda(df)

        # ================= ML =================

        ml_results = train_ml_model(df)


        # ================= CHART RECOMMENDATIONS =================

        recommendations = recommend_charts(df)
        print("Recommendations:", len(recommendations))
        print(recommendations)
        
        charts = []

        for rec in recommendations:

            print("Trying:", rec)

            try:

                fig = generate_chart(df, rec)

                if fig is None:
                    print("Figure is None")
                    continue

                print("Chart generated successfully")

                charts.append({
                    "chart_type": str(rec["chart"]),
                    "title": str(rec.get("title", rec["chart"])),
                    "reason": str(rec.get("reason", "")),
                    "confidence": float(rec.get("score", 0)),
                    "graph": fig.to_json()
                })

            except Exception as e:
                print("Chart Error:", e)
                continue

        # ================= SUMMARY =================

        summary = (
            df.describe(include='all')
            .to_html()
        )

        # ================= PDF =================

        # ================= SAVE CHART IMAGES =================

        chart_paths = []

        for i, chart in enumerate(charts):

            try:

                fig = pio.from_json(chart["graph"])

                # Resize charts professionally
                fig.update_layout(
                    width=1000,
                    height=500
                )

                chart_path = f"static/chart_{i}.png"

                fig.write_image(chart_path)

                chart_paths.append(chart_path)

            except Exception as e:

                print("Chart Save Error:", e)

        # ================= ML DATA FOR PDF =================

        y_test = None
        y_pred = None
        model_name = None

        try:

            model_name = ml_results.get(
                "model_type",
                "AI Model"
            )

            # Dummy values if prediction not available
            # You can later store actual predictions

            if "ml_accuracy" in ml_results:

                y_test = np.array([1, 2, 3, 4, 5])

                accuracy = ml_results["ml_accuracy"] / 100

                y_pred = np.array([

                    1 * accuracy,
                    2 * accuracy,
                    3 * accuracy,
                    4 * accuracy,
                    5 * accuracy
                ])

        except Exception as e:

            print("ML PDF Error:", e)

        # ================= PDF GENERATION =================

        pdf_path = generate_pdf_report(

            df=df,

            charts=chart_paths,

            y_test=y_test,

            y_pred=y_pred,

            model_name=model_name
        )

        # ================= CLEAN RECOMMENDATIONS =================

        clean_recommendations = []

        for rec in recommendations:

            clean_rec = {}

            for key, value in rec.items():

                if isinstance(value, (
                    np.integer,
                    np.int32,
                    np.int64
                )):

                    clean_rec[key] = int(value)

                elif isinstance(value, (
                    np.floating,
                    np.float32,
                    np.float64
                )):

                    clean_rec[key] = float(value)

                elif isinstance(value, (
                    pd.Timestamp,
                    np.datetime64
                )):

                    clean_rec[key] = str(value)

                else:

                    clean_rec[key] = value

            clean_recommendations.append(
                clean_rec
            )

        # ================= FINAL RESPONSE =================
        print("Charts Count:", len(charts))
        response_data = {

            "summary": summary,

            "charts": charts,

            "chart_recommendations":
                clean_recommendations,

            "insights": insights,

            "rows": int(df.shape[0]),

            "columns": int(df.shape[1]),

            "missing":
                int(df.isnull().sum().sum()),

            "cleaning_report":
                cleaning_report,

            "eda":
                make_json_safe(eda_results),

            "ml_results":
                make_json_safe(ml_results),

            "pdf_report":
                pdf_path,

            "raw_data":
                df.astype(str)
                .to_dict(orient="records")
        }

        return jsonify(
            make_json_safe(response_data)
        )

    except Exception as e:

        return jsonify({
            "error": str(e)
        })
# =========================================================
# RUN APP
# =========================================================

if __name__ == '__main__':

    app.run(
        debug=True,
        use_reloader=False
    )
