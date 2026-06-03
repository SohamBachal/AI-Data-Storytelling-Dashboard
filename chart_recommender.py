import pandas as pd
import numpy as np
import plotly.express as px


def _is_numeric_text(series):
    raw = series.dropna().astype(str).str.strip()

    if len(raw) == 0:
        return False

    return raw.str.match(
        r"^[\$]?\s*-?[\d,]+(?:\.\d+)?%?$"
    ).mean() >= 0.70


def _coerce_numeric_text(series):
    cleaned = (
        series
        .astype(str)
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )

    return pd.to_numeric(cleaned, errors="coerce")


def _prepare_dataframe(df):
    df = df.copy()

    primary_keywords = [
        "id",
        "customer_id",
        "student_id",
        "transaction_id",
        "order_id",
        "account_number",
        "roll_no",
        "serial",
        "sr_no",
        "index"
    ]

    valid_columns = []

    for col in df.columns:
        col_lower = str(col).lower().replace(" ", "_")

        if any(pk in col_lower for pk in primary_keywords):
            continue

        valid_columns.append(col)

    df = df[valid_columns]

    datetime_cols = []

    for col in df.columns:
        try:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                datetime_cols.append(col)
                continue

            if pd.api.types.is_numeric_dtype(df[col]):
                continue

            sample = df[col].dropna().astype(str).head(20)

            if len(sample) == 0:
                continue

            looks_like_date = sample.str.contains(
                r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b",
                case=False,
                regex=True
            ).mean() >= 0.60

            if not looks_like_date:
                continue

            converted = pd.to_datetime(df[col], errors="coerce")

            if converted.notna().sum() > len(df) * 0.80:
                df[col] = converted
                datetime_cols.append(col)

        except Exception:
            pass

    for col in df.columns:
        if col in datetime_cols:
            continue

        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ) and _is_numeric_text(df[col]):
            converted = _coerce_numeric_text(df[col])

            if converted.notna().sum() >= len(df) * 0.70:
                df[col] = converted

    numerical = df.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    numerical = [col for col in numerical if col not in datetime_cols]

    categorical = []

    for col in df.columns:
        if col in numerical or col in datetime_cols:
            continue

        if df[col].nunique(dropna=True) >= 2:
            categorical.append(col)

    return df, numerical, categorical, datetime_cols


def _dedupe_recommendations(recommendations):
    unique = []
    seen = set()

    for rec in recommendations:
        key = (
            rec.get("chart"),
            str(rec.get("x")),
            str(rec.get("y")),
            str(rec.get("names")),
            str(rec.get("values")),
            str(rec.get("columns"))
        )

        if key in seen:
            continue

        seen.add(key)
        unique.append(rec)

    return unique


def recommend_charts(df, top_n=5):
    """
    Return diverse chart recommendations.
    Prioritizes at least one bar, scatter, box, line, and pie chart
    whenever the uploaded data can support them.
    """

    df, numerical, categorical, datetime_cols = _prepare_dataframe(df)

    recommendations = []

    # Natural line charts: date/time against a numeric metric.
    for date_col in datetime_cols:
        for num_col in numerical:
            recommendations.append({
                "score": 95,
                "chart": "line",
                "title": "Line Chart",
                "x": date_col,
                "y": num_col,
                "reason": f"Trend analysis of {num_col} over time"
            })

    # Fallback line: show numeric movement by row order when no date exists.
    if not any(rec["chart"] == "line" for rec in recommendations) and numerical:
        recommendations.append({
            "score": 75,
            "chart": "line",
            "title": "Line Chart",
            "x": "__row_index__",
            "y": numerical[0],
            "reason": f"Trend of {numerical[0]} by row order"
        })

    # Bar charts: categorical comparison when possible.
    for cat_col in categorical:
        unique_count = df[cat_col].nunique(dropna=True)

        if 2 <= unique_count <= 25:
            for num_col in numerical:
                recommendations.append({
                    "score": 90,
                    "chart": "bar",
                    "title": "Bar Chart",
                    "x": cat_col,
                    "y": num_col,
                    "reason": f"Compare {num_col} across {cat_col}"
                })

    # Fallback bar: category frequency.
    if not any(rec["chart"] == "bar" for rec in recommendations) and categorical:
        recommendations.append({
            "score": 70,
            "chart": "count-bar",
            "title": "Bar Chart",
            "x": categorical[0],
            "reason": f"Top values in {categorical[0]}"
        })

    # Pie charts: part-to-whole for small categorical columns.
    for cat_col in categorical:
        unique_count = df[cat_col].nunique(dropna=True)

        if 2 <= unique_count <= 10:
            if numerical:
                recommendations.append({
                    "score": 82,
                    "chart": "pie",
                    "title": "Pie Chart",
                    "names": cat_col,
                    "values": numerical[0],
                    "reason": f"Part-to-whole view of {numerical[0]} by {cat_col}"
                })
            else:
                recommendations.append({
                    "score": 68,
                    "chart": "count-pie",
                    "title": "Pie Chart",
                    "names": cat_col,
                    "reason": f"Share of records by {cat_col}"
                })

    # Scatter plots: relationship between two numeric columns.
    for i in range(len(numerical)):
        for j in range(i + 1, len(numerical)):
            col1 = numerical[i]
            col2 = numerical[j]
            corr = abs(df[col1].corr(df[col2]))
            score = 80 + (corr * 10 if pd.notna(corr) else 0)

            recommendations.append({
                "score": score,
                "chart": "scatter",
                "title": "Scatter Plot",
                "x": col1,
                "y": col2,
                "reason": f"Relationship between {col1} and {col2}"
            })

    # Fallback scatter: row order against one numeric metric.
    if not any(rec["chart"] == "scatter" for rec in recommendations) and numerical:
        recommendations.append({
            "score": 72,
            "chart": "scatter",
            "title": "Scatter Plot",
            "x": "__row_index__",
            "y": numerical[0],
            "reason": f"Spread of {numerical[0]} by row order"
        })

    # Box plots: distribution/outliers for numeric columns.
    if numerical:
        recommendations.append({
            "score": 100,
            "chart": "box",
            "title": "Box Plot",
            "y": numerical[0],
            "reason": f"Outlier Detection in {numerical[0]}"
        })
    # Optional extra charts after the core five are represented.
    if numerical:
        recommendations.append({
            "score": 100,
            "chart": "histogram",
            "title": "Histogram",
            "x": numerical[0],
            "reason": f"Distribution of {numerical[0]}"
        })

    if len(numerical) >= 2:
        recommendations.append({
            "score": 100,
            "chart": "scatter",
            "title": "Scatter Plot",
            "x": numerical[0],
            "y": numerical[1],
            "reason": f"Relationship between {numerical[0]} and {numerical[1]}"
        })
    
    if len(numerical) >= 2:
        recommendations.append({
            "score": 100,
            "chart": "heatmap",
            "title": "Correlation Heatmap",
            "columns": numerical,
            "reason": "Correlation between numerical features"
        })

    recommendations = _dedupe_recommendations(recommendations)

    # ==========================================
    # ONE BEST CHART PER TYPE
    # ==========================================

    selected = []
    added_types = set()

    for rec in sorted(
        recommendations,
        key=lambda x: x["score"],
        reverse=True
    ):

        chart_type = rec["chart"]

        if chart_type == "count-bar":
            chart_type = "bar"

        if chart_type == "count-pie":
            chart_type = "pie"

        if chart_type in added_types:
            continue

        selected.append(rec)
        added_types.add(chart_type)

    return selected

def generate_chart(df, rec):
    """
    Generate Plotly chart from recommendation.
    """

    try:
        df = df.copy()

        def coerce_chart_column(column):
            if column not in df.columns:
                return

            if (
                pd.api.types.is_object_dtype(df[column])
                or pd.api.types.is_string_dtype(df[column])
            ) and _is_numeric_text(df[column]):
                converted = _coerce_numeric_text(df[column])

                if converted.notna().sum() >= len(df) * 0.70:
                    df[column] = converted

        for key in ["x", "y", "names", "values"]:
            value = rec.get(key)

            if isinstance(value, list):
                for column in value:
                    coerce_chart_column(column)
            elif value is not None:
                coerce_chart_column(value)

        if rec.get("x") == "__row_index__":
            df["Row Number"] = range(1, len(df) + 1)
            rec = rec.copy()
            rec["x"] = "Row Number"

        if rec["chart"] == "line":
            return px.line(
                df,
                x=rec["x"],
                y=rec["y"],
                title=rec["reason"]
            )

        if rec["chart"] == "multi-line":
            return px.line(
                df,
                x=rec["x"],
                y=rec["y"],
                title=rec["reason"]
            )

        if rec["chart"] == "bar":
            grouped = (
                df.groupby(rec["x"], dropna=False)[rec["y"]]
                .mean()
                .reset_index()
                .head(20)
            )

            return px.bar(
                grouped,
                x=rec["x"],
                y=rec["y"],
                title=rec["reason"]
            )

        if rec["chart"] == "count-bar":
            counts = (
                df[rec["x"]]
                .value_counts()
                .head(10)
                .reset_index()
            )
            counts.columns = [rec["x"], "Count"]

            return px.bar(
                counts,
                x=rec["x"],
                y="Count",
                title=rec["reason"]
            )

        if rec["chart"] == "pie":
            grouped = (
                df.groupby(rec["names"], dropna=False)[rec["values"]]
                .sum()
                .reset_index()
                .head(10)
            )

            return px.pie(
                grouped,
                names=rec["names"],
                values=rec["values"],
                title=rec["reason"]
            )

        if rec["chart"] == "count-pie":
            counts = (
                df[rec["names"]]
                .value_counts()
                .head(10)
                .reset_index()
            )
            counts.columns = [rec["names"], "Count"]

            return px.pie(
                counts,
                names=rec["names"],
                values="Count",
                title=rec["reason"]
            )

        if rec["chart"] == "scatter":
            return px.scatter(
                df,
                x=rec["x"],
                y=rec["y"],
                title=rec["reason"]
            )

        if rec["chart"] == "histogram":
            return px.histogram(
                df,
                x=rec["x"],
                title=rec["reason"]
            )

        if rec["chart"] == "box":
            return px.box(
                df,
                y=rec["y"],
                title=rec["reason"]
            )

        if rec["chart"] == "heatmap":
            numeric_cols = df[rec.get("columns", [])].select_dtypes(
                include=["int64", "float64", "int32", "float32"]
            )

            corr = numeric_cols.corr()

            return px.imshow(
                corr,
                text_auto=True,
                title=rec["reason"]
            )

        return None

    except Exception as e:
        print("Chart Generation Error:", e)
        return None
