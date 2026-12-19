#!/usr/bin/env python3
"""Streamlit frontend for Spark/Hadoop StackOverflow dedup results."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ERROR_RE = re.compile(r"(ORA-\d{4,5}|PLS-\d{4,5}|SQLSTATE[:= ]?[A-Z0-9]+)", re.IGNORECASE)


st.set_page_config(
    page_title="Spark/Hadoop StackOverflow 问题去重展示",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
<style>
    .stApp {
        background: #f8fafc;
        color: #111827;
        font-family: "Inter", "PingFang SC", "Microsoft YaHei", sans-serif;
    }
    #MainMenu, footer { visibility: hidden; }
    h1, h2, h3 { color: #111827; letter-spacing: 0; }
    .page-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.25rem 0;
    }
    .subtle {
        color: #64748b;
        font-size: 0.98rem;
        margin-bottom: 1.1rem;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 16px 18px;
        min-height: 104px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
    }
    .metric-label {
        color: #64748b;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0;
    }
    .metric-value {
        color: #0f172a;
        font-size: 2rem;
        font-weight: 800;
        margin-top: 6px;
    }
    .metric-note {
        color: #64748b;
        font-size: 0.84rem;
        margin-top: 5px;
    }
    .panel {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .cluster-box {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .pill {
        display: inline-block;
        border-radius: 999px;
        padding: 3px 9px;
        background: #eef2ff;
        color: #3730a3;
        font-size: 0.78rem;
        font-weight: 700;
        margin-right: 6px;
    }
    .table-wrap {
        overflow: auto;
        max-height: 420px;
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
    }
    table.local-table {
        border-collapse: collapse;
        width: 100%;
        font-size: 0.88rem;
    }
    table.local-table th {
        position: sticky;
        top: 0;
        background: #f1f5f9;
        color: #0f172a;
        text-align: left;
        padding: 9px 10px;
        border-bottom: 1px solid #e5e7eb;
    }
    table.local-table td {
        padding: 8px 10px;
        border-bottom: 1px solid #f1f5f9;
        color: #1f2937;
        vertical-align: top;
    }
    table.local-table tr:nth-child(even) td {
        background: #f8fafc;
    }
    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e5e7eb;
    }
</style>
""",
    unsafe_allow_html=True,
)


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as infile:
        for line in infile:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_error_code(text: str | None) -> str:
    if not text:
        return "NO_CODE"
    match = ERROR_RE.search(text)
    return match.group(1).upper().replace(" ", "") if match else "NO_CODE"


def short_title(text: str | None, limit: int = 150) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1] + "..."


def format_int(value) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return "0"


def render_metric(label: str, value, note: str = "") -> None:
    st.markdown(
        f"""
<div class="metric-card">
  <div class="metric-label">{label}</div>
  <div class="metric-value">{value}</div>
  <div class="metric-note">{note}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_table(df: pd.DataFrame, max_height: int = 420) -> None:
    safe = df.copy()
    for col in safe.columns:
        safe[col] = safe[col].astype(str)
    html = safe.to_html(index=False, escape=True, classes="local-table")
    st.markdown(f'<div class="table-wrap" style="max-height:{max_height}px">{html}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_frontend_data(data_dir: str):
    data_path = Path(data_dir)
    metrics_path = data_path / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = {}

    summary_rows = read_jsonl(data_path / "cluster_summary_all.jsonl")
    sample_rows = read_jsonl(data_path / "cluster_samples.jsonl")
    edge_rows = read_jsonl(data_path / "edges.jsonl")
    point_rows = read_jsonl(data_path / "points_3d.jsonl")

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df["cluster_id"] = summary_df["cluster_id"].astype(str)
        summary_df["cluster_size"] = pd.to_numeric(summary_df["cluster_size"], errors="coerce").fillna(1).astype(int)
        if "error_code" not in summary_df.columns:
            summary_df["error_code"] = summary_df["representative_title"].map(extract_error_code)
        summary_df["error_code"] = summary_df["error_code"].fillna("NO_CODE")
        summary_df["representative_title_short"] = summary_df["representative_title"].map(short_title)

    samples_df = pd.DataFrame(sample_rows)
    edges_df = pd.DataFrame(edge_rows)
    if not edges_df.empty:
        for col in ("src", "dst"):
            edges_df[col] = edges_df[col].astype(str)
        if "distance" not in edges_df.columns:
            edges_df["distance"] = pd.NA
        if "similarity" not in edges_df.columns:
            edges_df["similarity"] = pd.NA
        for col in ("src_title", "dst_title"):
            if col not in edges_df.columns:
                edges_df[col] = ""
        for col in ("distance", "similarity"):
            edges_df[col] = pd.to_numeric(edges_df[col], errors="coerce")

    points_df = pd.DataFrame(point_rows)
    if not points_df.empty:
        points_df["question_id"] = points_df["question_id"].astype(str)
        points_df["cluster_id"] = points_df["cluster_id"].astype(str)
        points_df["cluster_size"] = pd.to_numeric(points_df["cluster_size"], errors="coerce").fillna(1).astype(int)
        points_df["error_code"] = points_df["error_code"].fillna("NO_CODE")
        for col in ("x", "y", "z"):
            points_df[col] = pd.to_numeric(points_df[col], errors="coerce")
        points_df["title_short"] = points_df["title"].map(short_title)

    qid_index: Dict[str, dict] = {}
    if not summary_df.empty:
        for row in summary_rows:
            cluster_id = str(row.get("cluster_id", ""))
            cluster_size = int(row.get("cluster_size", 1) or 1)
            error_code = row.get("error_code") or extract_error_code(row.get("representative_title"))
            qids = row.get("member_question_ids") or []
            titles = row.get("sample_titles") or []
            for idx, qid in enumerate(qids):
                qid_str = str(qid)
                title = titles[idx] if idx < len(titles) else row.get("representative_title", "")
                qid_index[qid_str] = {
                    "question_id": qid_str,
                    "title": title,
                    "cluster_id": cluster_id,
                    "cluster_size": cluster_size,
                    "error_code": error_code,
                    "representative_title": row.get("representative_title", ""),
                }

    if not metrics and not summary_df.empty:
        metrics = {
            "total_questions": int(summary_df["cluster_size"].sum()),
            "summary_count": int(len(summary_df)),
            "non_singleton_clusters": int((summary_df["cluster_size"] > 1).sum()),
            "max_cluster_size": int(summary_df["cluster_size"].max()),
            "edge_count": int(len(edges_df)),
            "sampled_points": int(len(points_df)),
        }

    return metrics, summary_df, samples_df, edges_df, points_df, qid_index


def ensure_data_loaded():
    required = [
        DATA_DIR / "metrics.json",
        DATA_DIR / "cluster_summary_all.jsonl",
        DATA_DIR / "cluster_samples.jsonl",
        DATA_DIR / "edges.jsonl",
        DATA_DIR / "points_3d.jsonl",
    ]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        st.error("展示数据还没有准备好。缺少文件: " + ", ".join(missing))
        st.code(
            """# 先在服务器导出，再下载到本地
spark-submit visualization/export_frontend_data.py \\
  --vectors /data/stackoverflow/spark_dedup_v3/tfidf_vectors \\
  --clusters /data/stackoverflow/spark_dedup_v3/clusters \\
  --edges /data/stackoverflow/spark_dedup_v3/lsh_edges \\
  --output-local /path/to/results/frontend_export

scp -O -r user@spark-master.example.org:/path/to/results/frontend_export/* \\
  spark_hadoop_text_dedup/visualization/data/""",
            language="bash",
        )
        st.stop()


ensure_data_loaded()
metrics, summary_df, samples_df, edges_df, points_df, qid_index = load_frontend_data(str(DATA_DIR))
projection_method = metrics.get("projection_method", "spark_pca")
projection_label = "Spark ML PCA 三维投影" if projection_method == "spark_pca" else "稳定簇布局展示"
projection_note = metrics.get(
    "projection_note",
    "TF-IDF vectors are projected or arranged into 3D points for local presentation.",
)


st.sidebar.title("Spark/Hadoop 去重展示")
page = st.sidebar.radio(
    "导航",
    ["全局概览", "重复簇浏览", "3D 空间可视化", "问题查重查询"],
)
st.sidebar.markdown("---")
st.sidebar.caption("数据来源: spark_dedup_v3 HDFS 输出")
if metrics.get("exported_at"):
    st.sidebar.caption(f"导出时间: {metrics['exported_at']}")


if page == "全局概览":
    st.markdown('<div class="page-title">Spark/Hadoop 运维文本聚类与问题去重</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtle">展示三节点 Spark/Hadoop 流水线在 StackOverflow Oracle 问答数据上的去重结果。</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric("总问题数", format_int(metrics.get("total_questions")), "清洗并向量化的问题数量")
    with c2:
        render_metric("LSH 相似边", format_int(metrics.get("edge_count")), "bounded LSH 过滤后的候选重复边")
    with c3:
        render_metric("非单点簇", format_int(metrics.get("non_singleton_clusters")), "包含至少 2 个问题的重复簇")
    with c4:
        render_metric("最大簇大小", format_int(metrics.get("max_cluster_size")), "当前最大重复问题簇")

    st.markdown("")
    left, right = st.columns([1.1, 1])

    with left:
        st.markdown("### Top 重复簇")
        top_clusters = summary_df[summary_df["cluster_size"] > 1].head(20).copy()
        if top_clusters.empty:
            st.info("没有重复簇数据。")
        else:
            top_clusters["label"] = top_clusters["error_code"] + " / " + top_clusters["cluster_id"]
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=top_clusters["cluster_size"],
                        y=top_clusters["label"],
                        orientation="h",
                        marker_color="#2563eb",
                        hovertext=top_clusters["representative_title_short"],
                    )
                ]
            )
            fig.update_layout(
                height=520,
                margin=dict(l=20, r=20, t=20, b=30),
                xaxis_title="簇大小",
                yaxis_title="簇",
                yaxis=dict(autorange="reversed"),
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
                font=dict(color="#111827"),
            )
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### 错误码分布")
        err_df = summary_df[summary_df["cluster_size"] > 1]["error_code"].value_counts().reset_index()
        err_df.columns = ["error_code", "clusters"]
        err_df = err_df.head(12)
        if err_df.empty:
            st.info("没有错误码分布数据。")
        else:
            fig = px.pie(
                err_df,
                names="error_code",
                values="clusters",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig.update_layout(height=420, margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor="#ffffff")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### 导出数据")
        st.write(
            {
                "cluster_summary_all": f"{len(summary_df):,} rows",
                "cluster_samples": f"{len(samples_df):,} rows",
                "edges": f"{len(edges_df):,} rows",
                "points_3d": f"{len(points_df):,} rows",
            }
        )
        st.markdown("</div>", unsafe_allow_html=True)


elif page == "重复簇浏览":
    st.markdown('<div class="page-title">重复簇浏览</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtle">按簇大小、错误码和关键词检查系统发现的重复问题组。</div>', unsafe_allow_html=True)

    duplicate_df = summary_df[summary_df["cluster_size"] > 1].copy()
    col_a, col_b, col_c = st.columns([1, 1, 2])
    with col_a:
        min_size = st.slider("最小簇大小", min_value=2, max_value=int(max(2, duplicate_df["cluster_size"].max())), value=2)
    with col_b:
        error_codes = ["全部"] + sorted([x for x in duplicate_df["error_code"].dropna().unique() if x])
        selected_error = st.selectbox("错误码", error_codes)
    with col_c:
        keyword = st.text_input("关键词", placeholder="例如 ORA-00907 或 missing parenthesis")

    filtered = duplicate_df[duplicate_df["cluster_size"] >= min_size].copy()
    if selected_error != "全部":
        filtered = filtered[filtered["error_code"] == selected_error]
    if keyword:
        needle = keyword.lower()
        filtered = filtered[
            filtered["representative_title"].fillna("").str.lower().str.contains(needle)
            | filtered["sample_titles"].astype(str).str.lower().str.contains(needle)
            | filtered["member_question_ids"].astype(str).str.lower().str.contains(needle)
        ]

    st.caption(f"当前显示 {len(filtered):,} 个重复簇")

    for _, row in filtered.head(30).iterrows():
        sample_titles = row.get("sample_titles") or []
        member_ids = row.get("member_question_ids") or []
        preview = pd.DataFrame(
            {
                "question_id": [str(x) for x in member_ids[: min(12, len(member_ids))]],
                "title": [short_title(x, 120) for x in sample_titles[: min(12, len(sample_titles))]],
            }
        )
        st.markdown(
            f"""
<div class="cluster-box">
  <span class="pill">{row['error_code']}</span>
  <span class="pill">cluster {row['cluster_id']}</span>
  <span class="pill">size {row['cluster_size']}</span>
  <div style="font-weight:800; margin-top:8px; color:#0f172a;">{short_title(row.get('representative_title'), 220)}</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if not preview.empty:
            render_table(preview, max_height=260)


elif page == "3D 空间可视化":
    st.markdown('<div class="page-title">3D 空间可视化</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="subtle">{projection_label}；颜色默认按错误码区分。{projection_note}</div>',
        unsafe_allow_html=True,
    )

    if points_df.empty:
        st.warning("points_3d.jsonl 为空，无法绘制 3D 图。")
    else:
        col_a, col_b, col_c = st.columns([1, 1, 1])
        with col_a:
            color_mode = st.selectbox("颜色维度", ["error_code", "cluster_id"])
        with col_b:
            only_duplicates = st.checkbox("只看重复簇", value=True)
        with col_c:
            max_display = st.slider("最多显示点数", 500, int(max(500, len(points_df))), min(6000, len(points_df)), 500)

        plot_df = points_df.copy()
        if only_duplicates:
            plot_df = plot_df[plot_df["cluster_size"] > 1]
        plot_df = plot_df.head(max_display)

        fig = px.scatter_3d(
            plot_df,
            x="x",
            y="y",
            z="z",
            color=color_mode,
            hover_name="title_short",
            hover_data={
                "question_id": True,
                "cluster_id": True,
                "cluster_size": True,
                "error_code": True,
                "x": False,
                "y": False,
                "z": False,
            },
            opacity=0.76,
            color_discrete_sequence=px.colors.qualitative.Light24,
        )
        fig.update_traces(marker=dict(size=4, line=dict(width=0)))
        fig.update_layout(
            height=720,
            margin=dict(l=0, r=0, t=20, b=0),
            scene=dict(
                xaxis_title="X" if projection_method != "spark_pca" else "PCA-1",
                yaxis_title="Y" if projection_method != "spark_pca" else "PCA-2",
                zaxis_title="Z" if projection_method != "spark_pca" else "PCA-3",
                bgcolor="#ffffff",
            ),
            paper_bgcolor="#ffffff",
            font=dict(color="#111827"),
        )
        st.plotly_chart(fig, use_container_width=True)


elif page == "问题查重查询":
    st.markdown('<div class="page-title">问题查重查询</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtle">输入已有 question_id，查看其重复簇、相似边和判定依据。</div>', unsafe_allow_html=True)

    default_qid = "13452963" if "13452963" in qid_index else next(iter(qid_index), "")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        query_id = st.text_input("Question ID", value=default_qid)
    with col_b:
        random_duplicate = st.button("随机重复簇问题", use_container_width=True)

    if random_duplicate and not summary_df.empty:
        candidates = summary_df[summary_df["cluster_size"] > 1].head(100)
        if not candidates.empty:
            first = candidates.sample(1, random_state=None).iloc[0]
            ids = first.get("member_question_ids") or []
            if ids:
                query_id = str(ids[0])

    if query_id:
        record = qid_index.get(str(query_id))
        if not record:
            st.error("没有找到该 question_id。当前本地索引来自 cluster_summary_all.jsonl。")
        else:
            cluster_id = str(record["cluster_id"])
            cluster_size = int(record["cluster_size"])
            error_code = record.get("error_code", "NO_CODE")

            c1, c2, c3 = st.columns(3)
            with c1:
                render_metric("Question ID", query_id, short_title(record.get("title"), 70))
            with c2:
                render_metric("所属簇", cluster_id, f"cluster_size = {cluster_size}")
            with c3:
                status = "重复簇" if cluster_size > 1 else "单点簇"
                render_metric("判定", status, error_code)

            if cluster_size > 1:
                st.success("该问题已经被连通分量聚类归入重复问题簇。")
            else:
                st.info("该问题当前是单点簇，未发现稳定重复关系。")

            st.markdown("### 同簇问题")
            cluster_row = summary_df[summary_df["cluster_id"] == cluster_id]
            if cluster_row.empty:
                st.warning("没有找到簇摘要。")
            else:
                row = cluster_row.iloc[0]
                ids = row.get("member_question_ids") or []
                titles = row.get("sample_titles") or []
                cluster_table = pd.DataFrame(
                    {
                        "question_id": [str(x) for x in ids],
                        "title": [short_title(titles[i] if i < len(titles) else "", 180) for i in range(len(ids))],
                    }
                )
                cluster_table.insert(0, "current", cluster_table["question_id"].map(lambda x: "yes" if x == query_id else ""))
                render_table(cluster_table, max_height=420)

            st.markdown("### 相关 LSH 相似边")
            if edges_df.empty:
                st.warning("edges.jsonl 为空。")
            else:
                related_edges = edges_df[(edges_df["src"] == str(query_id)) | (edges_df["dst"] == str(query_id))].copy()
                if related_edges.empty:
                    st.info("这个问题没有直接 LSH 边；如果它在重复簇中，可能通过其他节点传递连接。")
                else:
                    related_edges["other_question_id"] = related_edges.apply(
                        lambda r: r["dst"] if r["src"] == str(query_id) else r["src"], axis=1
                    )
                    related_edges["other_title"] = related_edges.apply(
                        lambda r: r["dst_title"] if r["src"] == str(query_id) else r["src_title"], axis=1
                    )
                    related_edges["other_title"] = related_edges.apply(
                        lambda r: r["other_title"]
                        or qid_index.get(str(r["other_question_id"]), {}).get("title", ""),
                        axis=1,
                    )
                    related_edges = related_edges.sort_values("similarity", ascending=False)
                    display_edges = related_edges[["other_question_id", "other_title", "similarity", "distance"]].copy()
                    display_edges["other_title"] = display_edges["other_title"].map(lambda x: short_title(x, 160))
                    display_edges["similarity"] = display_edges["similarity"].map(
                        lambda x: "" if pd.isna(x) else f"{x:.4f}"
                    )
                    display_edges["distance"] = display_edges["distance"].map(
                        lambda x: "" if pd.isna(x) else f"{x:.4f}"
                    )
                    render_table(display_edges, max_height=360)
