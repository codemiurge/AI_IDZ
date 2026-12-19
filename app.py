from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.predict import AuthorPredictor


BG = "#F7F6F2"
PAPER = "#FFFFFF"
INK = "#292D30"
MUTED = "#737A7F"
ACCENT = "#A85F43"
SECONDARY = "#748A91"
BAR = "#BCC4C6"
GRID = "#E7E3DC"

st.set_page_config(
    page_title="Определение авторства",
    layout="wide",
)

st.markdown(
    f"""
    <style>
      .stApp {{ background: {BG}; color: {INK}; }}
      [data-testid="stHeader"] {{ background: rgba(247, 246, 242, 0.96); }}
      .block-container {{ max-width: 1120px; padding-top: 2.4rem; padding-bottom: 3rem; }}
      h1, h2, h3 {{ color: {INK}; letter-spacing: -0.025em; }}
      h1 {{ font-size: 2.25rem !important; font-weight: 650 !important; }}
      h2 {{ font-size: 1.35rem !important; font-weight: 620 !important; }}
      h3 {{ font-size: 1.05rem !important; font-weight: 600 !important; }}
      p, label, [data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
      [data-testid="stTextArea"] textarea {{
        background: {PAPER}; color: {INK}; border: 1px solid #DCD7CF;
        border-radius: 8px; line-height: 1.55;
      }}
      [data-testid="stTextArea"] textarea:focus {{
        border-color: {ACCENT}; box-shadow: 0 0 0 1px {ACCENT};
      }}
      [data-testid="stSelectbox"] [role="combobox"] {{
        background: {PAPER}; border-color: #DCD7CF; border-radius: 8px;
      }}
      .stButton > button {{
        background: {ACCENT}; color: white; border: 1px solid {ACCENT};
        border-radius: 7px; padding: 0.55rem 1.2rem; font-weight: 600;
      }}
      .stButton > button:hover {{ background: #8F4F38; border-color: #8F4F38; color: white; }}
      [data-testid="stMetric"] {{
        background: {PAPER}; border: 1px solid #E5E0D8; border-radius: 8px;
        padding: 0.85rem 1rem;
      }}
      [data-testid="stDataFrame"] {{ background: {PAPER}; }}
      hr {{ border-color: {GRID}; }}
      .eyebrow {{
        color: {ACCENT}; font-size: 0.76rem; font-weight: 700;
        letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.45rem;
      }}
      .author-result {{
        background: {PAPER}; border: 1px solid #E5E0D8; border-left: 4px solid {ACCENT};
        border-radius: 8px; padding: 1rem 1.2rem; margin: 0.2rem 0 1rem 0;
      }}
      .author-result-label {{ color: {MUTED}; font-size: 0.82rem; margin-bottom: 0.25rem; }}
      .author-result-name {{ color: {INK}; font-size: 1.55rem; font-weight: 650; }}
      .section-kicker {{
        color: {MUTED}; font-size: 0.75rem; font-weight: 700;
        letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.35rem;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> AuthorPredictor:
    return AuthorPredictor()


def set_plot_style(ax, fig) -> None:
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle="--")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def ranking_figure(ranking: list[dict], score_type: str):
    ordered = list(reversed(ranking))
    labels = [item["author"] for item in ordered]
    values = [float(item["score"]) for item in ordered]
    colors = [ACCENT if item["author"] == ranking[0]["author"] else BAR for item in ordered]

    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    set_plot_style(ax, fig)
    bars = ax.barh(labels, values, color=colors, height=0.62)

    if score_type == "softmax":
        ax.set_xlabel("Оценка, %", color=MUTED, labelpad=9)
        upper = max(values) * 1.22 if values else 1
        ax.set_xlim(0, max(upper, 0.1))
        for bar, value in zip(bars, values):
            ax.text(value + upper * 0.015, bar.get_y() + bar.get_height() / 2,
                    f"{value * 100:.1f}%", va="center", ha="left", color=INK, fontsize=9)
    else:
        ax.set_xlabel("Оценка классификатора", color=MUTED, labelpad=9)
        low = min(values + [0.0])
        high = max(values + [0.0])
        span = max(high - low, 0.25)
        ax.set_xlim(low - span * 0.12, high + span * 0.2)
        ax.axvline(0, color="#8B9295", linewidth=0.9)
        for bar, value in zip(bars, values):
            offset = span * 0.018
            if value >= 0:
                ax.text(value + offset, bar.get_y() + bar.get_height() / 2,
                        f"{value:.3f}", va="center", ha="left", color=INK, fontsize=9)
            else:
                ax.text(value - offset, bar.get_y() + bar.get_height() / 2,
                        f"{value:.3f}", va="center", ha="right", color=INK, fontsize=9)

    ax.set_ylabel("")
    ax.xaxis.label.set_size(9)
    fig.tight_layout(pad=1.4)
    return fig


def contribution_figure(contributions: list[dict]):
    ordered = list(reversed(contributions))
    labels = [item["feature"].replace(" ", "·").replace("\n", "↵") for item in ordered]
    values = [float(item["contribution"]) for item in ordered]

    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    set_plot_style(ax, fig)
    bars = ax.barh(labels, values, color=SECONDARY, height=0.62)
    ax.set_xlabel("Вклад в оценку класса", color=MUTED, labelpad=9)
    ax.xaxis.label.set_size(9)
    upper = max(values) * 1.24 if values else 1
    ax.set_xlim(0, max(upper, 0.01))
    for bar, value in zip(bars, values):
        ax.text(value + upper * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{value:.4f}", va="center", ha="left", color=INK, fontsize=8)
    fig.tight_layout(pad=1.4)
    return fig


st.title("Определение авторства литературного текста")
st.caption("Сопоставление с произведениями шести авторов русского корпуса.")

model_col, authors_col = st.columns([1, 2.1])
with model_col:
    selected_model = st.selectbox(
        "Модель",
        options=["TF-IDF + LinearSVC", "CharCNN"],
    )
with authors_col:
    st.markdown("<div style='height: 1.75rem'></div>", unsafe_allow_html=True)
    st.caption("А. Чехов · Л. Толстой · Ф. Достоевский · М. Горький · В. Брюсов · Н. Гоголь")

st.markdown('<div class="section-kicker">ТЕКСТ ДЛЯ АНАЛИЗА</div>', unsafe_allow_html=True)
text = st.text_area(
    "Текст литературного произведения",
    height=245,
    placeholder="Вставьте предложение, абзац или фрагмент произведения...",
    label_visibility="collapsed",
)

count_col, button_col = st.columns([3, 1])
with count_col:
    st.caption(f"Количество символов: {len(text.strip()):,}")
with button_col:
    analyze_clicked = st.button(
        "Анализировать текст",
        type="primary",
        use_container_width=True,
        disabled=not bool(text.strip()),
    )

if analyze_clicked:
    try:
        with st.spinner("Анализ..."):
            result = get_predictor().predict(text, selected_model)

        ranking = result["ranking"]
        winner = ranking[0]
        st.divider()
        st.markdown('<div class="section-kicker">РЕЗУЛЬТАТ</div>', unsafe_allow_html=True)
        st.markdown(
            f"<div class='author-result'>"
            f"<div class='author-result-label'>Наиболее близкий автор</div>"
            f"<div class='author-result-name'>{winner['author']}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Модель", result["model"])
        metric2.metric("Окон анализа", result["fragments_count"])
        metric3.metric("Символов охвачено", f"{result['characters_used']:,}")

        st.subheader("Оценки авторов")
        st.pyplot(ranking_figure(ranking, result["score_type"]), use_container_width=True)

        is_softmax = result["score_type"] == "softmax"
        ranking_rows = []
        for place, item in enumerate(ranking, start=1):
            score = float(item["score"])
            ranking_rows.append({
                "Место": place,
                "Автор": item["author"],
                "Оценка": f"{score * 100:.2f}%" if is_softmax else f"{score:.4f}",
            })
        st.dataframe(
            pd.DataFrame(ranking_rows),
            hide_index=True,
            use_container_width=True,
        )

        if result["feature_contributions"]:
            st.subheader("Символьные n-граммы")
            st.pyplot(
                contribution_figure(result["feature_contributions"]),
                use_container_width=True,
            )

        st.subheader("Результаты по фрагментам")
        fragment_rows = []
        for item in result["fragment_predictions"]:
            score = float(item["score"])
            fragment_rows.append({
                "Фрагмент": item["window"],
                "Позиции": item["range"],
                "Автор": item["author"],
                "Оценка": f"{score * 100:.2f}%" if is_softmax else f"{score:.4f}",
            })
        st.dataframe(
            pd.DataFrame(fragment_rows),
            hide_index=True,
            use_container_width=True,
        )

        if result["characters_ignored"] > 0:
            st.caption(f"Не вошло в анализ: {result['characters_ignored']:,} символов.")

    except FileNotFoundError as error:
        st.error(str(error))
    except (ValueError, KeyError, RuntimeError) as error:
        st.error(f"Не удалось выполнить анализ: {error}")
    except Exception as error:
        st.error(f"Ошибка при анализе: {error}")

