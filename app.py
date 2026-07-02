import os

import pandas as pd
import streamlit as st
import plotly.express as px


RESULTS_DIR = "results"

CLEAN_METRICS_PATH = f"{RESULTS_DIR}/clean_metrics.csv"
ROBUSTNESS_METRICS_PATH = f"{RESULTS_DIR}/robustness_metrics.csv"
FORECAST_PLOT_PATH = f"{RESULTS_DIR}/forecast_comparison.png"


st.set_page_config(
    page_title="Прогнозирование временных рядов: точность и устойчивость",
    page_icon="📈",
    layout="wide",
)


MODEL_DESCRIPTIONS = {
    "Naive": "модель, которая считает, что следующее значение будет таким же, как предыдущее",
    "CatBoost": "ML-подход, который использует лаги, скользящие средние и календарные признаки",
    "LSTM": "нейросетевая модель, которая анализирует последовательность прошлых значений",
}


SCENARIO_NAMES = {
    "clean": "Чистые данные",
    "noise": "Шум",
    "missing": "Пропуски",
    "spikes": "Выбросы",
}


SCENARIO_DESCRIPTIONS = {
    "clean": "Тестовый набор без искажений.",
    "noise": "К тестовым данным добавлен небольшой случайный шум.",
    "missing": "Часть значений удалена, а затем восстановлена интерполяцией.",
    "spikes": "В тестовый ряд добавлены резкие искусственные скачки.",
}


def check_results_exist():
    required_files = [
        CLEAN_METRICS_PATH,
        ROBUSTNESS_METRICS_PATH,
    ]
    return all(os.path.exists(path) for path in required_files)


def load_results():
    clean_metrics = pd.read_csv(CLEAN_METRICS_PATH)
    robustness_metrics = pd.read_csv(ROBUSTNESS_METRICS_PATH)

    return clean_metrics, robustness_metrics


def prepare_clean_table(df):
    result = df.copy()
    result["Описание модели"] = result["model"].map(MODEL_DESCRIPTIONS)

    result = result.rename(
        columns={
            "model": "Модель",
            "MAE": "MAE",
            "RMSE": "RMSE",
        }
    )

    return result[["Модель", "Описание модели", "MAE", "RMSE"]]


def prepare_robustness_table(df):
    result = df.copy()

    result["Сценарий"] = result["scenario"].map(SCENARIO_NAMES)
    result["Описание сценария"] = result["scenario"].map(SCENARIO_DESCRIPTIONS)

    result = result.rename(
        columns={
            "model": "Модель",
            "MAE": "MAE",
            "RMSE": "RMSE",
            "MAE_drop_%": "Изменение MAE, %",
            "RMSE_drop_%": "Изменение RMSE, %",
        }
    )

    return result[
        [
            "Модель",
            "Сценарий",
            "Описание сценария",
            "MAE",
            "RMSE",
            "Изменение MAE, %",
            "Изменение RMSE, %",
        ]
    ]


def format_percent(value):
    if value > 0:
        return f"+{value:.2f}%"
    return f"{value:.2f}%"


def get_model_row(df, model_name):
    return df[df["model"] == model_name].iloc[0]


def get_relative_improvement(baseline_mae, model_mae):
    return (baseline_mae - model_mae) / baseline_mae * 100


def make_human_summary(clean_metrics, robustness_metrics):
    best_clean = clean_metrics.loc[clean_metrics["MAE"].idxmin()]
    naive = get_model_row(clean_metrics, "Naive")

    best_improvement = get_relative_improvement(
        baseline_mae=naive["MAE"],
        model_mae=best_clean["MAE"],
    )

    corrupted = robustness_metrics[robustness_metrics["scenario"] != "clean"].copy()

    spikes = corrupted[corrupted["scenario"] == "spikes"]
    most_robust_spikes = spikes.loc[spikes["MAE_drop_%"].idxmin()]
    most_sensitive_spikes = spikes.loc[spikes["MAE_drop_%"].idxmax()]

    return best_clean, best_improvement, most_robust_spikes, most_sensitive_spikes


if not check_results_exist():
    st.title("Временные ряды: точность и устойчивость моделей")
    st.warning("Пока не найдены результаты экспериментов.")

    st.markdown(
        """
Сначала нужно запустить финальный эксперимент. Он обучит модели, посчитает метрики и сохранит таблицы в папку `results`.
"""
    )

    st.code("python run_final_experiments.py", language="bash")
    st.stop()


clean_metrics, robustness_metrics = load_results()

best_clean, best_improvement, most_robust_spikes, most_sensitive_spikes = make_human_summary(
    clean_metrics,
    robustness_metrics,
)


st.title("Прогнозирование временных рядов: точность и устойчивость моделей")
st.caption("Сравнение моделей прогнозирования временных рядов и анализ их устойчивости")

st.markdown(
    """
В этом проекте я сравниваю три подхода к прогнозированию временного ряда энергопотребления.

Проект отвечает на два вопроса:

1. Какая модель точнее прогнозирует временной ряд на чистых данных?
2. Какая модель устойчивее, если тестовые данные становятся менее качественными?
"""
)

st.divider()

st.header("1. Какие модели сравниваются")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Naive baseline")
    st.markdown(
        """
Самая простая модель.  
Она предполагает, что следующее значение будет равно предыдущему.
"""
    )

with col2:
    st.subheader("CatBoost")
    st.markdown(
        """
ML-подход.  
Временной ряд превращается в таблицу признаков: прошлые значения, скользящие средние, час, день недели и месяц.
"""
    )

with col3:
    st.subheader("LSTM")
    st.markdown(
        """
Нейросетевая модель для последовательностей.  
Она получает окно из прошлых значений и учится предсказывать следующее значение.
"""
    )

st.divider()

st.header("2. Качество на чистых данных")

st.markdown(
    """
Сначала модели проверялись на обычном тестовом наборе без искажений.  
Здесь важны две метрики:

- **MAE** — средняя абсолютная ошибка. Чем меньше, тем лучше.
- **RMSE** — ошибка, которая сильнее штрафует большие промахи. Чем меньше, тем лучше.
"""
)

cols = st.columns(len(clean_metrics))

for col, (_, row) in zip(cols, clean_metrics.iterrows()):
    col.metric(
        label=row["model"],
        value=f"MAE {row['MAE']:.4f}",
        delta=f"RMSE {row['RMSE']:.4f}",
    )

st.success(
    f"На чистых данных лучшей моделью по MAE оказалась **{best_clean['model']}**. "
    f"Она улучшила качество относительно Naive baseline примерно на **{best_improvement:.1f}%**."
)

clean_table = prepare_clean_table(clean_metrics)

st.subheader("Таблица метрик на чистом тесте")
st.dataframe(clean_table, use_container_width=True, hide_index=True)

fig_mae = px.bar(
    clean_metrics,
    x="model",
    y="MAE",
    title="Сравнение моделей по MAE на чистых данных",
    text_auto=".4f",
    labels={
        "model": "Модель",
        "MAE": "MAE — средняя абсолютная ошибка",
    },
)

st.plotly_chart(fig_mae, use_container_width=True)

st.markdown(
    """
**График показывает:** чем ниже столбец, тем точнее модель.  
Если модель заметно ниже Naive baseline, значит она действительно извлекла полезную закономерность из временного ряда.
"""
)

fig_rmse = px.bar(
    clean_metrics,
    x="model",
    y="RMSE",
    title="Сравнение моделей по RMSE на чистых данных",
    text_auto=".4f",
    labels={
        "model": "Модель",
        "RMSE": "RMSE — ошибка с усиленным штрафом за большие промахи",
    },
)

st.plotly_chart(fig_rmse, use_container_width=True)

st.markdown(
    """
**График показывает:** RMSE особенно чувствительна к большим ошибкам.  
Если у модели RMSE выше, значит иногда она делает крупные промахи, несмотря на среднюю ошибку.
"""
)

if os.path.exists(FORECAST_PLOT_PATH):
    st.subheader("Пример прогноза на тестовом участке")
    st.image(FORECAST_PLOT_PATH, use_container_width=True)

    st.markdown(
        """
На этом графике показан небольшой фрагмент тестового ряда: настоящее значение и прогнозы трех моделей.  
"""
    )

st.divider()

st.header("3. Проверка устойчивости моделей")

st.markdown(
    """
После обучения модели **не переобучались**.  
CatBoost и LSTM были обучены только на чистых train/validation данных.

Затем я взяла тестовый набор и искусственно испортила только входные значения:

- добавила шум;
- удалила часть значений и восстановила их интерполяцией;
- добавила резкие выбросы.

Целевые значения при этом остались чистыми.  
Так можно проверить, насколько уже обученная модель чувствительна к проблемам во входных данных.
"""
)

robustness_table = prepare_robustness_table(robustness_metrics)

st.subheader("Таблица устойчивости")
st.dataframe(robustness_table, use_container_width=True, hide_index=True)

st.markdown(
    """
В таблице поле **«Изменение MAE, %»** показывает, насколько выросла или снизилась ошибка по сравнению с чистым тестом.

- положительное значение означает, что модель стала ошибаться сильнее;
- отрицательное значение означает, что ошибка стала меньше;
- значение около нуля означает, что модель почти не почувствовала искажение.
"""
)

corrupted = robustness_metrics[robustness_metrics["scenario"] != "clean"].copy()
corrupted["Сценарий"] = corrupted["scenario"].map(SCENARIO_NAMES)

fig_mae_drop = px.bar(
    corrupted,
    x="Сценарий",
    y="MAE_drop_%",
    color="model",
    barmode="group",
    title="Как изменилась MAE при искажении тестовых данных",
    text_auto=".2f",
    labels={
        "model": "Модель",
        "MAE_drop_%": "Изменение MAE, %",
        "Сценарий": "Сценарий искажения",
    },
)

st.plotly_chart(fig_mae_drop, use_container_width=True)

st.markdown(
    """
**График показывает:** чем ниже столбец, тем устойчивее модель в данном сценарии.  
Самый важный сценарий здесь — **выбросы**, потому что резкие скачки чаще всего сильнее всего портят прогноз.
"""
)

fig_rmse_drop = px.bar(
    corrupted,
    x="Сценарий",
    y="RMSE_drop_%",
    color="model",
    barmode="group",
    title="Как изменилась RMSE при искажении тестовых данных",
    text_auto=".2f",
    labels={
        "model": "Модель",
        "RMSE_drop_%": "Изменение RMSE, %",
        "Сценарий": "Сценарий искажения",
    },
)

st.plotly_chart(fig_rmse_drop, use_container_width=True)

st.markdown(
    """
**График показывает:** RMSE помогает увидеть, насколько модель чувствительна к крупным ошибкам.  
Если RMSE сильно выросла, значит искажение привело не просто к небольшому шуму в прогнозе, а к заметным промахам.
"""
)

st.divider()

st.header("4. Главные выводы")

st.markdown(
    f"""
1. **На чистых данных лучшей оказалась модель {best_clean['model']}**:  
   MAE = **{best_clean['MAE']:.4f}**, RMSE = **{best_clean['RMSE']:.4f}**.

2. По сравнению с Naive baseline лучшая модель снизила MAE примерно на **{best_improvement:.1f}%**.  

3. В сценарии с выбросами наиболее устойчивой по относительному изменению MAE оказалась модель **{most_robust_spikes['model']}**:  
   изменение MAE = **{format_percent(most_robust_spikes['MAE_drop_%'])}**.

4. Самой чувствительной к выбросам по MAE оказалась модель **{most_sensitive_spikes['model']}**:  
   изменение MAE = **{format_percent(most_sensitive_spikes['MAE_drop_%'])}**.

5. Модель может быть лучшей на чистых данных, но при этом сильнее реагировать на испорченные входные значения.
"""
)

st.divider()

