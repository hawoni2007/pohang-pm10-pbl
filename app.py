from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="포항 PM10과 비염 진료", layout="wide")

# 1. 분석 설정과 함수
REGION, YEAR = "시군구", "연도"
PM, PATIENTS = "PM10_연평균", "월평균_진료인원"
SOUTH, NORTH = "포항시 남구", "포항시 북구"
DISTRICTS = (SOUTH, NORTH)
LOW, HIGH = "중앙값 미만", "중앙값 이상"


def prepare_data(raw):
    # J30의 남녀 각각 18개 연령대만 사용한다.
    ages = {f"{age}-{age + 4}세" for age in range(0, 85, 5)} | {"85세 이상"}
    rows = raw.loc[
        raw["주상병코드"].eq("J30")
        & raw[REGION].isin(DISTRICTS)
        & raw["연령"].isin(ages)
        & raw["성별"].isin(["남자", "여자"])
    ].copy()
    rows["진료인원(명)"] = pd.to_numeric(rows["진료인원(명)"], errors="coerce")

    month_key = [REGION, YEAR, "진료월"]
    if rows.duplicated(month_key + ["연령", "성별"]).any():
        raise ValueError("같은 구·연월·연령·성별의 진료 행이 중복되었습니다.")

    # 진료 값 36개가 유효한 달만 합산하고, 12개월이 완전한 해만 평균을 낸다.
    monthly = (
        rows.groupby(month_key)["진료인원(명)"]
        .agg(월진료인원="sum", 유효셀="count")
        .reset_index()
    )
    annual = (
        monthly.loc[monthly["유효셀"].eq(36)]
        .groupby([REGION, YEAR])["월진료인원"]
        .agg(월평균_진료인원="mean", 유효월="count")
        .reset_index()
    )

    # 포항시 PM10 연평균을 남구와 북구에 공통 적용한다.
    env = raw[[YEAR, PM]].dropna().drop_duplicates()
    return (
        annual.loc[annual["유효월"].eq(12), [REGION, YEAR, PATIENTS]]
        .merge(env, on=YEAR, how="inner", validate="many_to_one")
        .sort_values([REGION, YEAR])
        .reset_index(drop=True)
    )


def filter_data(df, districts=None, start_year=None, end_year=None):
    # 지역에 None을 주면 전체, 빈 목록을 주면 선택한 구가 없는 상태다.
    mask = pd.Series(True, index=df.index)
    if districts is not None:
        mask &= df[REGION].isin(districts)
    if start_year is not None:
        mask &= df[YEAR].ge(start_year)
    if end_year is not None:
        mask &= df[YEAR].le(end_year)
    return df.loc[mask].copy()


def kpi(df):
    # PM10은 해마다 한 번만 센다. 자료가 없는 항목은 None으로 반환한다.
    pm_mean = df.drop_duplicates(YEAR)[PM].mean()
    district_means = df.groupby(REGION)[PATIENTS].mean()
    values = (pm_mean, district_means.get(SOUTH), district_means.get(NORTH))
    return tuple(float(value) if pd.notna(value) else None for value in values)


def empty_figure(title, message):
    # 그래프를 그릴 수 없는 조건에서는 안내 문구를 표시한다.
    fig = go.Figure()
    fig.update_layout(title=title, xaxis_visible=False, yaxis_visible=False)
    fig.add_annotation(
        x=0.5, y=0.5, xref="paper", yref="paper", text=message, showarrow=False
    )
    return fig


def chart_groups(df):
    title = "PM10 수준별 월평균 비염 진료 인원"
    if df.empty:
        return empty_figure(title, "선택한 조건에 데이터가 없습니다.")

    # 선택 기간의 연평균 PM10 중앙값을 기준으로 두 그룹을 나눈다.
    threshold = df.drop_duplicates(YEAR)[PM].median()
    labeled = df.assign(
        PM10_그룹=df[PM].ge(threshold).map({False: LOW, True: HIGH})
    )
    if labeled["PM10_그룹"].nunique() < 2:
        return empty_figure(title, "두 PM10 그룹을 비교할 수 있는 기간을 선택하세요.")

    summary = (
        labeled.groupby([REGION, "PM10_그룹"])[PATIENTS]
        .agg(진료인원_평균="mean", 연도수="size")
        .reset_index()
    )
    return px.bar(
        summary, x=REGION, y="진료인원_평균", color="PM10_그룹",
        barmode="group", hover_data=["연도수"],
        category_orders={"PM10_그룹": [LOW, HIGH]},
        title=f"{title} · 선택 기간 중앙값 {threshold:.2f} µg/m³",
        labels={"진료인원_평균": "월평균 진료 인원(명)", "PM10_그룹": "PM10 그룹"},
    )


def chart_scatter(df):
    title = "연평균 PM10과 월평균 비염 진료 인원"
    if df.empty:
        return empty_figure(title, "선택한 조건에 데이터가 없습니다.")

    # 점 하나는 한 구의 한 해를 나타낸다.
    return px.scatter(
        df, x=PM, y=PATIENTS, color=REGION, hover_data=[YEAR], title=title,
        labels={PM: "PM10 연평균(µg/m³)", PATIENTS: "월평균 진료 인원(명)"},
    )


# 2. 데이터 읽기와 제목
@st.cache_data
def load_data(path):
    raw = pd.read_csv(path, encoding="utf-8-sig")
    return prepare_data(raw)


st.title("포항시의 연평균 PM10과 남구·북구의 비염(J30) 진료 인원은 어떤 관계가 있을까?")
st.caption("2019~2023년 포항시 남구·북구 · 구별 연도 단위 비교")

try:
    data = load_data(Path(__file__).resolve().parent / "merged.csv")
except FileNotFoundError:
    st.warning("app.py와 같은 폴더에 merged.csv를 넣어 주세요.")
    st.stop()

# 3. 사이드바 필터
with st.sidebar:
    st.header("분석 조건")
    districts = st.multiselect("지역", DISTRICTS, default=list(DISTRICTS))
    start, end = st.slider("연도 범위", 2019, 2023, (2019, 2023))

filtered = filter_data(data, districts, start, end)
if filtered.empty:
    st.warning("선택한 지역과 연도에 데이터가 없습니다.")
    st.stop()

# 4. 핵심 지표 3개
pm_mean, south_mean, north_mean = kpi(filtered)
columns = st.columns(3)
metrics = [
    ("포항 PM10 평균", pm_mean, "µg/m³"),
    ("남구 월평균 비염 진료 인원", south_mean, "명"),
    ("북구 월평균 비염 진료 인원", north_mean, "명"),
]
for column, (label, value, unit) in zip(columns, metrics):
    column.metric(label, f"{value:,.2f} {unit}" if value is not None else "자료 없음")

# 5. 근거 차트 2개
st.plotly_chart(chart_groups(filtered), width="stretch", key="groups")
st.plotly_chart(chart_scatter(filtered), width="stretch", key="scatter")

# 6. 필터가 적용된 데이터 표
with st.expander("데이터 보기"):
    st.dataframe(
        filtered.rename(
            columns={PM: "PM10 연평균(µg/m³)", PATIENTS: "월평균 진료 인원(명)"}
        ).round(2),
        hide_index=True,
        width="stretch",
    )
