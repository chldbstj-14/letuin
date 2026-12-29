import hashlib
import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit import runtime

BASE = Path(__file__).resolve().parent
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
    sys.exit(cli.main())

sys.path.insert(0, str(BASE))
import project3 as core  # noqa: E402

TEAL, RED = "#167b80", "#d65131"
DEFAULT_MODE = {"Depo_THK": "통계 기준 (σ)", "Particle": "직접 입력"}
st.set_page_config(page_title="PECVD VM / FDC", layout="wide")


# ---------- 공통 ----------
def keep(widget, name, default, *args, **kwargs):
    """메뉴를 옮겨도 입력값이 유지되는 위젯."""
    store = st.session_state.setdefault("store", {})
    key = "w_" + name
    if key not in st.session_state:
        st.session_state[key] = store.get(name, default)
    value = widget(*args, key=key, **kwargs)
    store[name] = value
    return value


def saved(name, default):
    return st.session_state.setdefault("store", {}).get(name, default)


# 방금 바꾼 입력값을 화면 계산 전에 반영합니다.
for _key in list(st.session_state):
    if str(_key).startswith("w_"):
        st.session_state.setdefault("store", {})[_key[2:]] = st.session_state[_key]


def show(fig, height=300, zoom=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), dragmode="zoom" if zoom else False,
                      legend=dict(orientation="h", y=1.12, title=None))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": False})


def add_lines(fig, values, axis="x"):
    for v in values:
        if v is None:
            continue
        if axis == "x":
            fig.add_vline(x=v, line_dash="dash", line_color=RED)
        else:
            fig.add_hline(y=v, line_dash="dash", line_color=RED)
    return fig


def hist(values, limits, title):
    counts, edges = np.histogram(values, bins=55)
    fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges), marker_color=TEAL))
    fig.update_layout(xaxis_title=title, yaxis_title="Wafer 수")
    show(add_lines(fig, limits), 260)


def bar_h(frame, x, y, title=None):
    fig = px.bar(frame, x=x, y=y, orientation="h", color_discrete_sequence=[TEAL])
    fig.update_layout(xaxis_title=title or x, yaxis_title=None)
    fig.update_yaxes(categoryorder="total ascending")
    show(fig, max(260, 28 * len(frame) + 80))


def confusion(y, p):
    z = [[int(((y == i) & (p == j)).sum()) for j in (0, 1)] for i in (0, 1)]
    fig = px.imshow(z, x=["예측 정상", "예측 이상"], y=["실제 정상", "실제 이상"], text_auto=True,
                    color_continuous_scale="teal", aspect="auto")
    fig.update_layout(coloraxis_showscale=False)
    show(fig, 280, zoom=False)


def conclusions():
    """엔지니어링 결론: 어떤 조건에서 이상이 났고 무엇을 점검할지."""
    tables, covered = core.findings(df, labels)
    for col, (t, title) in zip(st.columns(2), core.TARGETS.items()):
        hit, total = covered[t]
        with col, st.container(border=True):
            st.markdown(f"**{title.split(' (')[0]}: 전체 {len(df):,}장 중 이상 {total:,}장 ({total / len(df):.1%})**")
            if total == 0 or tables[t].empty:
                st.write("뚜렷하게 연관된 조건이 없습니다.")
                continue
            st.write(f"이상 {total:,}장 중 {hit:,}장({hit / total:.0%})이 아래 조건에 해당합니다.")
            for i, row in enumerate(tables[t].head(3).itertuples(index=False), 1):
                st.markdown(f"{i}. **{row[0]}**: 이상 {row[2]}장  \n   점검: {row[5]}")
    return tables


def download(frame, name, label="CSV 저장"):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), name, "text/csv", key="dl_" + name)


# ---------- 데이터 ----------
st.sidebar.title("PECVD VM / FDC")
menu = st.sidebar.radio("메뉴", ["1. 종합 대시보드", "2. 데이터 EDA", "3. Spec 라벨링", "4. FDC 모델",
                               "5. VM 모델", "6. 원인 분석", "7. Wafer 판정"])
upload = st.sidebar.file_uploader("데이터 변경 (CSV)", type="csv")
if upload:
    st.session_state["data"] = (upload.name, upload.getvalue())
if "data" not in st.session_state:
    path = next((p for p in [BASE / "data" / "semi_process_data2.csv", BASE / "semi_process_data2.csv"]
                 if p.exists()), None)
    if path is None:
        st.info("data/semi_process_data2.csv 파일을 두거나 왼쪽에서 CSV를 올려 주세요.")
        st.stop()
    st.session_state["data"] = (path.name, path.read_bytes())
file_name, payload = st.session_state["data"]

prep = {"dropna": saved("dropna", True), "dedup": saved("dedup", True), "clip": saved("clip", True)}


@st.cache_data(show_spinner=False)
def load(payload, dropna, dedup, clip):
    raw = core.read_csv(payload)
    return raw, core.prepare(raw, dropna, dedup, clip)


try:
    raw, df = load(payload, **prep)
    train_idx, test_idx = core.split_lots(df)
except ValueError as e:
    st.error(str(e))
    st.stop()


def current_limits():
    limits = {}
    for t in core.TARGETS:
        if saved(t + "_mode", DEFAULT_MODE[t]) == "직접 입력":
            low = None if t == "Particle" else float(saved(t + "_low", 3800.0))
            high = float(saved(t + "_high", 4200.0 if t == "Depo_THK" else 200.0))
            limits[t] = (low, high)
        else:
            limits[t] = core.stat_limits(df, train_idx, t, saved(t + "_k", 3.0))
    return limits


limits = current_limits()
labels = {t: core.out_of_spec(df[t], limits[t]) for t in core.TARGETS}
bad = (labels["Depo_THK"] | labels["Particle"])
# 데이터나 판정 기준이 바뀌면 학습 결과를 구분합니다.
sig = hashlib.sha256(payload + repr(prep).encode()).hexdigest()[:12]
fdc_key = {t: f"{sig}|{t}|{limits[t]}" for t in core.TARGETS}
vm_key = {t: f"{sig}|{t}" for t in core.TARGETS}
FDC = st.session_state.setdefault("fdc", {})
VM = st.session_state.setdefault("vm", {})

st.sidebar.caption(f"{file_name}  \n{len(df):,} Wafer, {df['LOT'].nunique()} LOT  \n"
                   f"Train {len(train_idx):,} / Test {len(test_idx):,} (LOT 분할)")
st.title(menu[3:])


def target_radio(name):
    return keep(st.radio, name, "Depo_THK", "대상", list(core.TARGETS),
                format_func=core.TARGETS.get, horizontal=True)


def need(store, key, where):
    result = store.get(key)
    if result is None:
        st.info(f"'{where}' 메뉴에서 현재 데이터, 기준으로 모델을 먼저 학습해 주세요.")
    return result


# ---------- 1. 대시보드 ----------
if menu.startswith("1"):
    
    conclusions()
    st.caption("조건과 이상의 연관성입니다. 원인 확정에는 설비 이력 확인이나 검증 실험이 필요합니다. "
               "전체 표는 6번 메뉴의 '결과 요약'에 있습니다.")
    st.subheader("공정 현황")
    manual = saved("Depo_THK_mode", DEFAULT_MODE["Depo_THK"]) == "직접 입력"
    c = st.columns(5)
    c[0].metric("Wafer / LOT", f"{len(df):,} / {df['LOT'].nunique()}")
    c[1].metric("양품률", f"{1 - bad.mean():.2%}")
    c[2].metric("두께 이상률", f"{labels['Depo_THK'].mean():.2%}")
    c[3].metric("Particle 이상률", f"{labels['Particle'].mean():.2%}")
    c[4].metric("두께 Cpk", f"{core.capability(df, 'Depo_THK', *limits['Depo_THK'])['Cpk']:.2f}" if manual else "-")
    if not manual:
        st.caption("두께가 통계 기준(σ)이면 데이터에서 만든 한계라 Cpk를 표시하지 않습니다.")

    lots = df.groupby("LOT", sort=False)
    order = (lots["TKIN time"].first().sort_values().index if "TKIN time" in df else list(lots.groups))
    for t, title in core.TARGETS.items():
        low, high = limits[t]
        how = "직접 입력" if saved(t + "_mode", DEFAULT_MODE[t]) == "직접 입력" else f"Train {saved(t + '_k', 3.0):g}σ"
        st.caption(f"{title} 판정 기준: " + " ~ ".join(f"{v:,.0f}" for v in limits[t] if v is not None)
                   + (" 이하" if low is None else "") + f" ({how})")
    for t, title in core.TARGETS.items():
        frame = lots[t].mean().reindex(order).rename("v").reset_index()
        frame["n"] = np.arange(1, len(frame) + 1)
        fig = px.line(frame, x="n", y="v", markers=True, hover_data=["LOT"], color_discrete_sequence=[TEAL])
        fig.update_layout(xaxis_title="LOT 투입 순서", yaxis_title=None)
        st.markdown(f"**LOT별 평균 {title}**")
        show(add_lines(fig, limits[t], "y"), 260)

    rate = pd.DataFrame({"Chamber": df["Chamber"], "두께": labels["Depo_THK"] * 100,
                         "Particle": labels["Particle"] * 100})
    rate = rate.groupby("Chamber").mean().reset_index().melt("Chamber", var_name="항목", value_name="이상률 (%)")
    st.markdown("**Chamber별 이상률 (%)**")
    fig = px.bar(rate, x="Chamber", y="이상률 (%)", color="항목", barmode="group",
                 color_discrete_sequence=[TEAL, RED])
    show(fig)
    st.markdown("**Chamber를 비교할 때 함께 볼 것 (두께)**")
    st.dataframe(core.chamber_summary(df, labels["Depo_THK"]).round(1), hide_index=True, width="stretch")
    st.caption("변경 Recipe 비중이 높은 Chamber는 이상률이 높게 보일 수 있습니다. 설비 차이는 기준 Recipe끼리 비교하세요.")

# ---------- 2. 데이터, EDA ----------
elif menu.startswith("2"):
    tab1, tab2, tab3, tab4 = st.tabs(["전처리", "분포", "상관관계", "재현성"])
    with tab1:
        c = st.columns(3)
        keep(c[0].checkbox, "dropna", True, "결측 행 제거")
        keep(c[1].checkbox, "dedup", True, "중복 행 제거")
        keep(c[2].checkbox, "clip", True, "Particle 음수 증가량을 0으로")
        n_na = int(raw[core.REQUIRED].isna().any(axis=1).sum())
        n_dup = int(raw.duplicated().sum())
        before = raw.drop_duplicates() if prep["dedup"] else raw
        if prep["dropna"]:
            before = before.dropna(subset=core.REQUIRED)
        before = before.reset_index(drop=True)
        clipped = ((before["POST PC"] - before["PRE PC"]) < 0) & prep["clip"]
        constant = [c for c in raw if raw[c].nunique(dropna=False) == 1]
        
        m = st.columns(4)
        m[0].metric("결측 행", n_na)
        m[1].metric("중복 행", n_dup)
        m[2].metric("0으로 바꾼 Particle", int(clipped.sum()))
        m[3].metric("추가한 열", "2개")
        if n_na == 0 and n_dup == 0:
            st.info("이 데이터에는 결측 행과 중복 행이 없어 행 수가 그대로입니다. "
                    "바뀌는 것은 값(음수 Particle 증가량)과 새로 만든 열입니다.")
        if constant:
            st.caption("값이 하나뿐이라 입력 변수에서 제외: " + ", ".join(constant))
        only = st.checkbox("0으로 바꾼 행만 보기")
        cols = [c for c in ["LOT", "WF", "PRE PC", "POST PC", "Particle", "PRE THK AVG", "POST THK AVG",
                            "Depo_THK"] if c in df]
        sample = df.loc[clipped.to_numpy() if only else np.ones(len(df), bool), cols].head(200)

        def paint(data):
            style = pd.DataFrame("", index=data.index, columns=data.columns)
            style[["Particle", "Depo_THK"]] = "background-color: #dbeafe"
            style.loc[clipped.loc[data.index].to_numpy(), "Particle"] = "background-color: #ffd8a8"
            return style

        st.markdown("🟦 새로 계산한 열 　 🟧 음수를 0으로 바꾼 값")
        st.dataframe(sample.style.apply(paint, axis=None).format(precision=1), hide_index=True, width="stretch")
        st.caption("POST THK/PC는 계산 확인용으로 보여 주며 모델 입력에는 쓰지 않습니다.")
        download(df, "preprocessed.csv")
    with tab2:
        st.caption("목적: 모델을 만들기 전에 Chamber, Precursor, Recipe에 따라 값이 어떻게 다른지, "
                   "튀는 값이 어디에 있는지 확인합니다.")
        view = df.assign(Recipe=np.where(core.standard_recipe(df)[0], "기준", "Split"))
        c = st.columns(3)
        var = c[0].selectbox("변수", ["Depo_THK", "Particle", "EDGE CENTER"] + core.NUM)
        by = c[1].selectbox("구분", ["Chamber", "Precursor", "Recipe"])
        recipe = c[2].selectbox("Recipe 필터", ["전체", "기준", "Split"])
        if recipe != "전체":
            view = view[view["Recipe"] == recipe]
        show(px.box(view, x=by, y=var, color=by).update_layout(showlegend=False), 340)
        hist(view[var], [], var)
        st.dataframe(view.groupby(by)[var].describe().round(2), width="stretch")
        st.caption("Chamber A, B는 SiH4, C, D는 TEOS만 사용하면 두 영향을 분리할 수 없습니다. 기준 Recipe는 Precursor별로 가장 많이 쓴 설정값입니다.")
    with tab3:
        corr = df[core.NUM + list(core.TARGETS)].corr()[list(core.TARGETS)].drop(index=list(core.TARGETS))
        long = corr.reset_index(names="인자").melt("인자", var_name="대상", value_name="r")
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        show(fig, 460)
    with tab4:
        st.caption("재현성: 같은 Recipe로 했을 때 Wafer, LOT, Chamber가 달라도 결과가 같은지 확인합니다.")
        std = df[core.standard_recipe(df)[0]]
        t = st.radio("대상", list(core.TARGETS), format_func=core.TARGETS.get, horizontal=True, key="rep_t")
        clean = st.checkbox("이상 Wafer 제외 (평상시 산포 보기)", True)
        if clean:
            std = std[labels[t].loc[std.index] == 0]
        rows = []
        for (pre, ch), g in std.groupby(["Precursor", "Chamber"]):
            within = g.groupby("LOT")[t].std().median()
            rows.append({"Precursor": pre, "Chamber": ch, "Wafer": len(g), "평균": g[t].mean(),
                         "전체 σ": g[t].std(), "LOT 내 σ (중앙값)": within,
                         "LOT 평균 간 σ": g.groupby("LOT")[t].mean().std(), "CV (%)": g[t].std() / g[t].mean() * 100})
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")
        show(px.box(std, x="Chamber", y=t, color="Precursor"), 320)
        st.caption("같은 Precursor의 Chamber 평균 차이가 작으면 Chamber 간 재현성이 좋은 것입니다. "
                   "같은 Wafer를 반복 계측한 자료가 없어 계측기 재현성(Gauge R&R)은 확인할 수 없습니다.")

# ---------- 3. Spec, 라벨링 ----------
elif menu.startswith("3"):
    tab1, tab2, tab3 = st.tabs(["판정 기준", "정상/이상 Wafer", "Cp / Cpk"])
    with tab1:
        st.caption("여기서 정한 기준을 사이트 전체가 사용합니다. 통계 기준은 Train LOT에서만 계산합니다.")
        for t, title in core.TARGETS.items():
            st.subheader(title)
            mode = keep(st.radio, t + "_mode", DEFAULT_MODE[t], "방식", ["통계 기준 (σ)", "직접 입력"],
                        horizontal=True, label_visibility="collapsed")
            if mode == "직접 입력":
                c = st.columns(2)
                if t == "Depo_THK":
                    keep(c[0].number_input, t + "_low", 3800.0, "LSL")
                keep(c[1].number_input, t + "_high", 4200.0 if t == "Depo_THK" else 200.0, "USL")
            else:
                keep(st.slider, t + "_k", 3.0, "σ 배수", 1.0, 5.0, step=0.1)
            now = current_limits()
            low, high = now[t]
            if low is not None and low >= high:
                st.error("LSL은 USL보다 작아야 합니다.")
            n = core.out_of_spec(df[t], now[t])
            st.write(" ~ ".join(f"{v:,.1f}" for v in now[t] if v is not None)
                     + (" 이하" if low is None else "") + f" / 이상 {n.sum():,}장 ({n.mean():.2%})")
            hist(df[t], now[t], title)
            if t == "Particle" and df[t].max() >= 326 and not df[t].between(193, 326, inclusive="neither").any():
                st.caption("Particle 증가량은 193과 326 사이에 Wafer가 없습니다. 이 사이의 USL은 같은 결과를 주며, "
                           "기본값 200은 이 분포의 끊어진 지점입니다.")
    with tab2:
        pick = st.radio("표시", ["두께 이상", "Particle 이상", "종합 이상", "정상"], horizontal=True)
        mask = {"두께 이상": labels["Depo_THK"], "Particle 이상": labels["Particle"],
                "종합 이상": bad, "정상": 1 - bad}[pick].astype(bool)
        cols = [c for c in ["LOT", "WF", "Chamber", "Precursor", "Depo_THK", "Particle"] if c in df]
        st.write(f"{mask.sum():,}장")
        st.dataframe(df.loc[mask, cols], hide_index=True, width="stretch")
        download(df.loc[mask, cols], "labeled_wafers.csv")
    with tab3:
        st.caption("feature별 LSL, USL을 입력하면 계산합니다. 한쪽 규격만 있으면 한쪽만 입력하세요. "
                   "Recipe나 Chamber가 섞이면 값이 낮게 나올 수 있습니다.")
        stored = saved("spec_table", None)
        if stored is None:
            stored = pd.DataFrame({"항목": core.NUM, "LSL": np.nan, "USL": np.nan}).astype(
                {"LSL": float, "USL": float})
        if "spec_base" not in st.session_state or "spec_editor" not in st.session_state:
            st.session_state["spec_base"] = stored
        edited = st.data_editor(st.session_state["spec_base"], key="spec_editor", disabled=["항목"],
                                hide_index=True, width="stretch", height=500)
        st.session_state["store"]["spec_table"] = edited
        rows = []
        for t in core.TARGETS:
            if saved(t + "_mode", DEFAULT_MODE[t]) == "직접 입력":
                rows.append(core.capability(df, t, *limits[t]))
        for name, low, high in edited.itertuples(index=False):
            low, high = None if pd.isna(low) else low, None if pd.isna(high) else high
            if low is not None and high is not None and low >= high:
                st.error(f"{name}: LSL은 USL보다 작아야 합니다.")
            elif low is not None or high is not None:
                rows.append(core.capability(df, name, low, high))
        if rows:
            result = pd.DataFrame(rows).sort_values("Cpk")
            bar_h(result.dropna(subset=["Cpk"]), "Cpk", "항목")
            st.dataframe(result.round(3), hide_index=True, width="stretch")
            download(result, "capability.csv")
        else:
            st.info("규격을 입력한 항목이 없습니다.")

# ---------- 4. FDC ----------
elif menu.startswith("4"):
    t = target_radio("fdc_t")
    c = st.columns(2)
    balance = keep(c[0].checkbox, "balance", False, "1:1 Under Sampling (끄면 Class Weight)")
    tune = keep(c[1].checkbox, "tune", False, "하이퍼파라미터 튜닝")
    if st.button("모델 학습", type="primary"):
        try:
            with st.spinner("LOT 단위 5-Fold 교차검증 중..."):
                result = core.train_fdc(df, labels[t], balance, tune)
            result["mode"] = ("1:1" if balance else "Class Weight") + (" + 튜닝" if tune else "")
            FDC[fdc_key[t]] = result
            st.session_state.setdefault("runs", []).append(
                {"대상": core.TARGETS[t], "방식": result["mode"], "판정 기준": str(limits[t]),
                 **result["table"].iloc[0][["모델", "CV F1", "Test F1", "Test Recall", "Test Precision"]]})
        except ValueError as e:
            st.error(str(e))
    r = need(FDC, fdc_key[t], "4. FDC 모델")
    if r:
        st.success(f"CV F1 기준 선정: {r['best']} ({r['mode']}), Train 이상 {r['y_train'].sum()}장 / "
                   f"Test 이상 {r['y_test'].sum()}장")
        if r["y_test"].sum() < 10:
            st.warning("Test 이상 Wafer가 10장 미만이라 Test 점수가 불안정합니다.")
        st.markdown("**모델 비교와 과적합 진단**")
        st.dataframe(r["table"].round(3), hide_index=True, width="stretch")
        long = r["table"].melt("모델", ["Train F1", "CV F1", "Test F1"], "구분", "F1")
        show(px.bar(long, x="모델", y="F1", color="구분", barmode="group"))
        name = st.selectbox("혼동행렬 모델", list(r["models"]), index=list(r["models"]).index(r["best"]))
        confusion(r["y_test"], (r["models"][name]["prob"] >= 0.5).astype(int))
        buffer = io.BytesIO()
        joblib.dump({"pipeline": r["models"][name]["pipe"], "columns": r["columns"],
                     "limits": limits[t]}, buffer)
        st.download_button("선택 모델 PKL 저장", buffer.getvalue(), f"FDC_{t}_{name}.pkl")
    if st.session_state.get("runs"):
        with st.expander("학습 이력 비교"):
            st.dataframe(pd.DataFrame(st.session_state["runs"]).round(3), hide_index=True, width="stretch")

# ---------- 5. VM ----------
elif menu.startswith("5"):
    t = target_radio("vm_t")
    if st.button("회귀 모델 학습", type="primary"):
        with st.spinner("LOT 단위 5-Fold 교차검증 중..."):
            VM[vm_key[t]] = core.train_vm(df, t)
    r = need(VM, vm_key[t], "5. VM 모델")
    if r:
        st.success(f"CV R² 기준 선정: {r['best']}")
        st.dataframe(r["table"].round(3), hide_index=True, width="stretch")
        name = st.selectbox("그래프 모델", list(r["models"]), index=list(r["models"]).index(r["best"]))
        y, p = r["y_test"], r["models"][name]["pred"]
        tol = keep(st.number_input, t + "_tol", 40.0 if t == "Depo_THK" else 20.0, "허용 오차 (±)", 1.0)
        ok = np.abs(y - p) <= tol
        st.metric("허용 오차 충족률 (Test)", f"{ok.mean():.1%}", f"초과 {(~ok).sum()}장", delta_color="off")
        frame = pd.DataFrame({"실측": y, "예측": p, "잔차": y - p, "판정": np.where(ok, "허용", "초과")})
        left, right = st.columns(2)
        with left:
            st.markdown("**실측 vs 예측**")
            fig = px.scatter(frame, x="실측", y="예측", color="판정", opacity=0.6,
                             color_discrete_map={"허용": TEAL, "초과": RED})
            ends = [min(y.min(), p.min()), max(y.max(), p.max())]
            fig.add_trace(go.Scatter(x=ends, y=ends, mode="lines", line_color="gray", showlegend=False))
            show(fig, 340)
        with right:
            st.markdown("**잔차 분포 (실측 − 예측)**")
            hist(frame["잔차"], [-tol, tol], "잔차")
        buffer = io.BytesIO()
        joblib.dump({"pipeline": r["models"][name]["pipe"], "columns": r["columns"]}, buffer)
        st.download_button("선택 모델 PKL 저장", buffer.getvalue(), f"VM_{t}_{name}.pkl")

# ---------- 6. 원인 분석 ----------
elif menu.startswith("6"):
    t = target_radio("cause_t")
    tab4, tab1, tab2, tab3 = st.tabs(["결과 요약", "영향 인자", "오차 큰 Wafer", "LOT 비교"])
    with tab1:
        kind = st.radio("모델", ["VM 회귀", "FDC 분류"], horizontal=True)
        r = need(VM, vm_key[t], "5. VM 모델") if kind == "VM 회귀" else need(FDC, fdc_key[t], "4. FDC 모델")
        if r:
            scoring = "mae" if kind == "VM 회귀" else "f1"
            cache = st.session_state.setdefault("imp", {})
            key = (vm_key[t] if scoring == "mae" else fdc_key[t], r["best"], r.get("mode"))
            if key not in cache:
                with st.spinner("변수를 섞어 가며 계산 중..."):
                    cache[key] = core.importance(df, r, r["best"], r["y_test"], scoring)
            bar_h(cache[key].head(10), "중요도", "인자", "MAE 증가량" if scoring == "mae" else "F1 감소량")
            st.caption(f"{r['best']}, Test LOT permutation importance. 영향의 크기이며 인과관계를 증명하지 않습니다.")
    with tab2:
        r = need(VM, vm_key[t], "5. VM 모델")
        if r:
            idx = r["test_idx"]
            res = df.iloc[idx][["LOT", "WF", "Chamber", "Precursor"]].copy()
            res["실측"], res["예측"] = r["y_test"], r["models"][r["best"]]["pred"]
            res["잔차"] = res["실측"] - res["예측"]
            k = st.slider("잔차 기준 (σ)", 1.0, 4.0, 1.5, 0.5)
            res = res[(res["잔차"] - res["잔차"].mean()).abs() > k * res["잔차"].std()]
            st.write(f"{len(res)}장 (실제 계측 후에 확인할 수 있는 항목)")
            st.dataframe(res.sort_values("잔차", key=abs, ascending=False).round(1), hide_index=True, width="stretch")
    with tab3:
        count = labels[t].groupby(df["LOT"]).sum().sort_values(ascending=False)
        lot = st.selectbox("LOT (이상 Wafer가 많은 순)", count.index,
                           format_func=lambda x: f"{x}, 이상 {count[x]}장")
        comp = pd.DataFrame({"선택 LOT 평균": df.loc[df["LOT"] == lot, core.NUM].mean(),
                             "정상 Wafer 평균": df.loc[labels[t] == 0, core.NUM].mean(),
                             "정상 Wafer σ": df.loc[labels[t] == 0, core.NUM].std()})
        comp["차이 (σ)"] = (comp["선택 LOT 평균"] - comp["정상 Wafer 평균"]) / comp["정상 Wafer σ"].replace(0, np.nan)
        st.dataframe(comp.sort_values("차이 (σ)", key=abs, ascending=False).round(2), width="stretch")
    with tab4:
        tables, covered = core.findings(df, labels)
        count = labels[t].groupby(df["LOT"]).sum().sort_values(ascending=False)
        by_ch = labels[t].groupby(df["Chamber"]).mean().sort_values(ascending=False)
        hit, total = covered[t]
        st.markdown(f"- 이상 Wafer **{total}장** 중 **{hit}장**이 아래 조건에 해당합니다.\n"
                    f"- 이상률이 가장 높은 Chamber: **{by_ch.index[0]}** ({by_ch.iloc[0]:.1%}), "
                    f"가장 낮은 Chamber: {by_ch.index[-1]} ({by_ch.iloc[-1]:.1%})\n"
                    f"- 이상 Wafer의 {count.head(10).sum() / max(total, 1):.0%}가 상위 10개 LOT에 있습니다.")
        st.dataframe(tables[t].round(1), hide_index=True, width="stretch")
        st.dataframe(core.chamber_summary(df, labels[t]).round(1), hide_index=True, width="stretch")
        st.caption("조건끼리 겹칠 수 있어 비율의 합은 100%를 넘을 수 있습니다. 연관성이며 원인 확정은 아닙니다.")
        download(tables[t].round(2), f"summary_{t}.csv")

# ---------- 7. 판정 ----------
else:
    missing = [core.TARGETS[t] for t in core.TARGETS if fdc_key[t] not in FDC]
    if missing:
        st.info("'4. FDC 모델'에서 먼저 학습해 주세요: " + ", ".join(missing))
        st.stop()
    st.caption("임계값은 교차검증(CV) 결과를 보고 정합니다. Test 결과로 고르지 않습니다.")
    th, cols = {}, st.columns(2)
    for col, t in zip(cols, core.TARGETS):
        r = FDC[fdc_key[t]]
        with col:
            th[t] = keep(st.slider, t + "_th", 0.5, core.TARGETS[t] + " 인터락 임계값", 0.05, 0.95, step=0.05)
            p, y = r["models"][r["best"]]["oof"] >= th[t], r["y_train"]
            tp = (p & (y == 1)).sum()
            st.caption(f"{r['best']}, CV Recall {tp / max(y.sum(), 1):.2f} / Precision {tp / max(p.sum(), 1):.2f}")

    def judge(frame):
        out = frame[[c for c in ["LOT", "WF", "Chamber", "Precursor"] if c in frame]].copy()
        stop = np.zeros(len(frame), bool)
        for t in core.TARGETS:
            r = FDC[fdc_key[t]]
            prob = r["models"][r["best"]]["pipe"].predict_proba(core.make_X(frame, r["columns"]))[:, 1]
            out[t + " 이상확률"] = prob.round(3)
            stop |= prob >= th[t]
            if vm_key[t] in VM:
                v = VM[vm_key[t]]
                pred = v["models"][v["best"]]["pipe"].predict(core.make_X(frame, v["columns"]))
                out[t + " 예측값"] = pred.round(1)
        out["판정"] = np.where(stop, "INTERLOCK", "통과")
        return out

    tab1, tab2, tab3 = st.tabs(["Test LOT 인터락 목록", "신규 데이터(CSV)", "조건 바꿔보기"])
    with tab1:
        test = df.iloc[test_idx]
        out = judge(test)
        actual = bad.iloc[test_idx].to_numpy()
        stop = (out["판정"] == "INTERLOCK").to_numpy()
        c = st.columns(3)
        c[0].metric("인터락", f"{stop.sum()}장")
        c[1].metric("놓친 이상", f"{((actual == 1) & ~stop).sum()}장")
        c[2].metric("과검출", f"{((actual == 0) & stop).sum()}장")
        out["실제"] = np.where(actual == 1, "이상", "정상")
        st.dataframe(out[stop], hide_index=True, width="stretch")
        download(out[stop], "interlock.csv")
    with tab2:
        download(pd.DataFrame(columns=["LOT", "WF"] + core.NUM + core.CAT), "input_template.csv", "입력 양식 받기")
        new = st.file_uploader("신규 Wafer CSV", type="csv", key="new")
        if new:
            try:
                frame = core.read_csv(new.getvalue())
                lack = [c for c in core.NUM + core.CAT if c not in frame]
                if lack or frame[core.NUM + core.CAT].isna().any().any():
                    raise ValueError("필수 열 누락 또는 결측치: " + ", ".join(lack))
                unknown = [c for c in core.CAT if not frame[c].isin(df[c].unique()).all()]
                if unknown:
                    raise ValueError("학습에 없는 값이 있습니다: " + ", ".join(unknown))
                out = judge(frame)
                st.dataframe(out, hide_index=True, width="stretch")
                download(out, "predictions.csv")
            except (ValueError, TypeError) as e:
                st.error(str(e))
    with tab3:
        test = df.iloc[test_idx]
        c = st.columns(2)
        lot = c[0].selectbox("LOT", test["LOT"].unique())
        wf = c[1].selectbox("WF", test.loc[test["LOT"] == lot, "WF"])
        row = test[(test["LOT"] == lot) & (test["WF"] == wf)].iloc[[0]]
        st.write(f"Chamber **{row['Chamber'].iloc[0]}** / Precursor **{row['Precursor'].iloc[0]}**")
        sim = row.copy()
        cols = st.columns(3)
        for i, f in enumerate(core.NUM):
            sim[f] = cols[i % 3].number_input(f, value=float(row[f].iloc[0]), key=f"sim_{lot}_{wf}_{f}")
        out = judge(sim)
        st.dataframe(out, hide_index=True, width="stretch")
        if out["판정"].iloc[0] == "INTERLOCK":
            st.error("INTERLOCK: 후속 공정 전 계측, 점검이 필요합니다.")
        else:
            st.success("통과 (모델이 놓칠 수 있으므로 샘플 계측 병행)")
        if vm_key["Depo_THK"] not in VM:
            st.caption("두께 예측값도 보려면 5번 메뉴에서 회귀 모델을 학습하세요.")
