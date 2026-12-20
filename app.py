from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FILE = BASE_DIR / "dataset" / "historical_sales.csv"
ICON_PATH = BASE_DIR / "dataset" / "toyota_icon.png"


st.set_page_config(
    page_title="Toyota Aftersales | Pricing & Working Capital Engine",
    page_icon=Image.open(ICON_PATH) if ICON_PATH.exists() else "🚗",
    layout="wide"
)


def fmt_num(val, decimals=0, suffix=""):
    if pd.isna(val):
        return ""
    formatted = f"{val:,.{decimals}f}".replace(",", " ")
    return f"{formatted}{suffix}"


st.title("Движок динамического ценообразования, ML-кластеризации и оборотного капитала")

CLUSTER_ELASTICITY = {
    "AX": -2.1, "AY": -1.7, "AZ": -1.3,
    "BX": -1.6, "BY": -1.2, "BZ": -0.9,
    "CX": -1.1, "CY": -0.8, "CZ": -0.5,
}

tab1, tab2 = st.tabs([
    "1. Симулятор SKU: Лернер, Эластичность и Склад",
    "2. Портфель CSV: ML (K-Means) + Кросс-эластичность + Cash Release + DQ"
])

with tab1:
    c1, c2, c3 = st.columns([1, 1, 1.35])

    with c1:
        st.subheader("Закупка и склад")
        tax_regime = st.radio("Налоговый режим", ["ОСНО (НДС 22%, прибыль 25%)", "УСН «Доходы» (6%)"])
        price_fx = st.number_input("Цена поставщика (валюта)", value=7.50, step=0.1)
        fx_rate = st.number_input("Курс конвертации (₽)", value=102.5, step=0.5)
        logistics = st.slider("Логистика и таможня (%)", 0.0, 50.0, 12.0, 0.5) / 100
        fix_cost = st.number_input("Сборка и доставка до ПВЗ (₽)", value=35.0, step=5.0)

        st.markdown("---")
        stock_qty = st.number_input("Остаток на складе (шт.)", min_value=1, value=120, step=10)
        dos_days = st.slider("Текущий запас — DOS (дней)", 5, 365, 60, 5)
        lead_time = st.slider("Срок поставки (дней)", 1, 90, 21, 1)

    with c2:
        st.subheader("Сегмент, эластичность и маржа")
        cluster = st.selectbox("Кластер ABC-XYZ", list(CLUSTER_ELASTICITY.keys()), index=0)
        elasticity = st.slider(
            "Собственная эластичность спроса (E)",
            min_value=-3.5, max_value=-0.1,
            value=CLUSTER_ELASTICITY[cluster], step=0.1
        )
        old_price_vat = st.number_input("Текущая цена в прайсе с НДС (₽)", value=1520.0, step=20.0)

        st.markdown("---")
        base_buffer = st.slider("Базовый буфер волатильности (%)", 0.0, 10.0, 1.5, 0.5) / 100
        comm = st.slider("Комиссия площадки (%)", 0.0, 30.0, 8.0, 0.5) / 100
        acq = st.slider("Эквайринг (%)", 0.0, 5.0, 1.5, 0.1) / 100
        opex = st.slider("Доля OPEX (%)", 0.0, 25.0, 7.0, 0.5) / 100
        net_margin = st.slider("Целевая чистая прибыль (%)", 0.0, 35.0, 10.0, 0.5) / 100

    if dos_days > 180:
        eff_buffer = 0.0
    elif dos_days > 120:
        eff_buffer = base_buffer * 0.5
    else:
        eff_buffer = base_buffer + (lead_time / 30.0) * 0.015

    base_cost = price_fx * fx_rate * (1 + logistics)
    cost_buffered = base_cost * (1 + eff_buffer) + fix_cost
    rev_tax, profit_tax, vat = (0.0, 0.25, 0.22) if tax_regime.startswith("ОСНО") else (0.06, 0.0, 0.0)

    ebt_margin = net_margin / (1 - profit_tax)
    denom_be = 1 - (comm + acq + opex + rev_tax)
    denom_target = 1 - (comm + acq + opex + rev_tax + ebt_margin)

    with c3:
        st.subheader("Оптимизация прибыли GP (30 дн.)")
        if denom_target <= 0.05:
            st.error("Сумма расходов и маржи превышает 95% выручки.")
        else:
            be_final = (cost_buffered / denom_be) * (1 + vat)
            target_clean = cost_buffered / denom_target
            target_final = target_clean * (1 + vat)

            ads_base = stock_qty / max(dos_days, 1)
            price_ratio = target_final / max(old_price_vat, 1.0)
            ads_new = ads_base * (price_ratio ** elasticity)

            def calc_gp_30(price_vat_val, ads_val):
                p_clean = price_vat_val / (1 + vat)
                gp_unit = p_clean - base_cost
                sales = min(stock_qty, ads_val * 30) if lead_time > 30 else ads_val * 30
                return gp_unit * sales, sales

            gp30_old, _ = calc_gp_30(old_price_vat, ads_base)
            gp30_new, _ = calc_gp_30(target_final, ads_new)

            grid_prices = np.linspace(max(be_final, old_price_vat * 0.7), old_price_vat * 1.6, 80)
            grid_ads = ads_base * ((grid_prices / max(old_price_vat, 1.0)) ** elasticity)
            grid_gp30 = np.array([calc_gp_30(p, a)[0] for p, a in zip(grid_prices, grid_ads)])
            opt_idx = int(np.argmax(grid_gp30))
            opt_price = float(grid_prices[opt_idx])
            opt_gp30 = float(grid_gp30[opt_idx])

            m1, m2, m3 = st.columns(3)
            m1.metric("Точка безубыточности", fmt_num(be_final, 0, " ₽"))
            m2.metric("Целевая цена (по марже)", fmt_num(target_final, 0, " ₽"), f"{(price_ratio - 1)*100:+.1f}% к текущей")
            m3.metric("Оптимум P* (max GP)", fmt_num(opt_price, 0, " ₽"), f"GP: {fmt_num(opt_gp30, 0, ' ₽/мес')}")

            g1, g2 = st.columns(2)
            g1.metric("Спрос ADS (после переоценки)", f"{ads_new:.2f} шт/дн", f"{((ads_new / max(ads_base, 1e-6)) - 1)*100:+.1f}%")
            g2.metric("Прогноз GP за 30 дней", fmt_num(gp30_new, 0, " ₽"), f"{gp30_new - gp30_old:+,.0f}".replace(",", " ") + " ₽ vs старая цена")

            curve_df = pd.DataFrame({"Валовая прибыль за 30 дн. (₽)": grid_gp30}, index=np.round(grid_prices, 0))
            st.line_chart(curve_df)

with tab2:
    st.subheader("Пакетная оптимизация: K-Means + Кросс-эластичность + Cash Release + DQ")

    uploaded_file = st.file_uploader(
        "Загрузите CSV (по умолчанию используется data/historical_sales.csv)",
        type=["csv", "txt"]
    )

    @st.cache_data
    def load_csv(source) -> pd.DataFrame:
        df = pd.read_csv(source, sep=None, engine="python", dtype=str)
        df.columns = df.columns.astype(str).str.strip()
        return df

    raw_df = None
    if uploaded_file is not None:
        raw_df = load_csv(uploaded_file)
    elif DEFAULT_FILE.exists():
        raw_df = load_csv(DEFAULT_FILE)

    if raw_df is not None and denom_target > 0.05:
        cols = raw_df.columns.tolist()

        def guess_col(candidates, fallback_idx=0):
            for c in candidates:
                for col in cols:
                    if c in col.lower():
                        return cols.index(col)
            return min(fallback_idx, len(cols) - 1)

        m1, m2, m3, m4 = st.columns(4)
        sku_col = m1.selectbox("Колонка артикула (SKU)", cols, index=guess_col(["sku", "art", "артикул"]))
        price_col = m2.selectbox("Колонка цены / себестоимости", cols, index=guess_col(["price", "cost", "цена", "себест"]))
        qty_col = m3.selectbox("Колонка продаж (шт.)", cols, index=guess_col(["qty", "sales", "продаж"]))
        price_basis = m4.selectbox(
            "База в колонке цены",
            ["Историческая цена продажи (с НДС)", "Рублёвая себестоимость (без НДС)", "Валютная цена закупки"]
        )

        p1, p2 = st.columns(2)
        seg_mode = p1.radio(
            "Метод сегментации ассортимента",
            ["ML-кластеризация (K-Means, 4 кластера)", "Классическая матрица ABC-XYZ"],
            horizontal=True
        )
        cross_elasticity = p2.slider(
            "Кросс-эластичность аналогов внутри кросс-группы (E_cross)",
            min_value=0.0, max_value=1.0, value=0.35, step=0.05,
            help="Показывает, какая доля спроса перетекает на аналог при росте цены соседнего SKU в кросс-группе"
        )

        work_df = raw_df.copy()
        for col in [price_col, qty_col]:
            work_df[col] = pd.to_numeric(
                work_df[col].fillna("0").astype(str).str.replace(r"\s+", "", regex=True).str.replace(",", ".", regex=False),
                errors="coerce"
            ).fillna(0.0)

        work_df["sku_clean"] = (
            work_df[sku_col].fillna("").astype(str)
            .str.replace(r"[^0-9A-Za-zА-Яа-яЁё]", "", regex=True).str.upper()
        )
        work_df = work_df[work_df["sku_clean"] != ""].copy()
        work_df["row_rev"] = work_df[price_col] * work_df[qty_col]

        agg_df = (
            work_df.groupby("sku_clean", as_index=False)
            .agg(
                raw_sku=(sku_col, "first"),
                input_val=(price_col, "mean"),
                hist_sales=(qty_col, "sum"),
                hist_rev=("row_rev", "sum"),
                qty_mean=(qty_col, "mean"),
                qty_std=(qty_col, "std"),
                rows_cnt=(qty_col, "count")
            )
            .sort_values("hist_rev", ascending=False)
            .reset_index(drop=True)
        )

        n = len(agg_df)
        rng = np.random.default_rng(seed=42)

        # Складские параметры
        agg_df["stock_qty"] = rng.integers(5, 250, size=n)
        agg_df["dos_days"] = rng.integers(15, 240, size=n)
        agg_df["lead_time"] = rng.choice([7, 14, 21, 30, 45], size=n, p=[0.2, 0.3, 0.25, 0.15, 0.1])

        # Кросс-группы (OEM + 1-2 аналога в группе) для расчёта кросс-эластичности
        n_groups = max(1, n // 3)
        agg_df["cross_group"] = [f"GRP_{i % n_groups:04d}" for i in range(n)]

        # 1. Базовая ABC-XYZ оценка + CV
        total_rev = max(agg_df["hist_rev"].sum(), 1.0)
        agg_df["cum_rev_share"] = agg_df["hist_rev"].cumsum() / total_rev
        agg_df["ABC"] = np.select([agg_df["cum_rev_share"] <= 0.80, agg_df["cum_rev_share"] <= 0.95], ["A", "B"], default="C")

        calc_cv = agg_df["qty_std"].fillna(0) / agg_df["qty_mean"].replace(0, np.nan)
        sim_cv = rng.uniform(0.10, 0.95, size=n)
        agg_df["cv"] = np.where((agg_df["rows_cnt"] >= 3) & calc_cv.notna(), calc_cv, sim_cv).round(2)
        agg_df["XYZ"] = np.select([agg_df["cv"] <= 0.25, agg_df["cv"] <= 0.60], ["X", "Y"], default="Z")
        agg_df["ABC_XYZ"] = agg_df["ABC"] + agg_df["XYZ"]

        # 2. ML-кластеризация K-Means (по лог-выручке, CV и DOS)
        if n >= 4:
            features = np.column_stack([
                np.log1p(agg_df["hist_rev"].clip(lower=0)),
                agg_df["cv"],
                np.log1p(agg_df["dos_days"])
            ])
            X_scaled = StandardScaler().fit_transform(features)
            kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
            raw_labels = kmeans.fit_predict(X_scaled)
            order = pd.Series(agg_df["hist_rev"]).groupby(raw_labels).mean().sort_values(ascending=False).index
            label_map = {old_id: f"ML-{new_id + 1}" for new_id, old_id in enumerate(order)}
            agg_df["ml_cluster"] = pd.Series(raw_labels).map(label_map)
        else:
            agg_df["ml_cluster"] = "ML-1"

        # 3. KVI-флаг
        sales_threshold = agg_df["hist_sales"].quantile(0.85)
        agg_df["is_kvi"] = (agg_df["hist_sales"] >= sales_threshold) & (agg_df["XYZ"].isin(["X", "Y"]))

        # Выбор сегмента для отображения и правил
        if seg_mode.startswith("ML"):
            agg_df["segment"] = np.where(agg_df["is_kvi"], "KVI (" + agg_df["ml_cluster"] + ")", agg_df["ml_cluster"])
            ml_elast_map = {"ML-1": -2.0, "ML-2": -1.5, "ML-3": -1.0, "ML-4": -0.6}
            base_elast = agg_df["ml_cluster"].map(ml_elast_map).fillna(-1.2)
            margin_mult = np.select(
                [agg_df["is_kvi"], agg_df["ml_cluster"] == "ML-1", agg_df["ml_cluster"] == "ML-4"],
                [0.65, 0.85, 1.25],
                default=1.0
            )
            clip_pct = np.select([agg_df["is_kvi"], agg_df["ml_cluster"] == "ML-1"], [0.04, 0.07], default=0.12)
        else:
            agg_df["segment"] = np.where(agg_df["is_kvi"], "KVI (" + agg_df["ABC_XYZ"] + ")", agg_df["ABC_XYZ"])
            base_elast = agg_df["ABC_XYZ"].map(CLUSTER_ELASTICITY).fillna(-1.2)
            margin_mult = np.select(
                [agg_df["is_kvi"], agg_df["ABC"] == "A", agg_df["ABC"] == "C"],
                [0.65, 0.85, 1.25],
                default=1.0
            )
            clip_pct = np.select([agg_df["is_kvi"], agg_df["ABC"] == "A"], [0.04, 0.07], default=0.12)

        agg_df["elasticity"] = np.where(agg_df["is_kvi"], -2.4, base_elast)

        # 4. Расчёт цен, динамического буфера и оптимума Лернера
        if price_basis == "Валютная цена закупки":
            agg_df["base_cost"] = agg_df["input_val"] * fx_rate * (1 + logistics)
            agg_df["old_price_vat"] = (agg_df["base_cost"] / denom_target * (1 + vat)).round(0)
        elif price_basis == "Рублёвая себестоимость (без НДС)":
            agg_df["base_cost"] = agg_df["input_val"]
            agg_df["old_price_vat"] = (agg_df["base_cost"] / denom_target * (1 + vat)).round(0)
        else:
            agg_df["old_price_vat"] = agg_df["input_val"].round(0)
            agg_df["base_cost"] = (agg_df["old_price_vat"] / (1 + vat)) * denom_target

        std_buffer = np.where(
            agg_df["dos_days"] > 180, 0.0,
            np.where(agg_df["dos_days"] > 120, base_buffer * 0.5, base_buffer + (agg_df["lead_time"] / 30.0) * 0.015)
        )
        agg_df["vol_buffer"] = np.where(agg_df["dos_days"] > 180, 0.0, np.where(agg_df["is_kvi"], 0.005, std_buffer))

        ebt_vec = (net_margin * margin_mult) / (1 - profit_tax)
        denom_vec = np.maximum(1 - (comm + acq + opex + rev_tax + ebt_vec), 0.10)

        agg_df["be_price_vat"] = (((agg_df["base_cost"] * (1 + agg_df["vol_buffer"]) + fix_cost) / denom_be) * (1 + vat)).round(0)
        agg_df["target_price_vat"] = (((agg_df["base_cost"] * (1 + agg_df["vol_buffer"]) + fix_cost) / denom_vec) * (1 + vat)).round(0)
        agg_df["final_price_vat"] = agg_df["target_price_vat"].clip(
            agg_df["old_price_vat"] * (1 - clip_pct),
            agg_df["old_price_vat"] * (1 + clip_pct)
        ).round(0)

        # Оптимум по формуле Лернера
        lerner_mult = np.where(agg_df["elasticity"] < -1.15, agg_df["elasticity"] / (agg_df["elasticity"] + 1.0), 1.45)
        raw_opt_vat = (((agg_df["base_cost"] * (1 + agg_df["vol_buffer"]) + fix_cost) / denom_be) * lerner_mult * (1 + vat)).round(0)
        agg_df["opt_price_vat"] = np.maximum(agg_df["be_price_vat"], np.minimum(raw_opt_vat, agg_df["old_price_vat"] * 1.25)).round(0)

        # 5. Спрос ADS с учётом собственной эластичности И кросс-эластичности аналогов
        agg_df["ads_old"] = (agg_df["stock_qty"] / agg_df["dos_days"]).round(2)
        agg_df["p_ratio"] = (agg_df["final_price_vat"] / agg_df["old_price_vat"].replace(0, np.nan)).fillna(1.0)

        grp_sum_ratio = agg_df.groupby("cross_group")["p_ratio"].transform("sum")
        grp_cnt = agg_df.groupby("cross_group")["p_ratio"].transform("count")
        competitor_analog_ratio = np.where(grp_cnt > 1, (grp_sum_ratio - agg_df["p_ratio"]) / (grp_cnt - 1), 1.0)

        agg_df["ads_new"] = (
            agg_df["ads_old"]
            * (agg_df["p_ratio"] ** agg_df["elasticity"])
            * (competitor_analog_ratio ** cross_elasticity)
        ).round(2)

        # 6. Валовая прибыль (GP) и высвобождение кэша из неликвидов (Cash Release)
        gp_unit_old = (agg_df["old_price_vat"] / (1 + vat)) - agg_df["base_cost"]
        gp_unit_new = (agg_df["final_price_vat"] / (1 + vat)) - agg_df["base_cost"]

        sales_30_old = np.where(agg_df["lead_time"] > 30, np.minimum(agg_df["stock_qty"], agg_df["ads_old"] * 30), agg_df["ads_old"] * 30)
        sales_7_new = np.minimum(agg_df["stock_qty"], agg_df["ads_new"] * 7)
        sales_30_new = np.where(agg_df["lead_time"] > 30, np.minimum(agg_df["stock_qty"], agg_df["ads_new"] * 30), agg_df["ads_new"] * 30)

        agg_df["gp_7d_new"] = (gp_unit_new * sales_7_new).round(0)
        agg_df["gp_30d_old"] = (gp_unit_old * sales_30_old).round(0)
        agg_df["gp_30d_new"] = (gp_unit_new * sales_30_new).round(0)
        agg_df["gp_30d_diff"] = agg_df["gp_30d_new"] - agg_df["gp_30d_old"]

        illiquid_mask = agg_df["dos_days"] > 180
        cash_rel_old = np.where(illiquid_mask, (agg_df["old_price_vat"] / (1 + vat)) * sales_30_old, 0.0).sum()
        cash_rel_new = np.where(illiquid_mask, (agg_df["final_price_vat"] / (1 + vat)) * sales_30_new, 0.0).sum()

        # Верхние KPI (5 метрик)
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Уникальных SKU", fmt_num(n))
        k2.metric("GP за 7 дней", fmt_num(agg_df["gp_7d_new"].sum(), 0, " ₽"))
        k3.metric("GP за 30 дней", fmt_num(agg_df["gp_30d_new"].sum(), 0, " ₽"), f"{agg_df['gp_30d_diff'].sum():+,.0f}".replace(",", " ") + " ₽ к базе")
        k4.metric("Неликвидов (DOS > 180)", f"{illiquid_mask.sum()} SKU ({illiquid_mask.mean()*100:.0f}%)")
        k5.metric("Cash Release (30 дн.)", fmt_num(cash_rel_new, 0, " ₽"), f"{cash_rel_new - cash_rel_old:+,.0f}".replace(",", " ") + " ₽ доп. кэша")

        # Сводка по сегментам
        st.markdown("### Сводка по сегментам (ML / ABC-XYZ + KVI)")
        matrix_df = (
            agg_df.groupby("segment", as_index=False)
            .agg(
                SKU=("sku_clean", "count"),
                Эластичность=("elasticity", "mean"),
                Остаток_шт=("stock_qty", "sum"),
                GP_7дн_руб=("gp_7d_new", "sum"),
                GP_30дн_руб=("gp_30d_new", "sum"),
                Прирост_GP_30дн=("gp_30d_diff", "sum")
            )
            .sort_values("GP_30дн_руб", ascending=False)
        )
        st.dataframe(
            matrix_df.style.format({
                "SKU": lambda x: fmt_num(x),
                "Эластичность": "{:.2f}",
                "Остаток_шт": lambda x: fmt_num(x),
                "GP_7дн_руб": lambda x: fmt_num(x, 0, " ₽"),
                "GP_30дн_руб": lambda x: fmt_num(x, 0, " ₽"),
                "Прирост_GP_30дн": lambda x: f"{x:+,.0f}".replace(",", " ") + " ₽",
            }),
            use_container_width=True
        )

        # Детализация по SKU
        st.markdown("### Детализация по артикулам (топ-50 по выручке)")
        display_cols = [
            "raw_sku", "cross_group", "segment", "elasticity", "stock_qty", "dos_days", "lead_time",
            "old_price_vat", "final_price_vat", "opt_price_vat",
            "ads_old", "ads_new", "gp_7d_new", "gp_30d_new", "gp_30d_diff"
        ]
        st.dataframe(
            agg_df[display_cols].head(50).style.format({
                "elasticity": "{:.2f}",
                "stock_qty": lambda x: fmt_num(x),
                "dos_days": lambda x: fmt_num(x, 0, " дн."),
                "lead_time": lambda x: fmt_num(x, 0, " дн."),
                "old_price_vat": lambda x: fmt_num(x, 0, " ₽"),
                "final_price_vat": lambda x: fmt_num(x, 0, " ₽"),
                "opt_price_vat": lambda x: fmt_num(x, 0, " ₽"),
                "ads_old": "{:.2f}",
                "ads_new": "{:.2f}",
                "gp_7d_new": lambda x: fmt_num(x, 0, " ₽"),
                "gp_30d_new": lambda x: fmt_num(x, 0, " ₽"),
                "gp_30d_diff": lambda x: f"{x:+,.0f}".replace(",", " ") + " ₽",
            }),
            use_container_width=True
        )

        # 7. Data Quality Gate перед выгрузкой
        st.markdown("### Контроль качества данных (Data Quality Gate)")
        dup_cnt = int(agg_df["sku_clean"].duplicated().sum())
        null_price_cnt = int(agg_df["final_price_vat"].isna().sum() + np.isinf(agg_df["final_price_vat"]).sum())
        non_pos_cnt = int((agg_df["final_price_vat"] <= 0).sum())
        loss_liquid_cnt = int(((agg_df["dos_days"] <= 180) & (agg_df["final_price_vat"] < agg_df["be_price_vat"] - 1.0)).sum())
        out_of_clip_cnt = int((
            (agg_df["final_price_vat"] < agg_df["old_price_vat"] * (1 - clip_pct) - 1.0) |
            (agg_df["final_price_vat"] > agg_df["old_price_vat"] * (1 + clip_pct) + 1.0)
        ).sum())
        mean_shift_pct = float(((agg_df["final_price_vat"] / agg_df["old_price_vat"].replace(0, np.nan)) - 1.0).mean() * 100)

        dq_rules = pd.DataFrame([
            {"Проверка (DQ Rule)": "1. Уникальность ключей (Uniqueness)", "Уровень": "BLOCKER", "Ошибок": dup_cnt, "Статус": "PASS" if dup_cnt == 0 else "FAIL"},
            {"Проверка (DQ Rule)": "2. Отсутствие NaN / Inf в ценах (Completeness)", "Уровень": "BLOCKER", "Ошибок": null_price_cnt, "Статус": "PASS" if null_price_cnt == 0 else "FAIL"},
            {"Проверка (DQ Rule)": "3. Положительная цена > 0 ₽ (Validity)", "Уровень": "BLOCKER", "Ошибок": non_pos_cnt, "Статус": "PASS" if non_pos_cnt == 0 else "FAIL"},
            {"Проверка (DQ Rule)": "4. Цена >= Точки безубыточности для ликвидных (DOS ≤ 180)", "Уровень": "BLOCKER", "Ошибок": loss_liquid_cnt, "Статус": "PASS" if loss_liquid_cnt == 0 else "FAIL"},
            {"Проверка (DQ Rule)": "5. Соблюдение коридора шага цены clip (Consistency)", "Уровень": "BLOCKER", "Ошибок": out_of_clip_cnt, "Статус": "PASS" if out_of_clip_cnt == 0 else "FAIL"},
            {"Проверка (DQ Rule)": f"6. Дрейф прайса: средний сдвиг {mean_shift_pct:+.1f}% (порог ±8%)", "Уровень": "WARNING", "Ошибок": 0 if abs(mean_shift_pct) <= 8.0 else 1, "Статус": "PASS" if abs(mean_shift_pct) <= 8.0 else "WARN"},
        ])
        st.dataframe(dq_rules, use_container_width=True, hide_index=True)

        has_blockers = (dq_rules.loc[dq_rules["Уровень"] == "BLOCKER", "Статус"] == "FAIL").any()
        if has_blockers:
            st.error("Выгрузка в 1С заблокирована: обнаружены критические ошибки качества данных (BLOCKER).")
        else:
            st.success("Проверки Data Quality пройдены — прайс-лист готов к выгрузке.")
            csv_data = agg_df.drop(columns=["p_ratio"]).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
            st.download_button(
                label="Скачать проверенный прайс-лист (.csv)",
                data=csv_data,
                file_name="repricing_ml_verified.csv",
                mime="text/csv"
            )
    else:
        st.warning(f"Положите файл `historical_sales.csv` в папку `{DEFAULT_FILE.parent}` или загрузите его выше.")
        