from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pricing, Elasticity & ABC-XYZ Engine", layout="wide")

def fmt_num(val, decimals=0, suffix=""):
    if pd.isna(val):
        return ""
    formatted = f"{val:,.{decimals}f}".replace(",", " ")
    return f"{formatted}{suffix}"

st.title("Движок ценообразования: Юнит-экономика, ABC-XYZ и Эластичность спроса")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FILE = BASE_DIR / "dataset" / "historical_sales.csv"

# Карта базовой ценовой эластичности по ABC-XYZ кластерам
CLUSTER_ELASTICITY = {
    "AX": -2.1, "AY": -1.7, "AZ": -1.3,
    "BX": -1.6, "BY": -1.2, "BZ": -0.9,
    "CX": -1.1, "CY": -0.8, "CZ": -0.5,
}

tab1, tab2 = st.tabs([
    "1. Симулятор SKU: Оптимизация цены по эластичности",
    "2. Портфель CSV: ABC-XYZ + Переоценка + Прогноз GP"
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
            "Ценовая эластичность спроса (E)",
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

    # Расчёт буфера от DOS и Lead Time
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
        st.subheader("Влияние цены на спрос и GP (30 дн.)")
        if denom_target <= 0.05:
            st.error("Сумма расходов и маржи превышает 95% выручки.")
        else:
            be_final = (cost_buffered / denom_be) * (1 + vat)
            target_clean = cost_buffered / denom_target
            target_final = target_clean * (1 + vat)

            # Базовый темп продаж при старой цене
            ads_base = stock_qty / max(dos_days, 1)
            # Новый темп продаж при целевой цене с учётом эластичности E
            price_ratio = target_final / max(old_price_vat, 1.0)
            ads_new = ads_base * (price_ratio ** elasticity)

            def calc_gp_30(price_vat_val, ads_val):
                p_clean = price_vat_val / (1 + vat)
                gp_unit = p_clean - base_cost
                sales = min(stock_qty, ads_val * 30) if lead_time > 30 else ads_val * 30
                return gp_unit * sales, sales

            gp30_old, sales30_old = calc_gp_30(old_price_vat, ads_base)
            gp30_new, sales30_new = calc_gp_30(target_final, ads_new)

            # Поиск оптимальной цены P* на сетке от точки безубыточности до +60%
            grid_prices = np.linspace(max(be_final, old_price_vat * 0.7), old_price_vat * 1.6, 80)
            grid_ads = ads_base * ((grid_prices / max(old_price_vat, 1.0)) ** elasticity)
            grid_gp30 = np.array([calc_gp_30(p, a)[0] for p, a in zip(grid_prices, grid_ads)])
            opt_idx = int(np.argmax(grid_gp30))
            opt_price = float(grid_prices[opt_idx])
            opt_gp30 = float(grid_gp30[opt_idx])

            m1, m2, m3 = st.columns(3)
            m1.metric("Точка безубыточности", fmt_num(be_final, 0, " ₽"))
            m2.metric(
                "Целевая цена (по марже)",
                fmt_num(target_final, 0, " ₽"),
                f"{(price_ratio - 1)*100:+.1f}% к текущей"
            )
            m3.metric(
                "Оптимальная цена P* (max GP)",
                fmt_num(opt_price, 0, " ₽"),
                f"GP: {opt_gp30:,.0f} ₽/мес"
            )

            g1, g2 = st.columns(2)
            g1.metric(
                "Спрос ADS (после переоценки)",
                f"{ads_new:.2f} шт/дн",
                f"{((ads_new / max(ads_base, 1e-6)) - 1)*100:+.1f}% к текущему"
            )
            g2.metric(
                "Прогноз GP за 30 дней",
                fmt_num(gp30_new, 0, " ₽"),
                f"{gp30_new - gp30_old:+,.0f} ₽ vs старая цена"
            )

            curve_df = pd.DataFrame({
                "Валовая прибыль за 30 дн. (₽)": grid_gp30
            }, index=np.round(grid_prices, 0))
            st.line_chart(curve_df)
            st.caption("Ось X — розничная цена с НДС (₽), ось Y — прогноз валовой прибыли за 30 дней с учётом падения/роста спроса и остатка на складе.")

with tab2:
    st.subheader("Автоматическая сегментация ABC-XYZ и переоценка портфеля")

    uploaded_file = st.file_uploader(
        "Загрузите CSV (по умолчанию используется dataset/historical_sales.csv)",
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

        # Агрегация с расчётом стандартного отклонения для XYZ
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

        # 1. ABC-классификация по накопительной доле выручки
        total_rev = max(agg_df["hist_rev"].sum(), 1.0)
        agg_df["cum_rev_share"] = agg_df["hist_rev"].cumsum() / total_rev
        agg_df["ABC"] = np.select(
            [agg_df["cum_rev_share"] <= 0.80, agg_df["cum_rev_share"] <= 0.95],
            ["A", "B"],
            default="C"
        )

        # 2. XYZ-классификация по коэффициенту вариации CV (если в CSV 1 строка на SKU — симулируем CV)
        calc_cv = agg_df["qty_std"].fillna(0) / agg_df["qty_mean"].replace(0, np.nan)
        sim_cv = rng.uniform(0.10, 0.95, size=n)
        #agg_df["cv"] = np.where(agg_df["rows_cnt"] >= 3, calc_cv.fillna(sim_cv), sim_cv).round(2)
        agg_df["cv"] = np.where(
        (agg_df["rows_cnt"] >= 3) & calc_cv.notna(),
        calc_cv,
        sim_cv
        ).round(2)
        agg_df["XYZ"] = np.select(
            [agg_df["cv"] <= 0.25, agg_df["cv"] <= 0.60],
            ["X", "Y"],
            default="Z"
        )
        agg_df["ABC_XYZ"] = agg_df["ABC"] + agg_df["XYZ"]

         # 3. Выделение KVI-позиций (топ-15% по частоте/объёму продаж в штуках среди X/Y)
        sales_threshold = agg_df["hist_sales"].quantile(0.85)
        agg_df["is_kvi"] = (agg_df["hist_sales"] >= sales_threshold) & (agg_df["XYZ"].isin(["X", "Y"]))

        # 4. Эластичность и целевая маржа с приоритетом KVI
        agg_df["elasticity"] = np.where(
            agg_df["is_kvi"],
            -2.4,  # Максимальная чувствительность к цене для товаров-индикаторов
            agg_df["ABC_XYZ"].map(CLUSTER_ELASTICITY).fillna(-1.2)
        )

        cluster_margin_adj = np.select(
            [agg_df["is_kvi"], agg_df["ABC"] == "A", agg_df["ABC"] == "C"],
            [net_margin * 0.65, net_margin * 0.85, net_margin * 1.25],
            default=net_margin
        )

        # Складские параметры
        agg_df["stock_qty"] = rng.integers(5, 250, size=n)
        agg_df["dos_days"] = rng.integers(15, 240, size=n)
        agg_df["lead_time"] = rng.choice([7, 14, 21, 30, 45], size=n, p=[0.2, 0.3, 0.25, 0.15, 0.1])

        if price_basis == "Валютная цена закупки":
            agg_df["base_cost"] = agg_df["input_val"] * fx_rate * (1 + logistics)
            agg_df["old_price_vat"] = (agg_df["base_cost"] / denom_target * (1 + vat)).round(0)
        elif price_basis == "Рублёвая себестоимость (без НДС)":
            agg_df["base_cost"] = agg_df["input_val"]
            agg_df["old_price_vat"] = (agg_df["base_cost"] / denom_target * (1 + vat)).round(0)
        else:
            agg_df["old_price_vat"] = agg_df["input_val"].round(0)
            agg_df["base_cost"] = (agg_df["old_price_vat"] / (1 + vat)) * denom_target

        # Для KVI ставим фиксированный минимальный буфер 0.5% (если не неликвид)
        std_buffer = np.where(
            agg_df["dos_days"] > 180, 0.0,
            np.where(agg_df["dos_days"] > 120, base_buffer * 0.5, base_buffer + (agg_df["lead_time"] / 30.0) * 0.015)
        )
        agg_df["vol_buffer"] = np.where(
            agg_df["dos_days"] > 180, 0.0,
            np.where(agg_df["is_kvi"], 0.005, std_buffer)
        )

        ebt_vec = cluster_margin_adj / (1 - profit_tax)
        denom_vec = np.maximum(1 - (comm + acq + opex + rev_tax + ebt_vec), 0.10)

        agg_df["target_price_vat"] = (
            ((agg_df["base_cost"] * (1 + agg_df["vol_buffer"]) + fix_cost) / denom_vec) * (1 + vat)
        ).round(0)

        # Статус ликвидности
        agg_df["turnover_year"] = (365 / agg_df["dos_days"]).round(1)
        agg_df["stock_status"] = np.select(
        [agg_df["dos_days"] <= 120, agg_df["dos_days"] <= 180],
        ["Норма", "Slow-moving"],
        default="Неликвид"
        )

        # Коридор изменения цены: для KVI ±4%, для A ±7%, для B/C ±12%
        clip_pct = np.select(
            [agg_df["is_kvi"], agg_df["ABC"] == "A"],
            [0.04, 0.07],
            default=0.12
        )
        agg_df["final_price_vat"] = agg_df["target_price_vat"].clip(
            agg_df["old_price_vat"] * (1 - clip_pct),
            agg_df["old_price_vat"] * (1 + clip_pct)
        ).round(0)
        # Прогноз спроса ADS с учётом ценовой эластичности
        agg_df["ads_old"] = (agg_df["stock_qty"] / agg_df["dos_days"]).round(2)
        p_ratio = agg_df["final_price_vat"] / agg_df["old_price_vat"].replace(0, np.nan)
        agg_df["ads_new"] = (agg_df["ads_old"] * (p_ratio.fillna(1.0) ** agg_df["elasticity"])).round(2)
        # Валовая прибыль (GP) за 7 и 30 дней ДО и ПОСЛЕ переоценки
        gp_unit_old = (agg_df["old_price_vat"] / (1 + vat)) - agg_df["base_cost"]
        gp_unit_new = (agg_df["final_price_vat"] / (1 + vat)) - agg_df["base_cost"]
        sales_30_old = np.where(agg_df["lead_time"] > 30, np.minimum(agg_df["stock_qty"], agg_df["ads_old"] * 30), agg_df["ads_old"] * 30)
        sales_7_new = np.minimum(agg_df["stock_qty"], agg_df["ads_new"] * 7)
        sales_30_new = np.where(agg_df["lead_time"] > 30, np.minimum(agg_df["stock_qty"], agg_df["ads_new"] * 30), agg_df["ads_new"] * 30)
        agg_df["gp_7d_new"] = (gp_unit_new * sales_7_new).round(0)
        agg_df["gp_30d_old"] = (gp_unit_old * sales_30_old).round(0)
        agg_df["gp_30d_new"] = (gp_unit_new * sales_30_new).round(0)
        agg_df["gp_30d_diff"] = agg_df["gp_30d_new"] - agg_df["gp_30d_old"]
        # Верхние KPI
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Уникальных SKU", fmt_num(n))
        k2.metric("GP за 7 дней (новая цена)", fmt_num(agg_df["gp_7d_new"].sum(), 0, " ₽"))
        k3.metric(
        "GP за 30 дней (новая цена)",
        fmt_num(agg_df["gp_30d_new"].sum(), 0, " ₽"),
        f"{agg_df['gp_30d_diff'].sum():+,.0f} ₽ к базовому прайсу"
        )
        k4.metric("Доля SKU группы A", f"{(agg_df['ABC'] == 'A').mean()*100:.1f}%")
        
        # Сводная матрица по ABC-XYZ кластерам
        st.markdown("### Сводка по кластерам ABC-XYZ")
        matrix_df = (
        agg_df.groupby("ABC_XYZ", as_index=False)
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
        st.markdown("### Детализация по артикулам (топ-50 по выручке)")
        display_cols = [
        "raw_sku", "ABC_XYZ", "is_kvi", "elasticity", "stock_qty", "dos_days", "lead_time",
        "old_price_vat", "final_price_vat", "ads_old", "ads_new", "gp_7d_new", "gp_30d_new", "gp_30d_diff",
        "stock_status", "turnover_year"
        ]
        st.dataframe(
            agg_df[display_cols].head(50).style.format({
                "elasticity": "{:.2f}",
                "stock_qty": lambda x: fmt_num(x),
                "dos_days": lambda x: fmt_num(x, 0, " дн."),
                "lead_time": lambda x: fmt_num(x, 0, " дн."),
                "old_price_vat": lambda x: fmt_num(x, 0, " ₽"),
                "final_price_vat": lambda x: fmt_num(x, 0, " ₽"),
                "ads_old": "{:.2f}",
                "ads_new": "{:.2f}",
                "gp_7d_new": lambda x: fmt_num(x, 0, " ₽"),
                "gp_30d_new": lambda x: fmt_num(x, 0, " ₽"),
                "gp_30d_diff": lambda x: f"{x:+,.0f}".replace(",", " ") + " ₽",
            }),
    use_container_width=True
)
        csv_data = agg_df.to_csv(index=False, sep=";").encode("utf-8-sig")
        st.download_button(
        label="Скачать полную матрицу ABC-XYZ и прогноз GP (.csv)",
        data=csv_data,
        file_name="repricing_abc_xyz_elasticity.csv",
        mime="text/csv"
        )
    else:
        st.warning(f"Положите файл historical_sales.csv в папку {DEFAULT_FILE.parent} или загрузите его выше.")