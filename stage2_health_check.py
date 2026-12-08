"""
财报质量体检器 —— 阶段2 命令行版（完整版）

用法：
    python stage2_health_check.py 600519            # 体检一家公司
    python stage2_health_check.py 600519 --refresh  # 忽略缓存，重新联网获取
    python stage2_health_check.py 600519 --cols     # 只打印三张表的列名
    python stage2_health_check.py 000002 --industry 地产   # 告诉程序行业，不适用的指标会跳过

需要安装：pip install akshare pandas numpy pyyaml

这个文件分成四块：
  1. 取数据（联网 + 缓存）
  2. 清洗（只留年报，统一字段名）
  3. 算6个指标
  4. 规则引擎：读 config/rules.yaml 里的阈值和文案，给每个指标亮灯
改阈值、改解释文案，只需要改 config/rules.yaml，不用动代码。
"""
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import db

# ------------------------------------------------------------------
# 0. 基础设置
# ------------------------------------------------------------------
CACHE_DIR = Path("data_cache")
CACHE_DIR.mkdir(exist_ok=True)
RULES_PATH = Path("config") / "rules.yaml"
DB_TTL_DAYS = 180  # 数据库里的数据超过这么多天，就尝试重新联网更新

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("health_check.log", encoding="utf-8"),
              logging.StreamHandler()],
)
log = logging.getLogger("health_check")

GREEN, YELLOW, RED, GREY = "🟢", "🟡", "🔴", "⚪"

# 字段对照表：内部名字 -> 东方财富表里可能的列名（按顺序找，逐年回退）
FIELDS = {
    "balance": {
        "cash": ["MONETARYFUNDS"],                       # 货币资金
        "ar": ["NOTE_ACCOUNTS_RECE"],                    # 应收票据及应收账款（拆分情况见 extract_annual）
        "inventory": ["INVENTORY"],                      # 存货
        "short_loan": ["SHORT_LOAN"],                    # 短期借款
        "noncur_1y": ["NONCURRENT_LIAB_1YEAR"],          # 一年内到期的非流动负债
    },
    "profit": {
        "revenue": ["TOTAL_OPERATE_INCOME", "OPERATE_INCOME"],  # 营业总收入
        "cost": ["OPERATE_COST"],                               # 营业成本
        "net_profit": ["NETPROFIT", "PARENT_NETPROFIT"],        # 净利润
    },
    "cashflow": {
        "cfo": ["NETCASH_OPERATE"],                             # 经营活动现金流净额
    },
}

# 金融类公司（报表结构不同，第一版不支持）。常见的先写死，后面还会用接口里的行业字段再判断一次。
KNOWN_FINANCIAL = {
    "600036", "601398", "601939", "601288", "601988", "601328", "601166", "600000",
    "600016", "600015", "601998", "601818", "000001", "002142", "601169", "601009",
    "601318", "601628", "601601", "601336", "601319",
    "600030", "300059", "601211", "600837", "601688", "000776", "600999", "601066",
}
FINANCIAL_KEYWORDS = ("银行", "保险", "证券", "券商", "信托", "多元金融")


class FinancialCompanyError(Exception):
    """金融类公司，暂不支持。"""


# ------------------------------------------------------------------
# 规则文件：默认内容。第一次运行时如果没有 config/rules.yaml，会自动生成。
# ------------------------------------------------------------------
DEFAULT_RULES_YAML = """\
# 红黄绿灯规则。改这里就能改阈值和文案，不用动代码。
# direction 的含义：
#   higher_better     数值越大越好：>= green 为绿，>= yellow 为黄，否则红
#   lower_better      数值越小越好：<  green 为绿，<= yellow 为黄，否则红
#   abs_lower_better  先取绝对值（涨跌都算异常），再按 lower_better 判断
# 所有阈值只是初始参考值，之后要用多家公司的分布来校准。

cfo_ni:
  name: 现金流质量
  formula: 经营现金流净额 / 净利润
  direction: higher_better
  green: 0.8
  yellow: 0.5
  fmt: "{:.2f}"
  texts:
    green: 经营现金流基本能覆盖净利润，赚的钱大部分真正收回来了。
    yellow: 利润里有一部分没有变成现金，建议继续看应收账款和存货有没有变多。
    red: 净利润为正，但经营现金流明显更弱，利润可能没有完全变成现金，建议重点看应收账款、存货和附注。
    grey: 当年净利润为负或数据缺失，这个比值不适用，请直接看经营现金流是否为正。

cfo_ni_3y:
  name: 三年利润含金量
  formula: 近3年经营现金流合计 / 近3年净利润合计
  direction: higher_better
  green: 0.8
  yellow: 0.5
  fmt: "{:.2f}"
  texts:
    green: 连续三年现金流整体能覆盖利润，利润含金量稳定。
    yellow: 近三年现金流整体偏弱于利润，需要追问原因（是行业特点还是回款变慢）。
    red: 近三年累计现金流远低于累计利润，不是单年偶然现象，要重点看收入确认和应收账款附注。
    grey: 不足3年数据或3年累计净利润为负，不适用。

ar_gap:
  name: 应收风险
  formula: 应收增速 - 营收增速（百分点）
  direction: lower_better
  green: 5
  yellow: 15
  na_industries: [地产]
  na_text: 地产公司的存货是在建和待售楼盘，收入按交房结转，这类增速对比天然不同步，这个指标不适用，请重点看短债压力和现金流。
  fmt: "{:+.1f} 个百分点"
  texts:
    green: 应收账款增长没有明显快过营收，回款节奏大体正常。
    yellow: 应收账款增速比营收快一截，可能放宽了信用政策，建议看账龄和坏账准备。
    red: 应收账款增速远高于营收，收入可能有一部分只是记在账上还没收回，重点看账龄、大客户和坏账计提。
    grey: 应收账款占营收比重很小（不足1%）或数据不足，增速对比没有意义。

inv_gap:
  name: 存货风险
  formula: 存货增速 - 营业成本增速（百分点）
  direction: lower_better
  green: 5
  yellow: 15
  na_industries: [地产]
  na_text: 地产公司的存货是在建和待售楼盘，收入按交房结转，这类增速对比天然不同步，这个指标不适用，请重点看短债压力和现金流。
  fmt: "{:+.1f} 个百分点"
  texts:
    green: 存货增长与成本增长基本匹配，没有明显积压迹象。
    yellow: 存货增速比成本快一截，可能备货偏多或销售放缓，建议看存货构成和跌价准备。
    red: 存货增速远高于成本，可能出现积压，重点看存货跌价准备是否充分。
    grey: 存货占营收比重很小（不足1%）或数据不足，增速对比没有意义。

short_debt:
  name: 短债压力
  formula: 货币资金 / (短期借款 + 一年内到期的非流动负债)
  direction: higher_better
  green: 1.5
  yellow: 1.0
  cap: 100
  fmt: "{:.2f}"
  texts:
    green: 账上现金能较充分覆盖短期有息债务，短期偿债压力不大。
    yellow: 现金刚好够覆盖短期债务，缓冲不多，建议看经营现金流和融资渠道。
    red: 账上现金不够覆盖一年内到期的有息债务，需要靠经营回款或再融资，重点看债务到期结构和授信情况。
    grey: 缺少货币资金数据，无法判断。
    inf: 没有短期借款和一年内到期的长期负债，短期还款压力很小。

margin_chg:
  name: 毛利率变动
  formula: 毛利率同比变动（百分点）
  direction: abs_lower_better
  green: 3
  yellow: 8
  fmt: "{:+.1f} 个百分点"
  texts:
    green: 毛利率同比变化不大，盈利水平比较稳定。
    yellow: 毛利率同比变化较明显，建议看是产品结构、价格还是成本变化导致的。
    red: 毛利率同比突变，需要重点核实原因（会计政策、一次性因素或业务变化），并与同行比较。
    grey: 数据不足，无法判断毛利率变化。
"""


def load_rules(path: Path = RULES_PATH) -> dict:
    import yaml  # 需要 pip install pyyaml
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(DEFAULT_RULES_YAML, encoding="utf-8")
        log.info("没有找到规则文件，已自动生成：%s", path)
    with open(path, encoding="utf-8") as f:
        rules = yaml.safe_load(f)
    # 旧版 rules.yaml 缺少的新设置（如 na_industries），自动用默认值补上；你自己改过的值不会被覆盖
    for key, default_rule in yaml.safe_load(DEFAULT_RULES_YAML).items():
        rule = rules.setdefault(key, {})
        for k, v in default_rule.items():
            rule.setdefault(k, v)
    return rules


# ------------------------------------------------------------------
# 1. 获取数据（联网 + 缓存）
# ------------------------------------------------------------------
def clean_code(code: str) -> str:
    code = code.strip().upper().replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
    code = code.lstrip("SHZB")
    if not (code.isdigit() and len(code) == 6):
        raise ValueError(f"股票代码应为6位数字，你输入的是：{code!r}")
    return code


def to_em_symbol(code: str) -> str:
    """600519 -> SH600519（东方财富接口需要带市场前缀）。"""
    code = clean_code(code)
    if code.startswith(("6", "9")):
        return "SH" + code
    if code.startswith(("0", "2", "3")):
        return "SZ" + code
    if code.startswith(("4", "8")):
        return "BJ" + code
    raise ValueError(f"无法识别这个代码属于哪个交易所：{code}")


def fetch_one(kind: str, symbol: str) -> pd.DataFrame:
    import akshare as ak
    func = {
        "balance": ak.stock_balance_sheet_by_report_em,
        "profit": ak.stock_profit_sheet_by_report_em,
        "cashflow": ak.stock_cash_flow_sheet_by_report_em,
    }[kind]
    return func(symbol=symbol)


def is_cached(symbol: str) -> bool:
    if db.load_table(symbol) is not None:
        return True
    return all((CACHE_DIR / f"{symbol}_{k}.csv").exists()
               for k in ("balance", "profit", "cashflow"))


def load_statements(symbol: str, refresh: bool = False) -> dict:
    """返回 {'balance': df, 'profit': df, 'cashflow': df}；优先读缓存。"""
    out = {}
    for kind in ("balance", "profit", "cashflow"):
        path = CACHE_DIR / f"{symbol}_{kind}.csv"
        if path.exists() and not refresh:
            log.info("读取缓存：%s", path)
            out[kind] = pd.read_csv(path)
            continue
        log.info("联网获取：%s %s", symbol, kind)
        df = None
        for attempt in range(3):                    # 网络偶尔会断，最多重试3次
            try:
                df = fetch_one(kind, symbol)
                break
            except Exception as e:
                if attempt == 2:
                    raise
                wait = 5 * (attempt + 1)
                log.warning("获取失败（%s），%d秒后重试第%d次", e, wait, attempt + 2)
                time.sleep(wait)
        if df is None or df.empty:
            raise RuntimeError(f"{symbol} 的 {kind} 表是空的，可能代码有误或接口变动。")
        df.to_csv(path, index=False, encoding="utf-8-sig")
        out[kind] = df
    return out


def get_table(code: str, symbol: str, refresh: bool = False) -> pd.DataFrame:
    """优先读数据库；没有或太旧再联网，联网成功后写回数据库。
    联网失败但数据库里有旧数据时，退而使用旧数据（并记日志）。"""
    cached = db.load_table(symbol)
    if cached is not None and not refresh:
        table, fetched_at = cached
        if (pd.Timestamp.now() - fetched_at).days <= DB_TTL_DAYS:
            log.info("读取数据库：%s（抓取于 %s）", symbol, fetched_at.date())
            return table
    try:
        stm = load_statements(symbol, refresh=refresh)
        check_not_financial(code, stm)              # 用接口里的行业字段再查一次
        table = build_table(stm)
    except FinancialCompanyError:
        raise
    except Exception as e:
        if cached is not None:
            log.warning("联网更新失败（%s），改用数据库里的旧数据（抓取于 %s）", e, cached[1].date())
            return cached[0]
        raise
    db.save_table(symbol, table)
    return table


def check_not_financial(code: str, stm: dict = None):
    """金融类公司直接拦截。stm 为空时只查名单。"""
    if clean_code(code) in KNOWN_FINANCIAL:
        raise FinancialCompanyError("暂不支持金融类公司（银行、保险、券商的报表结构不同）。")
    if stm:
        for df in stm.values():
            if "ORG_TYPE" in df.columns:
                for v in df["ORG_TYPE"].dropna().astype(str).unique():
                    if any(k in v for k in FINANCIAL_KEYWORDS):
                        raise FinancialCompanyError(
                            f"暂不支持金融类公司（接口显示行业类型为：{v}）。")


# ------------------------------------------------------------------
# 2. 清洗：只留年报，统一字段名
# ------------------------------------------------------------------
def pick_column(df: pd.DataFrame, candidates: list, name: str) -> pd.Series:
    """按候选列名逐年回退：第一个候选列某年为空，就用第二个候选列的值补上。"""
    result = pd.Series(np.nan, index=df.index, dtype="float64")
    for col in candidates:
        if col in df.columns:
            result = result.combine_first(pd.to_numeric(df[col], errors="coerce"))
    if result.isna().all():
        log.warning("字段 %s 找不到或全为空（候选列：%s）。可用 --cols 查看真实列名。",
                    name, candidates)
    return result


def pick_receivable(df: pd.DataFrame) -> pd.Series:
    """应收（含票据）：优先用合并科目；有的年份拆成 应收账款 + 应收票据，则相加。"""
    combined = pd.Series(np.nan, index=df.index, dtype="float64")
    if "NOTE_ACCOUNTS_RECE" in df.columns:
        combined = pd.to_numeric(df["NOTE_ACCOUNTS_RECE"], errors="coerce")
    parts = pd.DataFrame({
        c: pd.to_numeric(df[c], errors="coerce")
        for c in ("ACCOUNTS_RECE", "NOTE_RECE") if c in df.columns
    })
    if parts.shape[1] > 0:
        combined = combined.combine_first(parts.sum(axis=1, min_count=1))
    if combined.isna().all():
        log.warning("字段 ar（应收）找不到或全为空，应收风险将不适用。")
    return combined


def extract_annual(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    d = pd.DataFrame({"date": pd.to_datetime(df["REPORT_DATE"], errors="coerce")},
                     index=df.index)
    for name, cands in mapping.items():
        d[name] = pick_receivable(df) if name == "ar" else pick_column(df, cands, name)
    d = d[d["date"].dt.month == 12].copy()            # 只要年报
    d["year"] = d["date"].dt.year
    d = d.drop_duplicates("year", keep="last").set_index("year").sort_index()
    return d.drop(columns="date")


def build_table(stm: dict) -> pd.DataFrame:
    parts = [extract_annual(stm[k], FIELDS[k]) for k in ("balance", "profit", "cashflow")]
    t = pd.concat(parts, axis=1).sort_index()
    t = t.tail(7)  # 留最近7年：算同比、三年滚动都够用
    if t["revenue"].isna().all() or t["cfo"].isna().all() or t["net_profit"].isna().all():
        raise RuntimeError("营收、净利润或经营现金流取不到数据：可能是金融类公司，或接口字段变了。"
                           "请运行 --cols 看列名。")
    return t


# ------------------------------------------------------------------
# 3. 计算6个指标（列名必须和 rules.yaml 里的 name 一致）
# ------------------------------------------------------------------
MIN_RATIO = 0.01  # 应收/存货占营收不足1%时，增速不可靠


def compute_indicators(t: pd.DataFrame) -> pd.DataFrame:
    ind = pd.DataFrame(index=t.index)

    # 指标1：现金流质量（净利润<=0 时不适用）
    ind["现金流质量"] = np.where(t["net_profit"] > 0, t["cfo"] / t["net_profit"], np.nan)

    # 指标2：三年利润含金量
    cfo3 = t["cfo"].rolling(3).sum()
    ni3 = t["net_profit"].rolling(3).sum()
    ind["三年利润含金量"] = np.where(ni3 > 0, cfo3 / ni3, np.nan)

    rev_g = t["revenue"].pct_change(fill_method=None)

    # 指标3：应收风险（占营收比不足1%时不适用）
    ar_ratio = t["ar"] / t["revenue"]
    ar_ok = (ar_ratio >= MIN_RATIO) & (ar_ratio.shift(1) >= MIN_RATIO)
    ar_g = t["ar"].pct_change(fill_method=None)
    ind["应收风险"] = np.where(ar_ok, (ar_g - rev_g) * 100, np.nan)

    # 指标4：存货风险（占营收比不足1%时不适用）
    inv_ratio = t["inventory"] / t["revenue"]
    inv_ok = (inv_ratio >= MIN_RATIO) & (inv_ratio.shift(1) >= MIN_RATIO)
    inv_g = t["inventory"].pct_change(fill_method=None)
    cost_g = t["cost"].pct_change(fill_method=None)
    ind["存货风险"] = np.where(inv_ok, (inv_g - cost_g) * 100, np.nan)

    # 指标5：短债压力（没有短债记为 inf）
    short_debt = t["short_loan"].fillna(0) + t["noncur_1y"].fillna(0)
    ind["短债压力"] = np.where(short_debt > 0, t["cash"] / short_debt.replace(0, np.nan), np.inf)
    ind.loc[t["cash"].isna(), "短债压力"] = np.nan

    # 指标6：毛利率同比变动（百分点）
    gross_margin = (t["revenue"] - t["cost"]) / t["revenue"]
    ind["毛利率变动"] = gross_margin.diff() * 100
    return ind


# ------------------------------------------------------------------
# 4. 规则引擎：一个通用函数 + rules.yaml，替代原来6个 judge_xxx
# ------------------------------------------------------------------
def judge(value, rule: dict):
    """返回 (灯, 解释文案)。"""
    texts = rule["texts"]
    if pd.isna(value):
        return GREY, texts["grey"]
    if np.isinf(value):
        return GREEN, texts.get("inf", texts["green"])

    g, y = rule["green"], rule["yellow"]
    direction = rule["direction"]
    if direction == "higher_better":
        light = GREEN if value >= g else YELLOW if value >= y else RED
    elif direction == "lower_better":
        light = GREEN if value < g else YELLOW if value <= y else RED
    elif direction == "abs_lower_better":
        a = abs(value)
        light = GREEN if a < g else YELLOW if a <= y else RED
    else:
        raise ValueError(f"rules.yaml 里未知的 direction：{direction}")
    key = {GREEN: "green", YELLOW: "yellow", RED: "red"}[light]
    return light, texts[key]


def fmt_value(v, rule: dict, short: bool = False) -> str:
    if pd.isna(v):
        return "—"
    if np.isinf(v):
        return "无短债"
    cap = rule.get("cap")
    if cap is not None and v > cap:
        return f">{cap}"
    template = rule["fmt"]
    if short:
        template = template.split(" ")[0]
    return template.format(v)


def evaluate(ind: pd.DataFrame, rules: dict, industry: str = None) -> list:
    """对最新一年的每个指标亮灯，返回结果列表。industry 用来跳过不适用的指标。"""
    results = []
    for key, rule in rules.items():
        if rule["name"] not in ind.columns:
            raise KeyError(f"rules.yaml 里的指标 {rule['name']} 在计算结果中不存在")
        series = ind[rule["name"]]
        value = series.iloc[-1]
        if industry and industry in rule.get("na_industries", []):
            value = np.nan                           # 该行业不适用：不亮灯，也不进入统计
            light, text = GREY, rule["na_text"]
        else:
            light, text = judge(value, rule)
        results.append({"key": key, "name": rule["name"], "value": value,
                        "light": light, "text": text, "series": series, "rule": rule})
    return results


# ------------------------------------------------------------------
# 5. 输出报告
# ------------------------------------------------------------------
def print_report(code: str, ind: pd.DataFrame, results: list):
    latest = ind.index[-1]
    print("\n" + "=" * 60)
    print(f"  财报质量体检：{code}    最新年报：{latest} 年")
    print("  （异常定位工具，不构成投资建议）")
    print("=" * 60)
    for r in results:
        rule = r["rule"]
        print(f"\n{r['light']} {r['name']}：{fmt_value(r['value'], rule)}")
        print(f"   {r['text']}")
        history = "  ".join(f"{y}:{fmt_value(v, rule, short=True)}"
                            for y, v in r["series"].tail(5).items())
        print(f"   近5年 → {history}")
    n_red = sum(r["light"] == RED for r in results)
    n_yellow = sum(r["light"] == YELLOW for r in results)
    n_green = sum(r["light"] == GREEN for r in results)
    print("\n" + "-" * 60)
    print(f"总览：{RED}{n_red}  {YELLOW}{n_yellow}  {GREEN}{n_green}")
    print("提示：红灯不代表造假，只代表值得翻年报附注多看一眼。")


# ------------------------------------------------------------------
# 6. 主程序
# ------------------------------------------------------------------
def run(code: str, refresh: bool = False, quiet: bool = False, industry: str = None):
    """体检一家公司。返回 (年度数据表, 指标表, 亮灯结果列表)。"""
    check_not_financial(code)                       # 先查名单，省得白联网
    symbol = to_em_symbol(code)
    rules = load_rules()
    table = get_table(code, symbol, refresh)
    log.info("整理后的年度数据：\n%s", table.to_string())
    ind = compute_indicators(table)
    results = evaluate(ind, rules, industry)
    if not quiet:
        print_report(symbol, ind, results)
    return table, ind, results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    code_arg = sys.argv[1]
    try:
        if "--cols" in sys.argv:
            stm_ = load_statements(to_em_symbol(code_arg))
            for k, df_ in stm_.items():
                print(f"\n=== {k} 表的列名 ===")
                print(list(df_.columns))
        else:
            industry_arg = None
            if "--industry" in sys.argv:
                industry_arg = sys.argv[sys.argv.index("--industry") + 1]
            run(code_arg, refresh="--refresh" in sys.argv, industry=industry_arg)
    except FinancialCompanyError as e:
        print(f"\n{e}")
        sys.exit(0)
    except Exception as e:
        log.exception("运行失败")
        print(f"\n运行失败：{e}\n看看 health_check.log，或把这段报错发给我。")
        sys.exit(1)
