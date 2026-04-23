import math


# =========================
# 1) 基础数学函数
# =========================

def norm_pdf(x: float) -> float:
    """标准正态分布密度函数 φ(x)"""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """标准正态分布累积分布函数 N(x)"""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# =========================
# 2) d1 / d2
# =========================

def bs_d1(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """
    Black-Scholes d1
    q: 连续分红收益率
    """
    if S <= 0 or K <= 0 or sigma <= 0 or T <= 0:
        raise ValueError("S, K, sigma, T must be positive.")
    return (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))


def bs_d2(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """Black-Scholes d2"""
    return bs_d1(S, K, r, sigma, T, q) - sigma * math.sqrt(T)


# =========================
# 3) Black-Scholes 定价
# =========================

def bs_call_price(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """
    欧式看涨期权价格
    q: 连续分红收益率
    """
    if T <= 0:
        return max(S - K, 0.0)

    d1 = bs_d1(S, K, r, sigma, T, q)
    d2 = d1 - sigma * math.sqrt(T)

    return S * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def bs_put_price(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """
    欧式看跌期权价格
    q: 连续分红收益率
    """
    if T <= 0:
        return max(K - S, 0.0)

    d1 = bs_d1(S, K, r, sigma, T, q)
    d2 = d1 - sigma * math.sqrt(T)

    return K * math.exp(-r * T) * norm_cdf(-d2) - S * math.exp(-q * T) * norm_cdf(-d1)


# =========================
# 4) Greeks
# =========================

def bs_call_delta(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    d1 = bs_d1(S, K, r, sigma, T, q)
    return math.exp(-q * T) * norm_cdf(d1)


def bs_put_delta(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    d1 = bs_d1(S, K, r, sigma, T, q)
    return math.exp(-q * T) * (norm_cdf(d1) - 1.0)


def bs_gamma(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    d1 = bs_d1(S, K, r, sigma, T, q)
    return math.exp(-q * T) * norm_pdf(d1) / (S * sigma * math.sqrt(T))


def bs_vega(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """
    返回的是“波动率每变化 1.00（即100%）时价格变化多少”
    若想看“IV 每变化 1%”的影响，可再除以 100
    """
    d1 = bs_d1(S, K, r, sigma, T, q)
    return S * math.exp(-q * T) * norm_pdf(d1) * math.sqrt(T)


def bs_call_theta(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """
    返回的是每年 theta
    若想换算成每日 theta，可除以 365
    """
    d1 = bs_d1(S, K, r, sigma, T, q)
    d2 = d1 - sigma * math.sqrt(T)

    term1 = -S * math.exp(-q * T) * norm_pdf(d1) * sigma / (2.0 * math.sqrt(T))
    term2 = q * S * math.exp(-q * T) * norm_cdf(d1)
    term3 = -r * K * math.exp(-r * T) * norm_cdf(d2)
    return term1 - term2 + term3


def bs_put_theta(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    d1 = bs_d1(S, K, r, sigma, T, q)
    d2 = d1 - sigma * math.sqrt(T)

    term1 = -S * math.exp(-q * T) * norm_pdf(d1) * sigma / (2.0 * math.sqrt(T))
    term2 = -q * S * math.exp(-q * T) * norm_cdf(-d1)
    term3 = r * K * math.exp(-r * T) * norm_cdf(-d2)
    return term1 + term2 + term3


def bs_call_rho(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    d2 = bs_d2(S, K, r, sigma, T, q)
    return K * T * math.exp(-r * T) * norm_cdf(d2)


def bs_put_rho(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    d2 = bs_d2(S, K, r, sigma, T, q)
    return -K * T * math.exp(-r * T) * norm_cdf(-d2)


# =========================
# 5) 隐含波动率 IV 求解
# =========================

def implied_volatility_newton(
    market_price: float,
    S: float,
    K: float,
    r: float,
    T: float,
    option_type: str = "call",
    q: float = 0.0,
    initial_sigma: float = 0.2,
    tol: float = 1e-8,
    max_iter: int = 100
) -> float:
    """
    牛顿法求隐含波动率
    option_type: "call" 或 "put"
    """
    sigma = initial_sigma

    for _ in range(max_iter):
        if option_type == "call":
            price = bs_call_price(S, K, r, sigma, T, q)
        elif option_type == "put":
            price = bs_put_price(S, K, r, sigma, T, q)
        else:
            raise ValueError("option_type must be 'call' or 'put'.")

        diff = price - market_price
        if abs(diff) < tol:
            return sigma

        vega = bs_vega(S, K, r, sigma, T, q)
        if abs(vega) < 1e-12:
            raise RuntimeError("Vega too small, Newton method may fail.")

        sigma = sigma - diff / vega

        if sigma <= 0:
            sigma = 1e-4

    raise RuntimeError("Newton method did not converge.")


def implied_volatility_bisection(
    market_price: float,
    S: float,
    K: float,
    r: float,
    T: float,
    option_type: str = "call",
    q: float = 0.0,
    low: float = 1e-6,
    high: float = 5.0,
    tol: float = 1e-8,
    max_iter: int = 200
) -> float:
    """
    二分法求隐含波动率，更稳
    """
    def price_given_sigma(sig: float) -> float:
        if option_type == "call":
            return bs_call_price(S, K, r, sig, T, q)
        elif option_type == "put":
            return bs_put_price(S, K, r, sig, T, q)
        else:
            raise ValueError("option_type must be 'call' or 'put'.")

    low_price = price_given_sigma(low)
    high_price = price_given_sigma(high)

    if market_price < low_price or market_price > high_price:
        raise RuntimeError("Market price is out of feasible range for given bounds.")

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        mid_price = price_given_sigma(mid)

        if abs(mid_price - market_price) < tol:
            return mid

        if mid_price < market_price:
            low = mid
        else:
            high = mid

    return 0.5 * (low + high)


# =========================
# 6) 二叉树定价：欧式 / 美式
# =========================

def binomial_option_price(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    steps: int,
    option_type: str = "call",
    american: bool = False,
    q: float = 0.0
) -> float:
    """
    CRR 二叉树模型
    option_type: "call" / "put"
    american: True 表示美式
    """
    if steps <= 0:
        raise ValueError("steps must be positive.")
    if T <= 0:
        if option_type == "call":
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)

    if not (0.0 <= p <= 1.0):
        raise RuntimeError("Risk-neutral probability out of bounds. Try increasing steps or check params.")

    # 终端节点 payoff
    values = []
    for j in range(steps + 1):
        # j 次上涨, steps-j 次下跌
        ST = S * (u ** j) * (d ** (steps - j))
        if option_type == "call":
            values.append(max(ST - K, 0.0))
        elif option_type == "put":
            values.append(max(K - ST, 0.0))
        else:
            raise ValueError("option_type must be 'call' or 'put'.")

    # 倒推
    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            hold_value = disc * (p * values[j + 1] + (1.0 - p) * values[j])

            if american:
                ST = S * (u ** j) * (d ** (i - j))
                if option_type == "call":
                    exercise_value = max(ST - K, 0.0)
                else:
                    exercise_value = max(K - ST, 0.0)
                values[j] = max(hold_value, exercise_value)
            else:
                values[j] = hold_value

    return values[0]


# =========================
# 7) 测试
# =========================

if __name__ == "__main__":
    S = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.20
    T = 1.0
    q = 0.0

    call_price = bs_call_price(S, K, r, sigma, T, q)
    put_price = bs_put_price(S, K, r, sigma, T, q)

    print("=== Black-Scholes ===")
    print(f"Call Price: {call_price:.6f}")
    print(f"Put  Price: {put_price:.6f}")

    print("\n=== Greeks (Call) ===")
    print(f"Delta: {bs_call_delta(S, K, r, sigma, T, q):.6f}")
    print(f"Gamma: {bs_gamma(S, K, r, sigma, T, q):.6f}")
    print(f"Vega : {bs_vega(S, K, r, sigma, T, q):.6f}")
    print(f"Theta: {bs_call_theta(S, K, r, sigma, T, q):.6f}  (per year)")
    print(f"Rho  : {bs_call_rho(S, K, r, sigma, T, q):.6f}")

    print("\n=== Greeks (Put) ===")
    print(f"Delta: {bs_put_delta(S, K, r, sigma, T, q):.6f}")
    print(f"Gamma: {bs_gamma(S, K, r, sigma, T, q):.6f}")
    print(f"Vega : {bs_vega(S, K, r, sigma, T, q):.6f}")
    print(f"Theta: {bs_put_theta(S, K, r, sigma, T, q):.6f}  (per year)")
    print(f"Rho  : {bs_put_rho(S, K, r, sigma, T, q):.6f}")

    market_call_price = call_price
    iv_newton = implied_volatility_newton(
        market_price=market_call_price,
        S=S, K=K, r=r, T=T,
        option_type="call", q=q
    )
    iv_bisect = implied_volatility_bisection(
        market_price=market_call_price,
        S=S, K=K, r=r, T=T,
        option_type="call", q=q
    )

    print("\n=== Implied Volatility ===")
    print(f"IV (Newton)   : {iv_newton:.6f}")
    print(f"IV (Bisection): {iv_bisect:.6f}")

    euro_call_tree = binomial_option_price(
        S=S, K=K, r=r, sigma=sigma, T=T,
        steps=200, option_type="call", american=False, q=q
    )
    amer_put_tree = binomial_option_price(
        S=S, K=K, r=r, sigma=sigma, T=T,
        steps=200, option_type="put", american=True, q=q
    )

    print("\n=== Binomial Tree ===")
    print(f"European Call (Tree): {euro_call_tree:.6f}")
    print(f"American Put  (Tree): {amer_put_tree:.6f}")