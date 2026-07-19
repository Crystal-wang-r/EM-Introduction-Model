import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# 不使用中文字体，避免兼容性问题
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 物理模拟核心（RK4）
# ============================================================
def simulate(B, m, R, L, v0, F, T=10.0, dt=0.01):
    N = int(T / dt)
    t = np.linspace(0, T, N + 1)
    x = np.zeros(N + 1)
    v = np.zeros(N + 1)
    x[0] = 0.0
    v[0] = v0

    def deriv(state):
        x, v = state
        a = (F - (B**2 * L**2 * v) / R) / m
        return np.array([v, a])

    for i in range(N):
        xi, vi = x[i], v[i]
        k1 = deriv([xi, vi])
        k2 = deriv([xi + 0.5 * dt * k1[0], vi + 0.5 * dt * k1[1]])
        k3 = deriv([xi + 0.5 * dt * k2[0], vi + 0.5 * dt * k2[1]])
        k4 = deriv([xi + dt * k3[0], vi + dt * k3[1]])
        x[i+1] = xi + (dt/6.0) * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        v[i+1] = vi + (dt/6.0) * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])

    E = B * L * v
    I = E / R
    F_an = B * I * L
    a = (F - F_an) / m
    return t, x, v, E, I, F_an, a

# ============================================================
# 绘图函数（全部使用英文，避免字体问题）
# ============================================================
def plot_scene(x_current, L, B, x_max=10):
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot([0, x_max], [0, 0], 'k-', linewidth=2, label='Rail')
    ax.plot([0, x_max], [L, L], 'k-', linewidth=2)
    ax.plot([x_current, x_current], [0, L], 'b-', linewidth=4, label='Rod')
    # 磁场标记
    x_ticks = np.linspace(0.5, x_max-0.5, 8)
    y_ticks = np.linspace(0.2, L-0.2, 4)
    for xp in x_ticks:
        for yp in y_ticks:
            ax.text(xp, yp, 'x', ha='center', va='center', fontsize=12, color='gray')
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.5, L+0.5)
    ax.set_xlabel('Position (m)')
    ax.set_title('Top View (x = magnetic field)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig

def plot_v_t(t, v, v_terminal):
    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot(t, v, 'b-', label='Velocity')
    if v_terminal is not None and v_terminal > 0:
        ax.axhline(y=v_terminal, color='r', linestyle='--', label=f'Terminal v = {v_terminal:.2f} m/s')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Velocity (m/s)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig

def plot_force_accel(t, F_an, a):
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8,4))
    ax1.plot(t, F_an, 'g-', label='Magnetic force')
    ax1.set_ylabel('Force (N)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.plot(t, a, 'r-', label='Acceleration')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Accel (m/s²)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    return fig

# ============================================================
# Streamlit 主界面
# ============================================================
def main():
    st.set_page_config(page_title="EM Induction Model", layout="wide")
    st.title(" Electromagnetic Induction - Single Rod Model")

    # 侧边栏参数
    with st.sidebar:
        st.header("Parameters")
        B = st.slider("Magnetic Field B (T)", 0.1, 2.0, 1.0, 0.1)
        m = st.slider("Rod mass m (kg)", 0.1, 1.0, 0.5, 0.1)
        R = st.slider("Resistance R (Ω)", 1, 10, 5, 1)
        L = st.slider("Rail spacing L (m)", 0.5, 2.0, 1.0, 0.1)
        v0 = st.slider("Initial velocity v0 (m/s)", 1, 10, 5, 1)
        st.divider()
        use_force = st.checkbox("Apply constant external force F")
        if use_force:
            F = st.slider("External Force F (N)", 0.1, 5.0, 1.0, 0.1)
        else:
            F = 0.0

    # 模拟计算（带缓存）
    @st.cache_data
    def cached_simulate(B, m, R, L, v0, F):
        return simulate(B, m, R, L, v0, F, T=10.0, dt=0.01)

    t, x, v, E, I, F_an, a = cached_simulate(B, m, R, L, v0, F)

    # 时间滑块
    time = st.slider("Current time (s)", 0.0, 10.0, 0.0, step=0.01)
    idx = int(round(time / 0.01))
    idx = min(idx, len(t)-1)

    x_cur = x[idx]
    v_cur = v[idx]
    E_cur = E[idx]
    I_cur = I[idx]

    # 仪表盘显示
    col1, col2, col3 = st.columns(3)
    col1.metric("Velocity", f"{v_cur:.2f} m/s")
    col2.metric("Current", f"{I_cur:.3f} A")
    col3.metric("EMF", f"{E_cur:.3f} V")

    # 俯视图
    max_x = max(np.max(x), 10.0)
    fig_scene = plot_scene(x_cur, L, B, x_max=max_x*1.2)
    st.pyplot(fig_scene)

    # 速度图
    if F > 0:
        v_terminal = F * R / (B**2 * L**2)
    else:
        v_terminal = 0.0
    fig_v = plot_v_t(t, v, v_terminal)
    st.pyplot(fig_v)

    # 安培力与加速度图
    fig_fa = plot_force_accel(t, F_an, a)
    st.pyplot(fig_fa)

if __name__ == "__main__":
    main()