"""Render the offline sweep summary and an interactive spatial view."""
import argparse
import json
from pathlib import Path

import numpy as np


def overview(folder, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ink, sub, orange, teal, blue = '#16324a', '#4c6278', '#bd561b', '#007968', '#2465ad'
    plt.rcParams.update({'font.family': 'Noto Sans CJK SC', 'font.size': 12,
                         'text.color': ink, 'xtick.color': sub, 'ytick.color': sub,
                         'axes.titleweight': 'bold', 'axes.titlepad': 14})
    fig = plt.figure(figsize=(13, 8.8), facecolor='#f6f9fb')
    fig.text(.065, .933, 'NERO  /  右从臂受推与回位', weight='bold', fontsize=22)
    fig.text(.065, .89, 'MuJoCo 离线仿真    ·    1,000 个固定姿态    ·    每个姿态沿同一随机方向测试 9 档推力    ·    持续施力 0.5 秒', color=sub)
    grid = fig.add_gridspec(2, 2, height_ratios=(1.24, 1), left=.07, right=.965,
                            bottom=.12, top=.807, wspace=.18, hspace=.51)
    top, left, right = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    x = np.arange(len(rows))
    labels = [str(f) for f in rows]

    def series(key):
        return np.array([r[key] for r in rows.values()])

    for ax in (top, left, right):
        ax.spines[:].set_visible(False)
        ax.set_xticks(x, labels)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis='y', color='#dce6ed')
        ax.set_axisbelow(True)
        ax.set_xlim(-.5, len(x)-.5)

    top.set_title('撤力 2 秒后距起点的偏差中位数  /  mm', loc='left')
    for offset, name, label, color in [(-.18, 'fixed', '固定 KP 35%', orange),
                                       (.18, 'adaptive', 'NEXT 自适应回位', teal)]:
        y = series(name+'2_mm_p50')
        bars = top.bar(x+offset, y, .33, color=color, label=label)
        top.bar_label(bars, fmt='%.2f', padding=3, color=color, fontsize=10)
    top.margins(y=.2)
    top.legend(loc='upper left', frameon=False)
    left.set_title('施力时最大让位  /  mm', loc='left')
    for stat, label, color in [(50, '中位数', teal), (95, 'P95', blue)]:
        left.plot(x, series(f'peak_mm_p{stat}'), 'o-', color=color, label=label, lw=2.5)
    left.set_ylim(bottom=0)
    left.legend(loc='upper left', frameon=False)
    right.set_title('撤力后增硬的回合占比  /  %', loc='left')
    rate = series('trigger')*100/series('n')
    right.bar(x, rate, .72, color='#a2c8e9', label='至少一次')
    right.bar(x, series('retrigger')*100/series('n'), .72, color=blue, label='其中重复增硬')
    right.set_ylim(0, 108)
    right.legend(loc='upper left', frameon=False, fontsize=10)
    fig.text(.07, .031, '各图横轴均为推力（N），按测试档位排列。统计包含未触发的回合。场景碰撞已关闭，结果仅适用于本次仿真。', color=sub, fontsize=11)
    fig.savefig(folder/'overview.png', dpi=136)
    plt.close(fig)


def compare_gain(folder, reference, *, versions=False):
    """Compare paired 10 N responses across controllers or noise settings."""
    import matplotlib.pyplot as plt
    from .impedance_report import batches

    with np.load(folder/'poses.npz') as a, np.load(reference/'poses.npz') as b:
        for key in ('q', 'xyz', 'direction'):
            np.testing.assert_array_equal(a[key], b[key])
    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.subplots_adjust(left=.09, bottom=.18, right=.97, top=.82)
    if versions:
        curves = [(reference, '#bd561b', 'V1  修复前'), (folder, '#007968', 'V2.1  修复后')]
        title = '单次 10 N 推力  /  1,000 组平均 KP（%）  ·  两版均加入 0.03 N·m 力矩噪声'
    else:
        curves = [(folder, '#bd561b', '加入 0.03 N·m 力矩噪声'), (reference, '#007968', '不加力矩噪声')]
        title = '单次 10 N 推力  /  1,000 组的平均 KP（标准档百分比）'
    fixed = None
    for path, color, label in curves:
        d = batches(path, json.loads((path/'config.json').read_text()), 10)
        if fixed is not None:
            np.testing.assert_array_equal(fixed, d['fixed'])
        fixed = d['fixed']
        t = np.arange(600)*.01 - 1
        ax.plot(t, d['k'].mean(1)*100, color=color, label=label, lw=3)
    ax.axvspan(-.5, 0, color='#dce6ed')
    ax.text(-.25, 65, '施力', ha='center')
    ax.set(xlim=(-1, 5), ylim=(30, 106), yticks=[35, 50, 65, 80, 100],
           xlabel='距撤力的时间（秒）')
    ax.set_title(title, loc='left')
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', color='#dce6ed')
    ax.legend(loc='center', frameon=False)
    fig.savefig(folder/('versions.png' if versions else 'noise.png'), dpi=140)
    plt.close(fig)


def spatial(folder, forces):
    import plotly.graph_objects as go
    from .impedance_report import batches, metrics

    cfg = json.loads((folder/'config.json').read_text())
    with np.load(folder/'poses.npz') as data:
        x, y, z = data['xyz'].T*1000
    fig = go.Figure()
    buttons = []
    for i, force in enumerate(forces):
        m = metrics(batches(folder, cfg, force))
        values = np.column_stack((np.arange(len(x)), m['peak_mm'], m['fixed2_mm'], m['adaptive2_mm'],
                                  m['trigger_ms'], m['limit'], m['low']))
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, name=f'{force} N', mode='markers', visible=force == 10,
            marker=dict(size=4, color=m['adaptive2_mm'], colorscale='Viridis', cmin=0,
                        colorbar=dict(title='自适应偏差 (mm)', len=.78)),
            customdata=values,
            hovertemplate='姿态 %{customdata[0]:.0f} · '+str(force)+' N<br>位置 (%{x:.0f}, %{y:.0f}, %{z:.0f}) mm'
                          '<br>最大让位 %{customdata[1]:.2f} mm<br>固定档偏差 %{customdata[2]:.2f} mm'
                          '<br>自适应偏差 %{customdata[3]:.2f} mm<br>触发延迟 %{customdata[4]:.0f} ms'
                          '<br>关节越界 %{customdata[5]:.0f} · 低于桌面 %{customdata[6]:.0f}<extra></extra>'))
        buttons.append(dict(label=f'{force} N', method='update',
                            args=[dict(visible=[j == i for j in range(len(forces))])]))
    fig.update_layout(
        title='右从臂  /  撤力两秒后夹爪偏差 · 1,000 个仿真起点',
        font=dict(family='Noto Sans CJK SC, sans-serif', color='#16324a'),
        scene=dict(aspectmode='data', xaxis_title='X (mm)', yaxis_title='Y (mm)', zaxis_title='Z (mm)',
                   uirevision='keep'),
        margin=dict(l=20, r=30, t=130, b=75),
        updatemenus=[dict(buttons=buttons, type='buttons', direction='right', x=0, xanchor='left',
                          y=1.12, active=forces.index(10))],
        annotations=[dict(x=0, y=-.07, xref='paper', yref='paper', showarrow=False,
                          text='拖动旋转，悬停看单组结果。色标随档位变化。延迟 −1 表示未触发，标记 1 表示该轨迹出现越界。')])
    fig.write_html(folder/'poses.html', include_plotlyjs=True, config=dict(displaylogo=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--quiet', type=Path)
    parser.add_argument('--v1', type=Path, help='Original 10 N sweep with the same injected noise')
    args = parser.parse_args()
    folder = args.folder
    rows = json.loads((folder/'summary.json').read_text())['pulses']
    overview(folder, rows)
    spatial(folder, list(map(int, rows)))
    if args.quiet:
        compare_gain(folder, args.quiet)
    if args.v1:
        compare_gain(folder, args.v1, versions=True)
