#!/usr/bin/env python3
"""训练 r41 里的小神经网络，并导出成程序能读的 net.bin。

它同时学两件事：
  打分：看一眼局面，猜走棋方有多大机会赢。标准答案是程序认真搜索之后的结论，以及这盘棋最后谁赢了。
  排序：猜最好的一步是哪一步。标准答案是搜索选出来的那一步。

用法：
  python3 train.py net.bin 样本*.bin [--init 上一代.pt] [--save 这一代.pt] [--epochs 5] [--lr 0.003]
"""
import argparse
import math
import time
from itertools import combinations_with_replacement, product

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 12                       # 棋盘边长
CELLS = N * N
K = 24                       # 每个空点用几个数来描述（一方视角）
H = 32                       # 打分层的神经元个数
M = 8                        # 每一块棋盘的小层有几个神经元
PARTS = 4                    # 棋盘分成 2×2 = 4 块
SCORE_UNIT = 210.0           # 样本里的分数：210 分 = 胜算比翻 e 倍
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'

# 一条样本 = 一个局面 + 三个标准答案
SAMPLE = np.dtype([
    ('score', '<i2'),        # 答案一：搜索给出的分数（走棋方的角度）
    ('result', '<i2'),       # 答案三：这盘棋的结局，走棋方胜 1、和 0、负 -1（只有自己下棋得到的样本才有）
    ('threats', '<u2'),      # 9 个是非题：双方有没有能成四、四三、双活三、活三的点
    ('ply', 'u1'),           # 第几手
    ('best', 'u1'),          # 答案二：最好的一步（行×12+列）
    ('kind', 'u1'),          # 200 表示自己下棋得到的样本，带结局
    ('last', 'u1', 2),
    ('side', 'u1'),
    ('board', 'u1', CELLS),  # 0 空、1 走棋方、2 对方
])


# ---------------- 第一步：把棋盘换算成“线形编号” ----------------
# 一个空点往某个方向的一侧看 4 格，由近到远：0 空、1 己方、2 对方、3 棋盘外（出界以后全是出界），共 121 种样子。
SIDES = sorted(seen + (3,) * (4 - len(seen)) for n in range(5) for seen in product((0, 1, 2), repeat=n))
SIDE_ID = {s: i for i, s in enumerate(SIDES)}
# 左右两侧合起来就是一条线的样子。左右翻转算同一种，共 121×122/2 = 7381 种。
LINES = list(combinations_with_replacement(range(len(SIDES)), 2))
LINE_ID = {}
for number, (a, b) in enumerate(LINES):
    LINE_ID[a, b] = LINE_ID[b, a] = number


def other_view(side):
    """换成对方的视角：己方的子变成对方的子"""
    return tuple({1: 2, 2: 1}.get(v, v) for v in side)


def longest_five(line):
    """9 格的一条线，中心已经是己方的子：经过中心能不能连成五个"""
    left = right = 4
    while left > 0 and line[left - 1] == 1:
        left -= 1
    while right < 8 and line[right + 1] == 1:
        right += 1
    return right - left + 1 >= 5


KIND_MEMO = {}


def kind_of(line):
    """棋型：0 无、1 眠二、2 活二、3 眠三、4 活三、5 冲四、6 活四、7 成五。和程序里的 classify() 相同"""
    if line not in KIND_MEMO:
        nexts = [line[:i] + (1,) + line[i + 1:] for i in range(9) if line[i] == 0]
        fives = sum(longest_five(n) for n in nexts)
        if longest_five(line):
            kind = 7
        elif fives:
            kind = 6 if fives >= 2 else 5
        else:                                          # 再下一子能变成什么，就降一级
            after = {kind_of(n) for n in nexts}
            kind = next((down for up, down in ((6, 4), (5, 3), (4, 2), (3, 1)) if up in after), 0)
        KIND_MEMO[line] = kind
    return KIND_MEMO[line]


def line_tables():
    """查表用的几张小表：邻居是谁、一侧的编号、线形编号、换视角、棋型、四个方向棋型的组合编号"""
    neighbours = np.full((CELLS, 4, 2, 4), CELLS)      # 第 144 号代表棋盘外
    for x, y in product(range(N), repeat=2):
        for d, (dx, dy) in enumerate(((0, 1), (1, 0), (1, 1), (1, -1))):
            for step in range(1, 5):
                for which, sign in ((0, -1), (1, 1)):
                    i, j = x + sign * step * dx, y + sign * step * dy
                    if 0 <= i < N and 0 <= j < N:
                        neighbours[x * N + y, d, which, step - 1] = i * N + j
    side_of = np.zeros(256, int)                       # 4 格的编码（每格 2 位）→ 一侧的编号
    for s, i in SIDE_ID.items():
        side_of[s[0] + 4 * s[1] + 16 * s[2] + 64 * s[3]] = i
    line_of = np.array([[LINE_ID[a, b] for b in range(121)] for a in range(121)])
    swapped = np.array([LINE_ID[SIDE_ID[other_view(SIDES[a])], SIDE_ID[other_view(SIDES[b])]] for a, b in LINES])
    wall = lambda side: tuple(min(v, 2) for v in side)  # 判断棋型时，出界和对方的子一样都是挡住
    kinds = np.array([kind_of(wall(SIDES[a][::-1]) + (1,) + wall(SIDES[b])) for a, b in LINES])
    order = {c: i for i, c in enumerate(combinations_with_replacement(range(8), 4))}
    combo = np.array([order[tuple(sorted((k & 7, k >> 3 & 7, k >> 6 & 7, k >> 9 & 7)))] for k in range(4096)])
    return neighbours, side_of, line_of, swapped, kinds, combo


def on_device(array, kind=np.int64):
    return torch.from_numpy(np.ascontiguousarray(array).astype(kind)).to(DEVICE)


class Reader:
    """棋盘 → 每个空点四个方向的线形编号（两个视角）+ 棋型组合编号（两个视角，有子的点记 330）"""

    def __init__(self):
        self.neighbours, self.side_of, self.line_of, self.swapped, self.kinds, self.combo = map(on_device, line_tables())
        self.digit = on_device([1, 4, 16, 64])
        self.octal = on_device([1, 8, 64, 512])
        xy = np.array([divmod(i, N) for i in range(CELLS)])
        self.close = on_device(np.abs(xy[:, None] - xy[None]).max(-1) <= 2, np.float32)

    def __call__(self, board):
        padded = torch.cat([board, torch.full_like(board[:, :1], 3)], 1)
        sides = self.side_of[(padded[:, self.neighbours] * self.digit).sum(-1)]     # [局面, 点, 方向, 左右]
        mine = self.line_of[sides[..., 0], sides[..., 1]]
        yours = self.swapped[mine]
        stones = board > 0
        combo = [self.combo[(self.kinds[x] * self.octal).sum(-1)].masked_fill(stones, 330) for x in (mine, yours)]
        nearby = (stones.float() @ self.close > 0) & ~stones                         # 只在棋子附近 2 格内找好棋
        return mine, yours, combo[0], combo[1], stones, nearby


# ---------------- 第二步：网络 ----------------
def squash(x):
    """截到 0～1。反传时截断区外也留一点梯度，神经元不会“死掉”"""
    return x.clamp(0, 1) + 0.05 * (x - x.detach())


class Layer(nn.Module):
    """一层神经元：输入乘权重、相加、加偏置。训练时顺便做归一化（更稳），导出时折算成普通的权重和偏置"""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.before = nn.BatchNorm1d(inputs, affine=False, momentum=0.03)
        self.weight = nn.Linear(inputs, outputs, bias=False)
        self.after = nn.BatchNorm1d(outputs, momentum=0.03)
        nn.init.normal_(self.weight.weight, 0, inputs ** -0.5)
        nn.init.constant_(self.after.weight, 0.35)
        nn.init.constant_(self.after.bias, 0.5)

    def forward(self, x):
        y = self.after(self.weight(self.before(x.reshape(-1, x.shape[-1]))))
        return y.view(*x.shape[:-1], -1)

    def plain(self):
        scale_in = (self.before.running_var + self.before.eps).sqrt()
        scale_out = (self.after.running_var + self.after.eps).sqrt()
        weight = self.weight.weight / scale_in
        gain = self.after.weight / scale_out
        bias = (-(weight @ self.before.running_mean) - self.after.running_mean) * gain + self.after.bias
        return weight * gain[:, None], bias


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        # 棋型打分表：每个空点按四个方向的棋型组合查一个分；双方有没有强手点再查一个分
        self.table_mine = nn.Parameter(torch.zeros(331))
        self.table_yours = nn.Parameter(torch.zeros(331))
        self.table_threat = nn.Parameter(torch.zeros(512))
        # 线形表：7381 种线形，每种 K 个数
        self.lines = nn.Parameter(torch.randn(len(LINES), K) * 0.05)
        self.start = nn.Parameter(torch.full((K,), 0.1))
        # 少见的线形样本太少，学不好。让长得像的线形共享一部分数：同一侧样子、同一类棋型、最近 2 格相同、最近 3 格相同
        first, second = np.array(LINES).T
        self.register_buffer('first', torch.from_numpy(first))
        self.register_buffer('second', torch.from_numpy(second))
        self.register_buffer('kind', torch.from_numpy(line_tables()[4]))
        self.share_side = nn.Parameter(torch.zeros(121, K))
        self.share_kind = nn.Parameter(torch.zeros(8, K))
        for r in (2, 3):
            names = {s: i for i, s in enumerate(sorted({side[:r] for side in SIDES}))}
            short = np.array([names[side[:r]] for side in SIDES])
            low, high = np.minimum(short[first], short[second]), np.maximum(short[first], short[second])
            self.register_buffer(f'near{r}', torch.from_numpy(low * len(names) + high))
            setattr(self, f'share_near{r}', nn.Parameter(torch.zeros(len(names) ** 2, K)))
        # 每一块棋盘先过一小层，再和全盘特征一起过打分层
        x, y = np.divmod(np.arange(CELLS), N)
        self.register_buffer('part_of', torch.from_numpy(x // 6 * 2 + y // 6))
        self.part = Layer(2 * K, M)
        self.hidden = Layer(2 * K + M, H)
        self.out = nn.Linear(H, 1)
        # 着法排序：棋型组合的分 + 特征×权重，权重随局面（神经元的值）略有变化
        self.order_mine = nn.Parameter(torch.zeros(331))
        self.order_yours = nn.Parameter(torch.zeros(331))
        self.order = nn.Parameter(torch.randn(2 * K) * 0.1)
        self.order_shift = nn.Linear(H, 2 * K, bias=False)
        # 只在训练时用：估计这盘棋有多容易下成和棋
        self.draw = nn.Linear(H, 1)
        self.trust = nn.Parameter(torch.tensor(1.0))
        for layer in (self.out, self.order_shift, self.draw):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.constant_(self.draw.bias, 0.5)

    def line_table(self):
        t = (self.lines + self.share_side[self.first] + self.share_side[self.second] + self.share_kind[self.kind]
             + self.share_near2[self.near2] + self.share_near3[self.near3])
        return t.clamp(-1.98, 1.98) + 0.05 * (t - t.detach())

    def forward(self, seen, threats):
        mine, yours, combo_mine, combo_yours, stones, _ = seen
        table, empty = self.line_table(), (~stones).float()[..., None]
        # 每个空点的特征：四个方向的数相加，截到 0～1；两个视角拼在一起
        points = torch.cat([(table[x].sum(2) + self.start).clamp(0, 1) * empty for x in (mine, yours)], 2)
        parts = torch.zeros(len(points), PARTS, 2 * K, device=points.device).index_add_(1, self.part_of, points)
        whole = torch.cat([points.sum(1) / 16, squash(self.part(parts / 8)).sum(1) / PARTS * 2], 1)
        neurons = squash(self.hidden(whole))
        real = torch.ones(331, device=points.device)
        real[330] = 0                                   # 有子的点不计分
        score = ((self.table_mine * real)[combo_mine].sum(1) + (self.table_yours * real)[combo_yours].sum(1)
                 + self.table_threat[threats] + self.out(neurons)[:, 0])
        weight = self.order + self.order_shift(neurons)
        order = self.order_mine[combo_mine] + self.order_yours[combo_yours] + torch.einsum('bck,bk->bc', points, weight) * 4
        draw = self.draw(neurons)[:, 0]
        return score, order, draw.clamp(min=0.02) + 0.05 * (draw - draw.detach())


# ---------------- 第三步：猜错了多少（损失）----------------
def loss_of(net, seen, threats, target, best, result, known):
    score, order, draw = net(seen, threats)
    # 打分：和搜索的结论差多少
    loss = F.binary_cross_entropy_with_logits(score, target)
    # 排序：给最好那一步的概率够不够大
    nearby = seen[5]
    right = best.clamp(max=CELLS - 1)
    valid = (best < CELLS) & nearby.gather(1, right[:, None])[:, 0]
    miss = F.cross_entropy(order.masked_fill(~nearby, -1e9), right, reduction='none')
    loss = loss + 0.1 * (miss * valid).mean()
    # 结局：胜、和、负三种可能里，给真正结局的概率够不够大
    win, lose = torch.sigmoid(net.trust * score - draw), torch.sigmoid(-net.trust * score - draw)
    chance = torch.where(result > 0, win, torch.where(result < 0, lose, 1 - win - lose)).clamp(min=1e-4)
    return loss + 0.2 * (-torch.log(chance) * known).mean()


def train(net, reader, samples, epochs, lr, batch=4096):
    """反复看样本：猜 → 算误差 → 把每个权重往减小误差的方向调一点点"""
    target = torch.sigmoid(on_device(samples['score'].clip(-20000, 20000), np.float32) / SCORE_UNIT)
    board, threats = on_device(samples['board'], np.uint8), on_device(samples['threats'])
    best, result = on_device(samples['best']), on_device(samples['result'])
    known = on_device(samples['kind'] == 200, np.float32)
    adam = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.99))
    steps, began, total = int(epochs * (len(samples) // batch)), time.time(), 0.0
    for step in range(steps):
        if step % (len(samples) // batch) == 0:
            shuffled = torch.randperm(len(samples), device=DEVICE)
        i = shuffled[step % (len(samples) // batch) * batch:][:batch]
        for group in adam.param_groups:                 # 学习率：开头慢慢升上去，然后逐渐降到接近 0
            group['lr'] = lr * min(1, (step + 1) / 300) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        loss = loss_of(net, reader(board[i].long()), threats[i], target[i], best[i], result[i], known[i])
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
        with torch.no_grad():
            net.lines.clamp_(-1.98, 1.98)
        total += loss.detach()
        if (step + 1) % max(1, steps // 10) == 0:
            print(f'第 {step + 1}/{steps} 步，平均损失 {float(total) / max(1, steps // 10):.4f}，{time.time() - began:.0f} 秒', flush=True)
            total = 0.0


@torch.no_grad()
def report(net, reader, samples):
    """用没练过的样本考一考：打分误差、第一个就猜中最佳着法的比例"""
    net.eval()
    extra, hit, count = 0.0, 0, 0
    for i in range(0, len(samples), 4096):
        s = samples[i:i + 4096]
        seen = reader(on_device(s['board']))
        score, order, _ = net(seen, on_device(s['threats']))
        y = torch.sigmoid(on_device(s['score'].clip(-20000, 20000), np.float32) / SCORE_UNIT)
        floor = -(torch.xlogy(y, y) + torch.xlogy(1 - y, 1 - y)).sum()
        extra += float(F.binary_cross_entropy_with_logits(score, y, reduction='sum') - floor)
        hit += int((order.masked_fill(~seen[5], -1e9).argmax(1) == on_device(s['best'])).sum())
        count += len(s)
    print(f'考试 {count} 个局面：打分误差（KL）{extra / count:.4f}，首选着法猜中 {100 * hit / count:.1f}%')
    net.train()


# ---------------- 第四步：换成整数，写成程序里 Weights 的格式 ----------------
@torch.no_grad()
def export(net, path):
    """小数全部放大后取整：程序里只做整数运算，又快又不会因为机器不同而有差别"""
    net = net.to('cpu').eval()
    unit, one = 340, 1 << 20                            # 340 分 = 胜算比翻 e 倍；ONE 表示 1.0

    def small(x, scale):                                # 16 位整数
        return np.clip(np.round(x.numpy() * scale), -32767, 32767).astype('<i2').tobytes()

    def big(x, scale):                                  # 32 位整数
        return np.round(np.ascontiguousarray(x.numpy()) * scale).astype('<i4').tobytes()

    def paired(x, scale):                               # [输入][输出] → [两个输入一组][输出][组内第几个]
        return small(x.reshape(len(x) // 2, 2, -1).transpose(1, 2).contiguous(), scale)

    part, part_bias = net.part.plain()
    hidden, hidden_bias = net.hidden.plain()
    part, hidden = part.T / (64 * 8), hidden.T.clone()
    hidden[:2 * K] /= 64 * 16
    hidden[2 * K:] *= 2 / PARTS / 1024
    pieces = [
        small(net.table_mine[:330], unit * 16), small(net.table_yours[:330], unit * 16), small(net.table_threat, unit),
        small(net.order_mine[:330] - net.order_mine[0], 512), small(net.order_yours[:330] - net.order_yours[0], 512),
        small(net.start, 64), small(net.out.weight[0], unit),
        paired(part, one), paired(hidden, one), paired(net.order_shift.weight.T, 512),
        big(part_bias, one), big(hidden_bias, one), big(net.order, 512 * 4096), big(net.out.bias, unit * 4096),
        np.clip(np.round(net.line_table().numpy() * 64), -127, 127).astype('i1').tobytes(),
    ]
    with open(path, 'wb') as f:
        f.write(b''.join(pieces))
    print('写好', path, sum(map(len, pieces)), '字节')


def main():
    parser = argparse.ArgumentParser(description='训练 r41 的小神经网络')
    parser.add_argument('output', help='导出的权重文件，例如 net.bin')
    parser.add_argument('samples', nargs='*', help='样本文件')
    parser.add_argument('--init', help='接着上一代的 .pt 继续练')
    parser.add_argument('--save', help='把这一代存成 .pt，下一代可以接着练')
    parser.add_argument('--epochs', type=float, default=5)
    parser.add_argument('--lr', type=float, default=0.003)
    args = parser.parse_args()

    net = Net().to(DEVICE)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=DEVICE))
    if args.samples:
        samples = np.concatenate([np.fromfile(f, SAMPLE) for f in args.samples])
        samples = samples[np.random.default_rng(1).permutation(len(samples))]
        exam, samples = samples[:32768], samples[32768:]
        reader = Reader()
        print(f'练习 {len(samples)} 个局面，另留 {len(exam)} 个不练、只用来考试')
        report(net, reader, exam)
        train(net, reader, samples, args.epochs, args.lr)
        report(net, reader, exam)
    if args.save:
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, args.save)
    export(net, args.output)


if __name__ == '__main__':
    main()
