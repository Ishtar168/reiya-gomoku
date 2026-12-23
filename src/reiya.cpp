// Reiya: a 12x12 free-style Gomoku engine (five or more in a row wins).
// Final project for the course "High-Level Language Programming", Tongji University, 2026.
//
// PUBLIC EDITION. The trained network is in net.bin, read from the working directory (or from the
// path in the environment variable NET). If it is missing, only the pattern table is used.
// The opening data and the opponent-specific lines are not included; see README.md.
//
// Protocol: START / PLACE / TURN / END on standard input, 2 s per move, 90 s per game.
// Order of decisions in think(): immediate win or block; opening data (empty here); exact endgame;
// four-threat search (VCF); four-and-three search (VCT); iterative-deepening alpha-beta (PVS)
// with evaluation = pattern table + small neural network; pondering on the opponent's time.
//
// Acknowledgements. The search and board code is our own, but we studied the open-source engine
// Rapfi (GPL-3.0). From it come the "own x2 + opponent x1" ordering ratio, reference values for
// MOVE_SCORE, the functional form of the reduction and move-count formulas, and the general idea of
// "line-pattern lookup + small network". Also borrowed as ideas: pattern-combination evaluation,
// four-three defence, a 13-level point classification, static double-threat wins, shallow pruning,
// internal iterative reduction, singular extension. Incremental networks (NNUE), evaluation
// correction and extra reduction at expected cut nodes follow public chess-engine practice.
// The program was developed with AI assistance. Remaining comments are in Chinese.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3")                 // 只开 -O2 编译时，这一行让编译器用上向量化
#endif
#include <unordered_map>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <random>
#include <poll.h>
#include <unistd.h>
using namespace std;

// ================= 常量与全局状态 =================
enum { NONE = 0, SLEEP2, LIVE2, SLEEP3, LIVE3, FOUR, LIVE4, FIVE };
const int N = 12;
const int DX[4] = {0, 1, 1, 1}, DY[4] = {1, 0, 1, -1};
const int WIN = 100000000;          // 必胜分
const int MATE = WIN - 1000;        // 超过它就算"已分胜负"

const bool   PONDER      = true;    // 是否在对方思考时后台计算
const double STEP_CAP    = 1.75;    // 每步最多用时（上限 2 秒；延长时最多 STEP_CAP+0.1=1.85 秒）
const double GAME_BUDGET = 82.0;    // 每局计划用时，含后台思考（上限 90 秒，留余量）
const double PONDER_CAP  = 20.0;    // 每局后台思考的总上限（秒），算在 GAME_BUDGET 里

int ME = 1, OP = 2;
int B[N][N];                        // 0 空 1 黑 2 白
unsigned long long Z[N][N][3], ZSIDE;      // Zobrist 哈希用的随机数

// ---- 计时 ----
chrono::steady_clock::time_point T0;
double hardDeadline = 1.0, subDeadline = 1.0;
bool stopFlag = false;              // 时间到 / 有新输入，所有搜索立刻退出
bool pondering = false;
long long nodes = 0;

double elapsed() { return chrono::duration<double>(chrono::steady_clock::now() - T0).count(); }
bool inside(int x, int y) { return x >= 0 && x < N && y >= 0 && y < N; }

// ================= 输入（自己做缓冲，才能"偷看"有没有新指令）=================
string inbuf;
double firstWait = -1;              // 执白时，从答完 OK 到黑方首手送达的毫秒数；-1 表示没有量到
bool inputReady() {
    if (inbuf.find('\n') != string::npos) return true;
    pollfd p; p.fd = 0; p.events = POLLIN; p.revents = 0;
    return poll(&p, 1, 0) > 0;
}
bool readLine(string &s) {
    while (true) {
        size_t pos = inbuf.find('\n');
        if (pos != string::npos) { s = inbuf.substr(0, pos); inbuf.erase(0, pos + 1); return true; }
        char buf[4096];
        ssize_t n = read(0, buf, sizeof buf);
        if (n <= 0) {
            if (!inbuf.empty()) { s = inbuf; inbuf.clear(); return true; }
            return false;
        }
        inbuf.append(buf, n);
    }
}

// 每 256 个节点检查一次时间（以及后台思考时有没有新指令）
bool stopCheck() {
    if (stopFlag) return true;
    if ((++nodes & 255) == 0) {
        if (elapsed() > subDeadline) stopFlag = true;
        else if (pondering && inputReady()) stopFlag = true;
    }
    return stopFlag;
}

// ================= 棋型识别（9 格窗口查表）=================
signed char memo[19683];            // 3^9 种 9 格棋型的分类结果

// a[0..8]，中心 a[4] 为己方，0 空 1 己 2 阻挡
int runThroughCenter(int *a) {
    int l = 4, r = 4;
    while (l > 0 && a[l - 1] == 1) l--;
    while (r < 8 && a[r + 1] == 1) r++;
    return r - l + 1;
}

int classify(int *a) {
    int code = 0;
    for (int i = 8; i >= 0; i--) code = code * 3 + a[i];
    if (memo[code] >= 0) return memo[code];
    int res = NONE;
    if (runThroughCenter(a) >= 5) res = FIVE;
    else {
        // 再下一子能成五的点数：2 个以上是活四，1 个是冲四
        int fivePts = 0;
        for (int e = 0; e < 9; e++)
            if (a[e] == 0) { a[e] = 1; if (runThroughCenter(a) >= 5) fivePts++; a[e] = 0; }
        if (fivePts >= 2) res = LIVE4;
        else if (fivePts == 1) res = FOUR;
        else {
            // 再下一子能变成什么，就降一级
            bool L3 = 0, S3 = 0, L2 = 0, S2 = 0;
            for (int e = 0; e < 9; e++)
                if (a[e] == 0) {
                    a[e] = 1; int t = classify(a); a[e] = 0;
                    if (t == LIVE4) L3 = 1; else if (t == FOUR) S3 = 1;
                    else if (t == LIVE3) L2 = 1; else if (t == SLEEP3) S2 = 1;
                }
            res = L3 ? LIVE3 : S3 ? SLEEP3 : L2 ? LIVE2 : S2 ? SLEEP2 : NONE;
        }
    }
    memo[code] = res;
    return res;
}

// ================= 单点信息：由四个方向的棋型合成 =================
// 1) 落子价值（着法排序用）：每个方向的棋型查一个分，四个方向相加。数值参考了开源引擎 Rapfi（GPL-3.0）
//    内置配置里的经典评估参数，按自己的 8 种棋型重新对应。"自己的分 ×2 + 对方的分 ×1"，即进攻比防守重要一倍。
//                         NONE SLEEP2 LIVE2 SLEEP3 LIVE3 FOUR LIVE4 FIVE
const int MOVE_SCORE[8] = {0,   2,     6,    9,     17,   30,  100,  500};

// 2) 局面评估（自己训练的表）：
//    每个空点四个方向的棋型排序后共 330 种组合，每种组合查一个分，全盘相加。
//    同一种棋型属于马上要走的一方还是等着走的一方，价值不同，所以分两张表（mine 和 yours）。
//    数值和下面的小神经网络一起训练，存在同一份权重里。约 340 分相当于胜算比翻 e 倍。
// ================= 小神经网络 =================
// 一个网络、两个输出：给局面打分，给着法排序。权重由自己用 12 路局面训练，训练程序见随附的"训练网络"文件夹。
//   1. 每个空点沿四个方向各看左右 4 格，得到一个"线形编号"（左右翻转算同一种，共 7381 种）；
//   2. 每种线形对应一小串整数（查表），四个方向相加，再截到 0~UNIT，就是这个点的特征。黑白两个视角各 K 个数；
//   3. 打分：棋盘分成 PARTS 块，每块空点的特征各自相加，先过一小层（M 个神经元，看出"这一块里同时有什么"），
//      各块的结果相加，再和全盘的特征和一起过一层 H 个神经元，得到一个修正值，加在棋型打分表上；
//   4. 排序：每个候选点的特征乘一组权重，加上棋型组合的分。权重会随第 3 步的神经元略有变化。
// 提速：落一子只影响周围至多 32 个点，每点只有一个方向变化，所以只改这些点；
//       而且只在真正要打分时才追上棋盘（catchUp），算杀时完全不碰网络。
#if defined(__SSE2__)
#include <emmintrin.h>
#else
#include <arm_neon.h>
#endif
// Base85：每 5 个字符还原 4 个字节，字符从 '#' 起连续取 85 个。开局库和小网络的数据都这样存。
vector<unsigned char> decode85(const char *s, size_t bytes) {
    vector<unsigned char> out;
    out.reserve(bytes + 4);
    while (out.size() < bytes) {
        unsigned v = 0;
        for (int i = 0; i < 5; ++i) v = v*85 + unsigned(*s++ - '#');
        for (int shift = 24; shift >= 0; shift -= 8) out.push_back((unsigned char)(v >> shift));
    }
    out.resize(bytes);
    return out;
}

namespace Net {
constexpr int K = 24, H = 32, M = 8, SPLIT = 2, PARTS = SPLIT * SPLIT, ROWS = 7381, UNIT = 64;
constexpr int VEC = 2 * K / 8, CELLS = N * N;
typedef short Vec __attribute__((vector_size(16)));    // 8 个 16 位整数一起算
typedef int Wide __attribute__((vector_size(16)));     // 4 个 32 位整数一起算
#if defined(__SSE2__)
inline Vec clip(Vec a) { return (Vec)_mm_min_epi16(_mm_max_epi16((__m128i)a, _mm_setzero_si128()), _mm_set1_epi16(UNIT)); }
inline Wide pairSum(Vec a, Vec b) { return (Wide)_mm_madd_epi16((__m128i)a, (__m128i)b); }   // a0*b0+a1*b1, a2*b2+a3*b3, ...
#else
inline Vec clip(Vec a) { return (Vec)vminq_s16(vmaxq_s16((int16x8_t)a, vdupq_n_s16(0)), vdupq_n_s16(UNIT)); }
inline Wide pairSum(Vec a, Vec b) {
    const int16x8_t x = (int16x8_t)a, y = (int16x8_t)b;
    return (Wide)vpaddq_s32(vmull_s16(vget_low_s16(x), vget_low_s16(y)), vmull_high_s16(x, y));
}
#endif

// ---- 权重（按这个顺序存放）----
// 全部是整数：ONE 表示 1.0。每层的输入两个一组，权重也按组排好：[组][输出 j][组内第几个]
constexpr int ONE = 1 << 20, HIDDEN = 12, PART = 10;   // 神经元的值截到 0~1 后，分别保留 12 位、10 位
struct Weights {
    short mine[330], yours[330], threat[512];          // 棋型打分表：自己走 / 对方走时每种组合的分，威胁分
    short orderMine[330], orderYours[330];             // 排序用的棋型组合分，512 = 1 个 logit
    short bias[K], out[H];                             // 点特征的起始值；打分的输出权重
    short part[K][M][2], in[K + M / 2][H][2], orderBy[H / 2][2 * K][2];   // 分块层、打分层、排序权重随神经元变化的部分
    int partBias[M], inBias[H], order[2 * K], outBias; // 各层的偏置（order 是排序权重的固定部分）
    signed char row[ROWS][K];                          // 线形表
} w;
// 一层神经元：sum[j] = 偏置[j] + Σ 输入[k]·权重[k][j]
template <int IN, int OUT>
void layer(const short *input, const short (&weight)[IN / 2][OUT][2], const int (&bias)[OUT], int *sum) {
    Wide s[OUT / 4];
    memcpy(s, bias, sizeof s);
    for (int k = 0; k < IN / 2; k++) {
        int two;
        memcpy(&two, input + 2 * k, sizeof two);
        const Vec x = (Vec)Wide{two, two, two, two};
        for (int j = 0; j < OUT / 4; j++) { Vec row; memcpy(&row, weight[k][4 * j], sizeof row); s[j] += pairSum(x, row); }
    }
    memcpy(sum, s, sizeof s);
}
int keep(int v, int bits) { return max(0, min(v, ONE)) >> (20 - bits); }   // 截到 0~1，留 bits 位
} // namespace Net
// ---- 单点威胁细分（13 级，思路参考 Rapfi 的 Pattern4 分类，由我们的 8 种棋型重新推出）----
// 下在这个点之后四个方向合起来是什么：数字越大越强。
//   P_FLEX2 活二  P_BLOCK3 眠三  P_FLEX2_2X 双活二  P_BLOCK3_PLUS 眠三+眠三/活二
//   P_FLEX3 活三  P_FLEX3_PLUS 活三+眠三/活二  P_FLEX3_2X 双活三
//   P_BLOCK4 冲四  P_BLOCK4_PLUS 冲四+眠三/活二  P_BLOCK4_FLEX3 四三  P_FLEX4 活四/双四  P_FIVE 成五
// 其中"双活二、眠三+、活三+、冲四+"是"潜在双威胁点"：下完后下一手就能走出双威胁。
enum { P_NONE, P_FLEX2, P_BLOCK3, P_FLEX2_2X, P_BLOCK3_PLUS, P_FLEX3, P_FLEX3_PLUS, P_FLEX3_2X,
       P_BLOCK4, P_BLOCK4_PLUS, P_BLOCK4_FLEX3, P_FLEX4, P_FIVE };
int pattern4Of(const int *cnt) {
    int f2 = cnt[LIVE2], b3 = cnt[SLEEP3], f3 = cnt[LIVE3], b4 = cnt[FOUR];
    if (cnt[FIVE]) return P_FIVE;
    if (cnt[LIVE4] || b4 >= 2) return P_FLEX4;
    if (b4) return f3 ? P_BLOCK4_FLEX3 : (b3 || f2) ? P_BLOCK4_PLUS : P_BLOCK4;
    if (f3) return f3 >= 2 ? P_FLEX3_2X : (b3 || f2) ? P_FLEX3_PLUS : P_FLEX3;
    if (b3 && (b3 >= 2 || f2)) return P_BLOCK3_PLUS;
    if (f2 >= 2) return P_FLEX2_2X;
    if (b3) return P_BLOCK3;
    if (f2) return P_FLEX2;
    return P_NONE;
}
// 潜在双威胁点在着法排序里的额外加分（只用于排序，不做剪枝）
int potentialBonus(int p4) {
    switch (p4) {
    case P_BLOCK4_PLUS: return 40;
    case P_FLEX3_PLUS:  return 35;
    case P_BLOCK3_PLUS: return 15;
    case P_FLEX2_2X:    return 12;
    default:            return 0;
    }
}

// 四个方向棋型的组合只有 8^4=4096 种，提前把每种组合的结果算好存表
struct CellInfo { signed char L; unsigned char P; int S; short orderMine, orderYours; };   // 威胁级别、组合棋型、候选点粗排的分、排序网络用的分（自己下/防对方）
CellInfo CT[4096];
// 落子时要反复用的三样单独存，省得每次去翻上面的大表：
long long gainOf[4096];                    // 两种评估值拼成一个 64 位整数（低 32 位 mine，高 32 位 yours），一次加减同时更新两个
unsigned char kindOf[4096];                // 威胁种类 = 级别 L + 8×能不能成活三
unsigned long long tallyOf[16];            // 每个种类对计数器的贡献：第 L 个字节加 1，能成活三时第 6 个字节再加 1
void initCellTable() {
    for (int k = 0; k < 16; k++) tallyOf[k] = 1ULL << 8 * (k & 7) | (unsigned long long)(k >> 3) << 48;
    int rank[8][8][8][8], n = 0;
    for (int a = 0; a < 8; a++) for (int b = a; b < 8; b++) for (int c = b; c < 8; c++) for (int d = c; d < 8; d++) rank[a][b][c][d] = n++;
    for (int key = 0; key < 4096; key++) {
        int t[4], cnt[8] = {0};
        for (int d = 0; d < 4; d++) { t[d] = (key >> (3 * d)) & 7; cnt[t[d]]++; }
        int L, S;
        // 有直接威胁的点（成五、活四/双四、四三、双活三）给极大的分，保证排在最前
        if (cnt[FIVE]) { L = 5; S = 10000000; }
        else if (cnt[LIVE4] || cnt[FOUR] >= 2) { L = 4; S = 1000000; }
        else if (cnt[FOUR] && cnt[LIVE3]) { L = 3; S = 500000; }
        else if (cnt[LIVE3] >= 2) { L = 2; S = 100000; }
        else {
            L = cnt[FOUR] ? 1 : 0;
            S = 0;
            for (int d = 0; d < 4; d++) S += MOVE_SCORE[t[d]];
            S += potentialBonus(pattern4Of(cnt));
        }
        sort(t, t + 4);
        const int r = rank[t[0]][t[1]][t[2]][t[3]];
        CT[key] = {(signed char)L, (unsigned char)pattern4Of(cnt), S, Net::w.orderMine[r], Net::w.orderYours[r]};
        gainOf[key] = Net::w.mine[r] + Net::w.yours[r] * (1LL << 32);
        kindOf[key] = (unsigned char)(L | (cnt[LIVE3] > 0) << 3);
    }
}

// ================= 增量棋盘=================
// 落一子只影响四条线上左右各 4 格：
//   1. 每条线存成一个 64 位整数，每格 2 位（0 空 1 黑 2 白 3 棋盘外，两头各垫 4 格），落子只改四条线；
//   2. 邻点左右各 4 格的编码从线上移位取出，查一次表同时得到黑白双方的棋型，没变的邻点直接跳过；
//   3. 落子时把改动记进日志，提子按日志恢复，不再重算；
//   4. 每种级别的空点各用一张 144 位的位图记录，找点和枚举不再扫全盘。
// 空点编号 id = x*N+y。
struct Mask {
    unsigned long long w[3] = {};
    bool has(int i) const { return w[i >> 6] >> (i & 63) & 1; }
    void flip(int i) { w[i >> 6] ^= 1ULL << (i & 63); }
    Mask operator|(const Mask &o) const { Mask r; for (int k = 0; k < 3; k++) r.w[k] = w[k] | o.w[k]; return r; }
};
template <class F> void each(const Mask &m, F f) {             // 按编号从小到大枚举
    for (int k = 0; k < 3; k++)
        for (unsigned long long v = m.w[k]; v; v &= v - 1) f(k * 64 + __builtin_ctzll(v));
}

int *const cells = &B[0][0];
unsigned pk[N * N];                        // 空点四个方向的棋型：低 12 位黑方，高 12 位白方，每个方向 3 位
Mask sets[24];                             // sets[c*8+L]：c 方级别为 L 的空点（L=1..5）；sets[c*8+6]：c 方能成活三的空点
Mask around[N * N];                        // 每点周围 5×5 的范围
Mask empties;                              // 全部空点
struct Tally {                             // 随落子变化的统计量，提子时整体恢复
    long long ev[3];                       // 全盘评估值，两个数拼在一起：这一方正要走时用 mine（低 32 位），等对方走时用 yours（高 32 位）
    union { unsigned long long counts[3]; unsigned char cntLvl[3][8]; };   // cntLvl[c][L]：c 方各级别的空点数；cntLvl[c][THREE]：能成活三的空点数
    Mask nearby;                           // 周围 5×5 内有子的点（用来生成候选点）
    unsigned long long H;                  // Zobrist 哈希
    unsigned short changes, flips;         // 两份日志的长度
} now, saved[N * N + 1];
int placed = 0;
short trail[N * N + 1];                    // 依次落下的每一手：点编号*4+颜色（小网络用它追上棋盘）
int untouched = 0;                         // 网络上次对齐以后，前多少手没有变过
unsigned long long corner[4];              // 棋盘四角（各 6×6）各自的哈希，用来记住"这一角总被高估还是低估"
unsigned char (&cntLvl)[3][8] = now.cntLvl;
const int THREE = 6;
int lowHalf(long long v) { return int(v); }                          // 拆开拼在一起的两个评估值
int highHalf(long long v) { return int((v - int(v)) >> 32); }
unsigned long long &H = now.H;
unsigned changeLog[N * N * 33], flipLog[N * N * 200];
const Mask &spots(int c, int L) { return sets[c * 8 + L]; }
const Mask &threes(int c) { return sets[c * 8 + 6]; }
const CellInfo &info(int c, int id) { return CT[pk[id] >> (c == 2 ? 12 : 0) & 4095]; }   // 只对空点有意义

unsigned long long lines[4 * (2 * N - 1)];
unsigned char PT[65536];                   // 左右各 4 格的编码 → 落在中心后的棋型：低 3 位黑方，高 3 位白方
struct Nb { unsigned char id, line, at, s, slot; };   // 邻点编号、所在的线、邻点窗口的位移、方向*3、邻点在中心窗口里的位移
Nb nbList[N * N][32];
int nbCount[N * N];
unsigned char lineOf[N * N][4], atOf[N * N][4];
int window(int line, int at) {             // 取出某点左右各 4 格的内容，共 16 位
    unsigned v = unsigned(lines[line] >> at);
    return (v & 255) | (v >> 2 & 0xFF00);
}
int slotOf(int k) { return k < 0 ? k + 4 : k + 3; }   // k=-4..-1,1..4 → 0..7
void initTables() {
    for (int key = 0; key < 65536; key++) {
        PT[key] = 0;
        for (int c = 1; c <= 2; c++) {
            int a[9];
            a[4] = 1;
            for (int k = -4; k <= 4; k++) {
                if (k == 0) continue;
                int v = (key >> (2 * slotOf(k))) & 3;
                a[k + 4] = v == 0 ? 0 : v == c ? 1 : 2;
            }
            PT[key] |= (unsigned char)(classify(a) << (3 * (c - 1)));
        }
    }
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++) {
            const int id = x * N + y, which[4] = {x, y, x - y + N - 1, x + y};
            for (int d = 0; d < 4; d++) {
                lineOf[id][d] = (unsigned char)(d * (2 * N - 1) + which[d]);
                atOf[id][d] = (unsigned char)(2 * (d == 0 ? y : x));
                for (int k = -4; k <= 4; k++) {
                    int nx = x + k * DX[d], ny = y + k * DY[d];
                    if (k == 0 || !inside(nx, ny)) continue;
                    nbList[id][nbCount[id]++] = {(unsigned char)(nx * N + ny), lineOf[id][d],
                                                 (unsigned char)(atOf[id][d] + 2 * k), (unsigned char)(3 * d),
                                                 (unsigned char)(2 * slotOf(k))};
                }
            }
            for (int i = max(0, x - 2); i <= min(N - 1, x + 2); i++)
                for (int j = max(0, y - 2); j <= min(N - 1, y + 2); j++) around[id].flip(i * N + j);
        }
}

void flipSpot(int set, int id) { sets[set].flip(id); flipLog[now.flips++] = unsigned(set << 8 | id); }
// c 方在空点 id 的威胁种类从 a 变成 b：改计数器和位图
void changeKind(int c, int id, int a, int b) {
    now.counts[c] += tallyOf[b] - tallyOf[a];
    if ((a ^ b) & 7) {
        if (a & 7) flipSpot(c * 8 + (a & 7), id);
        if (b & 7) flipSpot(c * 8 + (b & 7), id);
    }
    if ((a ^ b) & 8) flipSpot(c * 8 + 6, id);
}
void place(int x, int y, int c) {
    const int id = x * N + y;
    trail[placed] = short(id * 4 + c);
    saved[placed++] = now;
    for (int side = 1; side <= 2; side++) {                    // 这个点不再是空点，从统计里减掉
        const int key = pk[id] >> (side == 2 ? 12 : 0) & 4095, a = kindOf[key];
        now.ev[side] -= gainOf[key];
        now.counts[side] -= tallyOf[a];
        if (a & 7) flipSpot(side * 8 + (a & 7), id);
        if (a & 8) flipSpot(side * 8 + 6, id);
    }
    cells[id] = c;
    empties.flip(id);
    H ^= Z[x][y][c];
    corner[x / 6 * 2 + y / 6] ^= Z[x][y][c];
    for (int k = 0; k < 3; k++) now.nearby.w[k] |= around[id].w[k];
    for (int d = 0; d < 4; d++) lines[lineOf[id][d]] ^= (unsigned long long)c << (atOf[id][d] + 8);
    // 先不带分支地挑出棋型真正变了的空邻点，再逐个更新
    struct { int id; unsigned old, next; } hit[33];
    int n = 0;
    for (const Nb *p = nbList[id], *e = p + nbCount[id]; p != e; ++p) {
        const unsigned t = PT[window(p->line, p->at)], old = pk[p->id];
        const unsigned next = (old & ~(0x7007u << p->s)) | ((t & 7) | (t & 56) << 9) << p->s;
        hit[n] = {p->id, old, next};
        n += (next != old) & !cells[p->id];
    }
    long long black = now.ev[1], white = now.ev[2];
    for (int i = 0; i < n; i++) {
        const unsigned at = hit[i].id, old = hit[i].old, next = hit[i].next;
        const unsigned a = old & 4095, b = next & 4095, p = old >> 12, q = next >> 12;
        changeLog[now.changes++] = old << 8 | at;
        pk[at] = next;
        black += gainOf[b] - gainOf[a];
        white += gainOf[q] - gainOf[p];
        if (kindOf[a] != kindOf[b]) changeKind(1, at, kindOf[a], kindOf[b]);
        if (kindOf[p] != kindOf[q]) changeKind(2, at, kindOf[p], kindOf[q]);
    }
    now.ev[1] = black;
    now.ev[2] = white;
}
void undo(int x, int y) {                                      // 只能按落子的相反顺序提子
    const int id = x * N + y, c = cells[id];
    const Tally &s = saved[--placed];
    if (placed < untouched) untouched = placed;
    for (int i = now.changes; i-- > s.changes;) pk[changeLog[i] & 255] = changeLog[i] >> 8;
    for (int i = now.flips; i-- > s.flips;) sets[flipLog[i] >> 8].flip(flipLog[i] & 255);
    for (int d = 0; d < 4; d++) lines[lineOf[id][d]] ^= (unsigned long long)c << (atOf[id][d] + 8);
    cells[id] = 0;
    empties.flip(id);
    corner[x / 6 * 2 + y / 6] ^= Z[x][y][c];
    now = s;
}

namespace Net {
struct Row { Vec v[VEC]; };                            // 前 K 个数是黑方视角，后 K 个数是白方视角
Row table[ROWS], start, sum[CELLS];                    // 线形表、起始值、每点四个方向之和
struct Parts { Row r[PARTS]; } total[CELLS + 1];       // 每一手之后，各块的特征累加值
unsigned short rowOf[65536];                           // 左右各 4 格的编码 → 线形编号
unsigned long long line[4 * (2 * N - 1)];              // 网络自己的一份棋盘，可能落后于真正的棋盘
bool full[CELLS];
unsigned char partOf[CELLS];                           // 每个点属于哪一块
int applied = 0;                                       // 网络跟到了第几手
short done[CELLS + 1];                                 // 网络已经落下的每一手：点编号*4+颜色
struct Change { Row old; int id; } changes[CELLS + 1][32];   // 每一手改动过的点和它原来的值
int changeCount[CELLS + 1];
short hidden[H];                                       // 最近一次打分时各神经元的值（12 位）
unsigned long long valued = 0;                         // 最近一次打分的局面（哈希和走棋方）
Vec aimed[VEC];                                        // 当前局面的排序权重

void initTables() {
    // 一侧 4 格由近到远：0 空 1 己 2 对方 3 棋盘外（出界以后全是出界），共 121 种，按字典序编号
    short sideOf[256], swapped[121];
    int n = 0, valid[121];
    for (int s = 0; s < 256; s++) {
        const int a = s >> 6, b = s >> 4 & 3, c = s >> 2 & 3, d = s & 3;
        const bool ok = (a != 3 || b == 3) && (b != 3 || c == 3) && (c != 3 || d == 3);
        if (ok) valid[n] = s;
        sideOf[s] = short(ok ? n++ : 0);
    }
    auto other = [](int s) { int r = 0; for (int k = 0; k < 8; k += 2) { int v = s >> k & 3; r |= (v == 1 ? 2 : v == 2 ? 1 : v) << k; } return r; };
    auto pairOf = [](int a, int b) { if (a > b) swap(a, b); return a * 121 - a * (a - 1) / 2 + b - a; };
    for (int i = 0; i < 121; i++) swapped[i] = sideOf[other(valid[i])];
    for (int key = 0; key < 65536; key++) {            // 编码里第 0~3 格是左侧由远到近，第 4~7 格是右侧由近到远
        const int left = key & 255, r = key >> 8;
        const int right = (r & 3) << 6 | (r >> 2 & 3) << 4 | (r >> 4 & 3) << 2 | r >> 6;
        rowOf[key] = (unsigned short)pairOf(sideOf[left], sideOf[right]);
    }
    auto fill = [](Row &r, const signed char *black, const signed char *white) {
        short v[2 * K];
        for (int k = 0; k < K; k++) { v[k] = black[k]; v[K + k] = white[k]; }
        memcpy(&r, v, sizeof r);
    };
    for (int a = 0; a < 121; a++)
        for (int b = a; b < 121; b++) fill(table[pairOf(a, b)], w.row[pairOf(a, b)], w.row[pairOf(swapped[a], swapped[b])]);
    short v[2 * K];
    for (int k = 0; k < K; k++) v[k] = v[K + k] = w.bias[k];
    memcpy(&start, v, sizeof start);
}

int look(int l, int at) { unsigned v = unsigned(line[l] >> at); return (v & 255) | (v >> 2 & 0xFF00); }
void reset() {                                         // 空棋盘
    applied = 0;
    memcpy(line, lines, sizeof line);
    memset(full, 0, sizeof full);
    total[0] = Parts();
    for (int id = 0; id < CELLS; id++) {
        sum[id] = start;
        partOf[id] = (unsigned char)(id / N * SPLIT / N * SPLIT + id % N * SPLIT / N);
        for (int v = 0; v < VEC; v++) {
            for (int d = 0; d < 4; d++) sum[id].v[v] += table[rowOf[look(lineOf[id][d], atOf[id][d])]].v[v];
            total[0].r[partOf[id]].v[v] += clip(sum[id].v[v]);
        }
    }
}
void forward(int move) {                               // 网络落一子
    const int id = move >> 2, c = move & 3;
    Parts &t = total[applied + 1];
    t = total[applied];
    for (int v = 0; v < VEC; v++) t.r[partOf[id]].v[v] -= clip(sum[id].v[v]);
    full[id] = true;
    Change *log = changes[applied];
    int n = 0;
    for (const Nb *p = nbList[id], *e = p + nbCount[id]; p != e; ++p) {
        if (full[p->id]) continue;
        const int key = look(p->line, p->at);
        const Row &a = table[rowOf[key]], &b = table[rowOf[key | c << (14 - p->slot)]];
        Row &s = sum[p->id], &part = t.r[partOf[p->id]];
        log[n].old = s;
        log[n++].id = p->id;
        for (int v = 0; v < VEC; v++) {
            const Vec old = s.v[v], next = old + b.v[v] - a.v[v];
            s.v[v] = next;
            part.v[v] += clip(next) - clip(old);
        }
    }
    for (int d = 0; d < 4; d++) line[lineOf[id][d]] ^= (unsigned long long)c << (atOf[id][d] + 8);
    done[applied] = short(move);
    changeCount[applied] = n;
    ++applied;
}
void back() {                                          // 网络提掉最后一子
    const int move = done[--applied], id = move >> 2;
    for (int i = changeCount[applied]; i-- > 0;) sum[changes[applied][i].id] = changes[applied][i].old;
    for (int d = 0; d < 4; d++) line[lineOf[id][d]] ^= (unsigned long long)(move & 3) << (atOf[id][d] + 8);
    full[id] = false;
}
void catchUp() {                                       // 和真正的棋盘对齐：退到上次以来没动过的那一手，再补上新的
    const int keep = min(applied, untouched);
    while (applied > keep) back();
    while (applied < placed) forward(trail[applied]);
    untouched = placed;
}

// 把两个视角换个顺序：走棋方的 K 个数排在前面
void mineFirst(const void *from, int side, short *to) {
    const short *v = (const short *)from;
    memcpy(to, v + (side == 1 ? 0 : K), K * sizeof(short));
    memcpy(to + K, v + (side == 1 ? K : 0), K * sizeof(short));
}
int value(int side) {                                  // 打分修正值，轮到 side 走
    catchUp();
    valued = now.H * 4 + side;
    short all[2 * K + M] = {};                         // 全盘特征和，最后 M 个是各块小层的和
    for (const Row &r : total[applied].r) {
        short in[2 * K];
        int h[M];
        mineFirst(&r, side, in);
        for (int k = 0; k < 2 * K; k++) all[k] += in[k];
        layer<2 * K, M>(in, w.part, w.partBias, h);
        for (int j = 0; j < M; j++) all[2 * K + j] += keep(h[j], PART);
    }
    int h[H], v = w.outBias;
    layer<2 * K + M, H>(all, w.in, w.inBias, h);
    for (int j = 0; j < H; j++) { hidden[j] = short(keep(h[j], HIDDEN)); v += hidden[j] * w.out[j]; }
    return v >> HIDDEN;
}
void aim(int side) {                                   // 按当前局面算出排序权重
    if (valued != now.H * 4 + side) value(side);
    int t[2 * K];
    short s[2 * K];
    layer<H, 2 * K>(hidden, w.orderBy, w.order, t);
    for (int k = 0; k < 2 * K; k++) s[k] = short(max(-32767, min(32767, t[k] >> HIDDEN)));
    mineFirst(s, side, (short *)aimed);
}
int order(int id) {                                    // 空点 id 的排序分（512 = 1 个 logit），不含棋型组合分
    Wide t = {};
    for (int v = 0; v < VEC; v++) t += pairSum(clip(sum[id].v[v]), aimed[v]);
    return (t[0] + t[1] + t[2] + t[3]) >> 4;
}
void load() {                                          // 没有 net.bin 就全用 0，只靠棋型打分表
    FILE *f = fopen(getenv("NET") ? getenv("NET") : "net.bin", "rb");
    const bool ok = f && fread(&w, sizeof w, 1, f) == 1;
    if (f) fclose(f);
    if (!ok) { memset(&w, 0, sizeof w); fprintf(stderr, "net.bin not found: playing with the pattern table only\n"); }
}
} // namespace Net

void resetBoard() {
    memset(B, 0, sizeof B);
    now = Tally();
    placed = 0;
    memset(corner, 0, sizeof corner);
    for (auto &m : sets) m = Mask();
    empties = Mask();
    for (int d = 0; d < 4; d++)
        for (int i = 0; i < 2 * N - 1; i++) {                  // 先全部当作棋盘外，再把盘内的格子清空
            auto &v = lines[d * (2 * N - 1) + i];
            v = ~0ULL;
        }
    for (int id = 0; id < N * N; id++)
        for (int d = 0; d < 4; d++) lines[lineOf[id][d]] &= ~(3ULL << (atOf[id][d] + 8));
    for (int id = 0; id < N * N; id++) {
        empties.flip(id);
        pk[id] = 0;
        for (int d = 0; d < 4; d++) {
            unsigned t = PT[window(lineOf[id][d], atOf[id][d])];
            pk[id] |= ((t & 7) | (t & 56) << 9) << (3 * d);
        }
        for (int c = 1; c <= 2; c++) {
            const int key = pk[id] >> (c == 2 ? 12 : 0) & 4095, a = kindOf[key];
            now.counts[c] += tallyOf[a];
            now.ev[c] += gainOf[key];
            if (a & 7) sets[c * 8 + (a & 7)].flip(id);
            if (a & 8) sets[c * 8 + 6].flip(id);
        }
    }
    untouched = 0;
    Net::reset();
}

// 找一个 c 方级别为 L 的空点；找不到返回 false
bool findLvl(int c, int L, int &rx, int &ry) {
    const Mask &m = spots(c, L);
    for (int k = 0; k < 3; k++)
        if (m.w[k]) { int id = k * 64 + __builtin_ctzll(m.w[k]); rx = id / N; ry = id % N; return true; }
    return false;
}
bool isFourMove(int c, int id) { int L = info(c, id).L; return L == 1 || L == 3; }
// c 方下在 (x,y) 能不能成四（冲四、四三、活四/双四、成五都算）
bool makesFour(int c, int x, int y) { int L = info(c, x * N + y).L; return L == 1 || L >= 3; }

// ================= 双威胁静态判胜（思路参考 Rapfi 的 quickWinCheck）=================
// 轮到 side 走，且双方都没有现成的四、side 也没有活四点时调用。
// 只在"严格成立"的条件下判胜，不去猜：
//   双活三点：对方全盘没有任何能成四的点 → 对方挡住一个三，另一个三变活四，必胜。
//   四三点  ：对方全盘没有成四点，或者对方挡四的那一点自己不成四 → 挡四之后三照样变活四，必胜。
//             （四和三在不同方向上，挡四的点不可能同时破三；对方唯一的翻盘机会是挡四时顺带成四，逐点核实。）
// 返回 true 时 (rx,ry) 是取胜的第一手，5 手内（我-他-我-他-我）成五。
bool staticDoubleThreat(int side, int &rx, int &ry) {
    int opp = 3 - side;
    if (!cntLvl[side][3] && !cntLvl[side][2]) return false;
    bool oppNoFour = cntLvl[opp][1] + cntLvl[opp][3] + cntLvl[opp][4] + cntLvl[opp][5] == 0;
    if (cntLvl[side][3]) {
        if (oppNoFour) return findLvl(side, 3, rx, ry);
        const Mask m = spots(side, 3);
        for (int k = 0; k < 3; k++)
            for (unsigned long long v = m.w[k]; v; v &= v - 1) {
                int id = k * 64 + __builtin_ctzll(v), x = id / N, y = id % N;
                place(x, y, side);
                int bx, by;
                bool win = cntLvl[side][5] == 1 && findLvl(side, 5, bx, by) && !makesFour(opp, bx, by);
                undo(x, y);
                if (win) { rx = x; ry = y; return true; }
            }
    }
    if (cntLvl[side][2] && oppNoFour) return findLvl(side, 2, rx, ry);
    return false;
}

// ================= 简单的固定大小缓存（记录"算过、失败"的局面）=================
// 下标已经含有键的低 20 位，所以把深度塞进键的低 6 位，一次读内存就够。
struct FailCache {
    vector<unsigned long long> slot;
    void init(int bits) { slot.assign(1u << bits, 0); }
    bool failed(unsigned long long k, int d) const {
        unsigned long long v = slot[k & (slot.size() - 1)];
        return !((v ^ k) >> 6) && int(v & 63) > d;
    }
    void store(unsigned long long k, int d) { slot[k & (slot.size() - 1)] = (k & ~63ULL) | unsigned(d + 1); }
};
FailCache vcfCache, vctCache;
unsigned long long sideKey(int c) { return H ^ (c == 2 ? ZSIDE : 0); }

struct Pick { int key, id; };              // 待排序的着法
bool byKey(const Pick &a, const Pick &b) { return a.key > b.key; }

// ================= VCF：只靠连续冲四取胜 =================
// 轮到 atk 走。返回 true 表示 atk 能连续冲四赢，(rx,ry) 是第一手
bool vcf(int atk, int depth, int &rx, int &ry) {
    if (stopCheck()) return false;
    int def = 3 - atk;
    if (cntLvl[atk][5]) return findLvl(atk, 5, rx, ry);
    Pick mv[N * N];
    int n = 0;
    if (cntLvl[def][5]) {
        // 对方有四：只能堵，而且堵的这一手自己也得是冲四才能继续
        if (cntLvl[def][5] >= 2) return false;
        int bx = -1, by = -1;
        // [P0 修复] findLvl 的返回值必须检查：否则万一计数与位图不一致，会用到未初始化的下标。
        if (!findLvl(def, 5, bx, by)) return false;
        int id = bx * N + by, L = info(atk, id).L;
        if (L == 4) { rx = bx; ry = by; return true; }
        if ((L != 1 && L != 3) || depth <= 0) return false;
        mv[n++] = {0, id};
    } else {
        if (cntLvl[atk][4]) return findLvl(atk, 4, rx, ry);   // 活四/双四，挡不住
        if (depth <= 0 || !(cntLvl[atk][1] + cntLvl[atk][3])) return false;
        if (vcfCache.failed(sideKey(atk) ^ 0x9E3779B97F4A7C15ULL, depth)) return false;
        // 四三优先，其余按落子价值排序
        each(spots(atk, 1) | spots(atk, 3), [&](int id) { mv[n++] = {info(atk, id).S, id}; });
        sort(mv, mv + n, byKey);
    }
    for (int i = 0; i < n; i++) {
        int x = mv[i].id / N, y = mv[i].id % N;
        place(x, y, atk);
        int bx, by;
        bool ok = false;
        if (findLvl(atk, 5, bx, by)) {                       // 对方唯一的堵点
            place(bx, by, def);
            int tx, ty;
            ok = vcf(atk, depth - 1, tx, ty);
            undo(bx, by);
        }
        undo(x, y);
        if (ok) { rx = x; ry = y; return true; }
        if (stopFlag) return false;
    }
    if (!cntLvl[def][5]) vcfCache.store(sideKey(atk) ^ 0x9E3779B97F4A7C15ULL, depth);
    return false;
}

// ================= VCT：用"活三 + 冲四"连续进攻取胜 =================
// vctAttack 轮到进攻方：有一步能赢就行（或节点）
// vctDefend 轮到防守方：每一种应法都输才行（与节点）
bool vctDefend(int atk, int depth);

// 对每个威胁点，枚举哪些防守能让它降级。防守方落子只可能削弱敌方棋型，
// 因此扫一遍已有威胁即可。仅在四三为对方最高级别时用 L=3。
// 直接查表模拟一条线的改动，不在整个棋盘上来回落子。
struct DefenseMap {
    unsigned char covered[N*N] = {};
    int required;
    DefenseMap(int atk, int L) : required(cntLvl[atk][L]) {
        if (!required) return;
        const int half = atk == 2 ? 12 : 0, three = atk == 2 ? 3 : 0;
        each(spots(atk, L), [&](int id) {
            ++covered[id];
            const int old = pk[id] >> half & 4095;
            for (int i = 0; i < nbCount[id]; i++) {
                const Nb &p = nbList[id][i];
                if ((old >> p.s & 7) < LIVE3 || cells[p.id]) continue;
                int key = window(p.line, atOf[id][p.s / 3]) | (3 - atk) << p.slot;
                int next = (old & ~(7 << p.s)) | (PT[key] >> three & 7) << p.s;
                if (CT[next].L != L && CT[next].L != 4) ++covered[p.id];
            }
        });
    }
    bool stopsAll(int id) const { return covered[id] == required; }
    // 能同时化解全部威胁的空点，加上 side 方自己的冲四点
    Mask answers(int atk, int L, int side) const {
        Mask m = spots(side, 1) | spots(side, 3);
        auto take = [&](int id) { if (stopsAll(id) && !m.has(id)) m.flip(id); };
        const Mask &t = spots(atk, L);
        for (int k = 0; k < 3; k++)
            if (t.w[k]) {                  // 化解全部威胁的点必然化解第一个威胁，只看它的邻点就够
                int id = k * 64 + __builtin_ctzll(t.w[k]);
                take(id);
                for (int i = 0; i < nbCount[id]; i++) take(nbList[id][i].id);
                break;
            }
        return m;
    }
};

bool vctAttack(int atk, int depth, int &rx, int &ry) {
    if (stopCheck()) return false;
    int def = 3 - atk;
    if (cntLvl[atk][5]) return findLvl(atk, 5, rx, ry);
    if (cntLvl[def][5] >= 2) return false;
    if (cntLvl[def][5] == 1) {                 // 先堵对方的四，堵完轮到对方
        if (depth <= 0) return false;
        int bx = -1, by = -1;
        if (!findLvl(def, 5, bx, by)) return false;
        place(bx, by, atk);
        bool ok = vctDefend(atk, depth - 1);
        undo(bx, by);
        if (ok) { rx = bx; ry = by; }
        return ok;
    }
    if (cntLvl[atk][4]) return findLvl(atk, 4, rx, ry);
    if (staticDoubleThreat(atk, rx, ry)) return true;

    unsigned long long key = sideKey(atk) ^ 0x51ED270B3A1C4F87ULL;
    if (vctCache.failed(key, depth)) return false;
    if (vcf(atk, 14, rx, ry)) return true;     // VCF 是 VCT 的特例，先算
    if (stopFlag) return false;
    if (depth <= 0) { vctCache.store(key, depth); return false; }
    // 对方的活三并不终止我方攻击。保留反冲四和同时封住所有威胁的活三。
    DefenseMap guard(def,4);
    // 候选进攻手：冲四、四三、双活三、活三
    Pick mv[N * N];
    int n = 0;
    each(spots(atk, 1) | spots(atk, 3) | threes(atk), [&](int id) {
        if (isFourMove(atk, id) || guard.stopsAll(id)) mv[n++] = {info(atk, id).S + info(def, id).S / 2, id};
    });
    sort(mv, mv + n, byKey);
    if (!guard.required && n > 12) n = 12;
    for (int i = 0; i < n; i++) {
        int x = mv[i].id / N, y = mv[i].id % N;
        place(x, y, atk);
        bool ok = vctDefend(atk, depth - 1);
        undo(x, y);
        if (ok) { rx = x; ry = y; return true; }
        if (stopFlag) return false;
    }
    vctCache.store(key, depth);
    return false;
}

bool vctDefend(int atk, int depth) {
    if (stopCheck()) return false;
    int def = 3 - atk;
    if (cntLvl[def][5]) return false;          // 防守方直接成五
    if (cntLvl[atk][5] >= 2) return true;      // 两个成五点，堵不完
    Pick replies[N * N];
    int n = 0;
    if (cntLvl[atk][5] == 1) {                 // 冲四：只能堵
        int bx = -1, by = -1;
        if (!findLvl(atk, 5, bx, by)) return false;
        replies[n++] = {0, bx * N + by};
    } else {
        if (!cntLvl[atk][4]) return false;     // 进攻方没有威胁了，失去先手
        if (cntLvl[def][4]) return false;      // 防守方自己能走活四，反而先赢
        DefenseMap guard(atk,4);
        each(guard.answers(atk, 4, def), [&](int id) { replies[n++] = {info(def, id).S, id}; });
        // 越快发现一个可以解围的点，越早推翻错误的进攻线。
        sort(replies, replies + n, byKey);
    }
    for (int i = 0; i < n; i++) {
        int x = replies[i].id / N, y = replies[i].id % N, tx, ty;
        place(x, y, def);
        bool win = vctAttack(atk, depth, tx, ty);
        undo(x, y);
        if (!win) return false;                // 找到一种防法（或超时）
    }
    return true;
}

// 在 budget 秒内算一个子任务；返回结果，unknown 表示没算完
template <class F> bool limited(double budget, bool &unknown, F f) {
    double save = subDeadline;
    subDeadline = min(hardDeadline, elapsed() + budget);
    bool r = f();
    unknown = stopFlag;
    if (!pondering || !inputReady()) stopFlag = false;
    subDeadline = save;
    return r && !unknown;
}
bool hasVcf(int atk, double budget, int &x, int &y, bool &unk) {
    return limited(budget, unk, [&] { return vcf(atk, 20, x, y); });
}
bool hasVct(int atk, double budget, int &x, int &y, bool &unk) {
    return limited(budget, unk, [&] { return vctAttack(atk, 7, x, y); });
}

// ================= 局面评估 =================
// 评估 = 全盘空点的棋型分 + 威胁分。威胁分按双方有没有能成四、四三、双活三、活三的点查表，9 个是非题共 512 种情况。
signed char moveP4[130];                   // 搜索路径上每一层所走着法的单点威胁细分（连续进攻判断用）
// 同一个局面常从不同顺序走到，打过的分记下来：高 48 位存局面哈希，低 16 位存分数
const int EVAL_BITS = 16;
unsigned long long evalMemo[1 << EVAL_BITS];
int evaluate(int side) {
    const unsigned long long key = sideKey(side);
    unsigned long long &memo = evalMemo[key & ((1u << EVAL_BITS) - 1)];
    if ((memo ^ key) >> 16 == 0) return int(memo & 65535) - 32768;
    const int opp = 3 - side;
    const int k = (cntLvl[side][3] > 0) | (cntLvl[side][2] > 0) << 1 | (cntLvl[side][1] > 0) << 2 | (cntLvl[side][THREE] > 0) << 3
                | (cntLvl[opp][4] > 0) << 4 | (cntLvl[opp][3] > 0) << 5 | (cntLvl[opp][2] > 0) << 6
                | (cntLvl[opp][1] > 0) << 7 | (cntLvl[opp][THREE] > 0) << 8;
    int v = (lowHalf(now.ev[side]) + highHalf(now.ev[opp])) / 16 + Net::w.threat[k] + Net::value(side);
    v = max(-32000, min(32000, v));
    memo = (key & ~65535ULL) | unsigned(v + 32768);
    return v;
}

// ================= α-β 搜索（PVS）+ 置换表 =================
// ---- 搜索参数：全部在 12 路棋盘上自对弈调出来。分数单位和评估函数相同，深度单位是 1/100 层 ----
const int WIDTH_ROOT = 22, WIDTH_NEAR = 14, WIDTH_DEEP = 10;    // 候选着法个数：前 2 层、第 3～6 层、更深
const int HISTORY_DIV = 18;                                    // 历史分除以它再加进排序分
const int REPLY_BONUS = 186, NEAR_BONUS = 227;                 // 排序加分：上次对同一手棋的好应对；离对方上一手 2 格以内
const int RAZOR_DEPTH = 200, RAZOR_BASE = 26, RAZOR_STEP = 31; // 远低于 alpha 时直接转静态搜索
const int FUTILITY_DEPTH = 600, FUTILITY_STEP = 94;            // 远高于 beta 时直接返回
const int IMPROVE_CUT = 11;                                    // 局面在变好时，上面这个边界少留百分之几
const int IID_DEPTH = 500;                                     // 没有置换表着法时，从这个深度起先少算一层
const int SKIP_DEPTH = 700, SKIP_PERCENT = 98;                 // 着法数剪枝：最大深度、阈值百分比
const int SINGULAR_DEPTH = 1000, SINGULAR_PERCENT = 174, SINGULAR_RATE = 50; // 单步延伸：起始深度、余量（每层分数的百分比）、验证搜索用百分之几的深度
const int SINGULAR_MORE = 100, DOUBLE_MARGIN = 120;            // 唯一好棋多算多少；好出这么多时加倍
const int LMR_SCALE = 7338, LMR_BASE = -2;                     // 迟滞缩减 = (SCALE/100)·ln(深度)·ln(序号) + BASE
const int LMR_CUT = 53, LMR_WORSE = 14;                        // 预计截断的节点、局面在变差时多减多少
const int WINDOW_LOW = 38, WINDOW_HIGH = 41;                   // 根节点期望窗口的上下宽度
const int WIN_VCF = 4, WIN_VCT = 3, GUARD_VCF = 4, GUARD_VCT = 2; // 每步先花百分之几的时间找自己的冲四杀 / 活三杀，再查对方的
const int PLY = 100;                                           // 一层
const int DRIFT = 80, DRIFT_RATE = 12;                         // 打分误差修正的力度（百分比）、每次学多快
enum { EXACT, LOWER, UPPER };
struct TTEntry { unsigned long long key; int val; short depth; signed char flag; unsigned char mv; };   // mv = 255 表示没有着法
const int TT_BITS = 21;
vector<TTEntry> TT(1u << TT_BITS);
int killer[64][2];
int goodReply[3][N * N];                   // goodReply[c][p]：对方刚下在 p 时，c 方上次截断成功的应对
int evalAt[132];                           // 搜索路径上每一层的静态评估
int history[3][N * N];

// 打分误差修正（思路来自国际象棋程序）：一个局面往下搜出的分，常常比静态打分高或低。
// 把误差按"走棋方 + 每个角（6×6）的棋形"分别记下来，以后再遇到同样的角，就先补上这个差
short drift[3][4][1 << 14];
short &driftOf(int side, int k) { return drift[side][k][corner[k] >> 20 & 16383]; }
int corrected(int side) {
    int s = 0;
    for (int k = 0; k < 4; k++) s += driftOf(side, k);
    return evaluate(side) + s * DRIFT / 800;
}
void learnDrift(int side, int depth, int error) {
    const int step = max(-256, min(256, error * (depth / PLY) * DRIFT_RATE / 100));
    for (int k = 0; k < 4; k++) { short &d = driftOf(side, k); d = short(d + step - d * abs(step) / 1024); }
}

int toTT(int v, int ply) { return v > MATE ? v + ply : v < -MATE ? v - ply : v; }
int fromTT(int v, int ply) { return v > MATE ? v - ply : v < -MATE ? v + ply : v; }

struct Cand { int x, y; long long key; };   // key 用来排序

// side 方的候选着法。
//   对方有活三（下一手能成活四）：只能防守，或者自己冲四反击；
//   对方有四三点（思路来自 Rapfi）：同样只能破掉它，或者自己冲四反击。
// 排序分 = 自己的落子价值 ×2 + 对方的 ×1（Rapfi 的比例），再加一点历史启发。
int moveKey(int side, int id) {
    const CellInfo &a = info(side, id), &b = info(3 - side, id);
    const int last = placed ? trail[placed - 1] >> 2 : 0;
    return (a.L >= 2 ? a.S * 2 : 0) + (b.L >= 2 ? b.S : 0) + a.orderMine + b.orderYours + Net::order(id)
         + min(history[side][id], 16384) / HISTORY_DIV + (goodReply[side][last] == id) * REPLY_BONUS + around[last].has(id) * NEAR_BONUS;
}
Cand candidate(int side, int id, long long extra = 0) { return {id / N, id % N, moveKey(side, id) + extra}; }
// 收集"下完后对方的 L 级威胁点全部消失"的防守点，以及自己的冲四点
int defendMoves(int side, int L, Cand *out, long long extra = 0) {
    int n = 0;
    each(DefenseMap(3 - side, L).answers(3 - side, L, side), [&](int id) { out[n++] = candidate(side, id, extra); });
    return n;
}
// keepOut 非空时不排序、不截断，只把"本该保留的个数"写进 *keepOut（主搜索用：全部输时再试被截掉的着法）
int genCands(int side, Cand *out, int limit, int *keepOut = nullptr) {
    Net::aim(side);
    int opp = 3 - side, n = 0, nDef = 0;   // nDef：真正的防守着法个数，这些不参与截断（思路参考 Rapfi：防守着法不剪）
    if (cntLvl[opp][4]) nDef = n = defendMoves(side, 4, out);
    else {
        Mask rest;
        for (int k = 0; k < 3; k++) rest.w[k] = now.nearby.w[k] & empties.w[k];
        if (cntLvl[opp][3]) {
            // 四三点是静态判断，常有"挡四之后三已不活"的假四三：防守点排前面，但不只看防守点
            nDef = n = defendMoves(side, 3, out, 1LL << 38);
            for (int i = 0; i < n; i++) { int id = out[i].x * N + out[i].y; if (rest.has(id)) rest.flip(id); }
        }
        each(rest, [&](int id) { out[n++] = candidate(side, id); });
    }
    // 截断只截普通着法：对方有活三 / 四三点时，能化解的防守着法一个都不丢，
    // 否则真正的防法被截掉，搜索会误以为"怎么下都输"（误判必败）
    int keep = max(limit, nDef);
    if (keepOut) { *keepOut = keep; return n; }
    sort(out, out + n, [](const Cand &a, const Cand &b) { return a.key > b.key; });
    return min(n, keep);
}
void genCands(int side, vector<Cand> &out, int limit) {
    Cand buf[N * N];
    int n = genCands(side, buf, limit);
    out.assign(buf, buf + n);
}

// 缩减量随深度和序号按对数增长；着法数剪枝：深度 d 层时，大约只看 3 + d^1.3 个普通着法。深度按 1/4 层查表
double logDepth[256], logIndex[N * N + 1], quietMoves[256];
void initSearchTables() {
    for (int q = 1; q < 256; q++) { logDepth[q] = max(0.0, log(q / 4.0)); quietMoves[q] = 3 + pow(q / 4.0, 1.30); }
    for (int m = 1; m <= N * N; m++) logIndex[m] = log((double)m);
}
int lateReduction(int depth, int index) { return int(LMR_SCALE * 0.01 * logDepth[min(depth / 25, 255)] * logIndex[index] + LMR_BASE); }

// ---- 静态搜索：叶子节点只走冲四（和被迫挡四），直到局面平静再用评估函数 ----
// 比"只查一次 VCF"更强：冲四能改善局面（不一定杀棋）时也会被看到。
int qsearch(int side, int alpha, int beta, int ply, int qdepth) {
    if (stopCheck()) return 0;
    int opp = 3 - side;
    if (cntLvl[side][5]) return WIN - ply;
    if (cntLvl[opp][5] >= 2) return -(WIN - ply - 1);
    if (ply >= 120) return evaluate(side);
    if (cntLvl[opp][5] == 1) {                     // 对方冲四：只能堵
        int bx = -1, by = -1;
        // [P0 修复] 找不到堵点就退化成静态评估，绝不带脏下标 place。
        if (!findLvl(opp, 5, bx, by)) return evaluate(side);
        place(bx, by, side);
        int v = -qsearch(opp, -beta, -alpha, ply + 1, qdepth - 1);
        undo(bx, by);
        return v;
    }
    if (cntLvl[side][4]) return WIN - ply - 2;
    { int sx, sy; if (staticDoubleThreat(side, sx, sy)) return WIN - ply - 4; }
    // 对方下一步能形成两处成五点时，不能在静态搜索中假设可以停手。
    // 前两轮威胁允许展开所有防点及反冲四。更深处仍由原有冲四链收尾。
    if (cntLvl[opp][4] && qdepth >= 5) {
        Cand replies[N * N];
        int n = defendMoves(side, 4, replies), best = -WIN;
        if (!n) return -(WIN - ply - 3);
        for (int i = 0; i < n; i++) {
            place(replies[i].x, replies[i].y, side);
            int v = -qsearch(opp, -beta, -alpha, ply + 1, qdepth - 2);
            undo(replies[i].x, replies[i].y);
            if (stopFlag) return 0;
            best = max(best,v);
            alpha = max(alpha,v);
            if (alpha >= beta) break;
        }
        return best;
    }
    int standPat = corrected(side);            // "不走冲四"时的分数
    if (standPat >= beta || qdepth <= 0 || !(cntLvl[side][1] + cntLvl[side][3]))
        return standPat;
    const unsigned long long key = sideKey(side);
    TTEntry &e = TT[key & ((1u << TT_BITS) - 1)];
    const int origAlpha = alpha;
    if (e.key == key) {
        const int v = fromTT(e.val, ply);
        if (e.flag == EXACT || (e.flag == LOWER && v >= beta) || (e.flag == UPPER && v <= alpha)) return v;
    }
    if (standPat > alpha) alpha = standPat;
    int four = -1;                            // 只试最值钱的那个冲四：多试几个更慢，对局里没有好处
    each(spots(side, 1) | spots(side, 3), [&](int id) { if (four < 0 || info(side, id).S > info(side, four).S) four = id; });
    place(four / N, four % N, side);
    const int best = max(standPat, -qsearch(opp, -beta, -alpha, ply + 1, qdepth - 1));
    undo(four / N, four % N);
    if (stopFlag) return 0;
    if (e.key != key) {
        e.key = key; e.val = toTT(best, ply); e.depth = 0; e.mv = 255;
        e.flag = best <= origAlpha ? UPPER : best >= beta ? LOWER : EXACT;
    }
    return best;
}

// ---- 主搜索 ----
// depth 的单位是 1/100 层，所以可以多算半层或少算三分之一层，不必凑成整数。
// skip >= 0 时表示"排除这一步"的验证搜索（单步延伸用），此时不读写置换表；cut = 预计这个节点会被截断
int search(int side, int depth, int alpha, int beta, int ply, int skip = -1, bool cut = false) {
    if (stopCheck()) return 0;
    int opp = 3 - side;
    if (cntLvl[side][5]) return WIN - ply;
    if (cntLvl[opp][5] >= 2) return -(WIN - ply - 1);
    if (ply >= 60) return qsearch(side, alpha, beta, ply, 8);
    if (cntLvl[opp][5] == 1 && skip < 0) {
        // 对方冲四，只能堵：不算一层（冲四延伸），这样能看到很长的冲四链
        int bx = -1, by = -1;
        // [P0 修复] 状态不一致时退回静态搜索，不留未初始化下标给 place/undo。
        if (!findLvl(opp, 5, bx, by)) return qsearch(side, alpha, beta, ply, 8);
        moveP4[ply] = info(side, bx * N + by).P;
        place(bx, by, side);
        int v = -search(opp, ply < 40 ? depth : depth - PLY, -beta, -alpha, ply + 1, -1, !cut && beta - alpha == 1);
        undo(bx, by);
        return v;
    }
    if (cntLvl[side][4]) return WIN - ply - 2;
    if (skip < 0) { int sx, sy; if (staticDoubleThreat(side, sx, sy)) return WIN - ply - 4; }
    if (depth <= 0) return qsearch(side, alpha, beta, ply, 8);

    unsigned long long key = sideKey(side);
    TTEntry &e = TT[key & ((1u << TT_BITS) - 1)];
    int ttMove = -1, ttVal = 0, ttDepth = -PLY, ttFlag = -1;
    if (e.key == key) {
        ttMove = e.mv == 255 ? -1 : e.mv; ttVal = fromTT(e.val, ply); ttDepth = e.depth; ttFlag = e.flag;
        if (skip < 0 && ttDepth >= depth) {
            if (ttFlag == EXACT) return ttVal;
            if (ttFlag == LOWER && ttVal >= beta) return ttVal;
            if (ttFlag == UPPER && ttVal <= alpha) return ttVal;
        }
    }

    bool pvNode = beta - alpha > 1;
    bool mustDefend = cntLvl[opp][4] || cntLvl[opp][3];   // 对方有活三 / 四三点
    // ---- 浅层剪枝：Razoring + Futility（思路参考 Rapfi）----
    const int staticEval = evalAt[ply] = mustDefend ? (ply >= 2 ? evalAt[ply - 2] : 0) : corrected(side);
    const bool improving = ply < 2 || staticEval > evalAt[ply - 2];    // 比自己上一手时更好
    int guess = staticEval;                            // 剪枝用的估计：搜索过的分数能说明问题时，用它代替静态评估
    if (ttFlag >= 0 && abs(ttVal) < MATE && (ttFlag == EXACT || (ttFlag == LOWER && ttVal > guess) || (ttFlag == UPPER && ttVal < guess))) guess = ttVal;
    if (!pvNode && skip < 0 && !mustDefend && alpha > -MATE && beta < MATE) {
        // Razoring：局面明显比 alpha 差，又只剩一两层，就只看冲四能不能翻盘
        if (depth <= RAZOR_DEPTH && guess + RAZOR_STEP * depth / PLY + RAZOR_BASE < alpha)
            return qsearch(side, alpha, beta, ply, 8);
        // Futility：局面已经比 beta 好出一大截，浅层就不必再算了
        if (depth <= FUTILITY_DEPTH && guess - FUTILITY_STEP * depth / PLY * (improving ? 100 - IMPROVE_CUT : 100) / 100 >= beta) return guess;
    }
    // 内部迭代缩减（思路参考 Rapfi）：置换表里没有好着法可参考时，先少算一层
    if (skip < 0 && ttMove < 0 && depth >= IID_DEPTH) depth -= PLY;

    const int k0 = ply < 64 ? killer[ply][0] : -1, k1 = ply < 64 ? killer[ply][1] : -1;
    // 走法排序：置换表着法 > 杀手着法 > 其余。置换表着法多半能直接截断，所以先单独算它，
    // 没截断才生成其他着法；其他着法也不整个排好，用到第几个才挑出第几个。
    const bool hashFirst = ttMove >= 0 && ttMove != skip && !cells[ttMove];
    Cand mv[N * N];
    int n = -1, keepN = 0;                                     // n = -1 表示还没生成
    auto makeList = [&] {
        n = genCands(side, mv, ply < 2 ? WIDTH_ROOT : ply < 6 ? WIDTH_NEAR : WIDTH_DEEP, &keepN);
        if (skip >= 0) n = int(remove_if(mv, mv + n, [&](const Cand &c) { return c.x * N + c.y == skip; }) - mv);
        // 对方有四三点时，置换表着法和杀手着法不能挤掉普通防点
        const bool widen = cntLvl[opp][3] && !cntLvl[opp][4];
        for (int i = 0; i < n; i++) {
            const int id = mv[i].x * N + mv[i].y;
            if (id != ttMove && id != k0 && id != k1) continue;
            if (widen && !(mv[i].key & (1LL << 38))) ++keepN;
            mv[i].key += (id == ttMove) * (1LL << 42) + (id == k0) * (1LL << 41) + (id == k1) * (1LL << 40);
        }
        if (hashFirst && n) {                                  // 置换表着法单独先算，在列表里固定放在最前面
            int j = 0;
            while (j < n && mv[j].x * N + mv[j].y != ttMove) j++;
            if (j < n) swap(mv[0], mv[j]);
            else { mv[n++] = mv[0]; mv[0] = {ttMove / N, ttMove % N, 0}; ++keepN; }
        }
    };

    int origAlpha = alpha, best = -WIN - 1, bestMove = -1, searched = 0;
    for (int i = 0;; i++) {
        Cand m;
        if (i == 0 && hashFirst) m = {ttMove / N, ttMove % N, 0};
        else {
            if (n < 0) makeList();
            // 截断：平时只看排在前 keepN 的着法；但如果前面的全都必败，就继续试被截掉的着法，
            // 一直试到找到不输的为止。否则真正的解围着排在后面被截掉，搜索会误以为
            // "怎么走都输"，对方那边就报出假必胜
            if (i >= n || (i >= keepN && best > -MATE)) break;
            int pick = i;
            for (int j = i + 1; j < n; j++) if (mv[j].key > mv[pick].key) pick = j;
            swap(mv[i], mv[pick]);
            m = mv[i];
        }
        const int mIdx = m.x * N + m.y;
        const CellInfo &self = info(side, mIdx);
        const int threat = self.P;
        const bool four = self.L >= 1;     // 冲四、双活三、四三
        // 连续进攻（思路参考 Rapfi）：我上一手已经走出活三以上，这一手又走活三以上，
        // 很可能是在组织杀棋，不做着法数剪枝，LMR 也少减一层
        const bool contAttack = !four && !mustDefend && ply >= 2 && moveP4[ply - 2] >= P_FLEX3 && threat >= P_FLEX3;

        // ---- 着法数剪枝（思路参考 Rapfi）：已经有不输的着法了，浅层只看排在前面的几步 ----
        if (ply > 0 && !mustDefend && !four && !contAttack && best > -MATE && depth <= SKIP_DEPTH
            && searched * 100 >= quietMoves[depth / 25] * SKIP_PERCENT)
            continue;

        // ---- 单步延伸（思路参考 Rapfi）：置换表着法如果明显比其他着法都好，就多算一层 ----
        int ext = 0;
        if (skip < 0 && mIdx == ttMove && depth >= SINGULAR_DEPTH && ttFlag == LOWER && ttDepth >= depth - 2 * PLY && abs(ttVal) < MATE) {
            const int sBeta = ttVal - depth * SINGULAR_PERCENT / (100 * PLY);
            const int v = search(side, depth * SINGULAR_RATE / 100, sBeta - 1, sBeta, ply, mIdx, cut);   // 不走这一步，其他最好能到多少
            if (stopFlag) return 0;
            if (v < sBeta) ext = !pvNode && v < sBeta - DOUBLE_MARGIN ? 2 * SINGULAR_MORE : SINGULAR_MORE;   // 其他着法都差得多：这一步是"唯一好棋"
            else if (sBeta >= beta) return sBeta;      // 不走它也能截断：多重截断
        }

        if (ply < 130) moveP4[ply] = (signed char)threat;
        int newDepth = depth - PLY + ext, v;
        if (newDepth > 0) __builtin_prefetch(&TT[(sideKey(opp) ^ Z[m.x][m.y][side]) & ((1u << TT_BITS) - 1)]);   // 落子要花些时间，先让内存去取要查的那一格
        place(m.x, m.y, side);
        if (searched == 0) v = -search(opp, newDepth, -beta, -alpha, ply + 1, -1, !pvNode && !cut);
        else {
            // LMR 迟滞着法缩减（思路参考 Rapfi）：排在后面的平常着法少算几层；主变、杀手着法少减一些
            int r = 0;
            if (depth >= 2 * PLY && !four && !mustDefend) {
                r = lateReduction(depth, searched + 1) + (cut ? LMR_CUT : 0) + (improving ? 0 : LMR_WORSE);
                if (pvNode) r -= PLY;
                if (mIdx == k0 || mIdx == k1) r -= PLY;
                if (contAttack) r -= PLY;
                r = max(0, min(r, newDepth - PLY));      // 至少还算一层
            }
            v = -search(opp, newDepth - r, -alpha - 1, -alpha, ply + 1, -1, true);
            if (!stopFlag && v > alpha && r) v = -search(opp, newDepth, -alpha - 1, -alpha, ply + 1, -1, !cut);
            if (!stopFlag && v > alpha && v < beta) v = -search(opp, newDepth, -beta, -alpha, ply + 1);
        }
        undo(m.x, m.y);
        if (stopFlag) return 0;
        searched++;
        if (v > best) { best = v; bestMove = mIdx; }
        if (v > alpha) alpha = v;
        if (alpha >= beta) {
            if (ply < 64 && killer[ply][0] != bestMove) { killer[ply][1] = killer[ply][0]; killer[ply][0] = bestMove; }
            if (placed) goodReply[side][trail[placed - 1] >> 2] = bestMove;
            int &h = history[side][bestMove];
            h += (depth / PLY) * (depth / PLY);
            if (h > 16384)
                for (auto &row : history) for (int &v : row) v /= 2;
            break;
        }
    }
    if (!searched) return skip >= 0 ? origAlpha : cntLvl[opp][4] ? -(WIN - ply - 3) : 0;   // 没有着法可走
    if (skip < 0) {
        e.key = key; e.val = toTT(best, ply); e.depth = short(depth);
        e.mv = (unsigned char)bestMove;
        e.flag = best <= origAlpha ? UPPER : best >= beta ? LOWER : EXACT;
        if (!mustDefend && abs(best) < MATE && (best > staticEval ? e.flag != UPPER : e.flag != LOWER)) learnDrift(side, depth, best - staticEval);
    }
    return best;
}

vector<pair<int,int>> history_moves; bool useBook=true; void loadBook(){} namespace Opening{struct X{size_t size(){return 0;}}sequence,position;int ambiguous=0,invalid=0;enum Hit{MISS,LINE,TRANSPOSE};Hit lookup(int&,int&){return MISS;}}
namespace BlackTree{int reply(){return -1;}} namespace WhiteScript{int reply(){return -1;}} namespace DeepBook{int reply(){return -1;}}

// 不替对方预走堵点。由 vcf/vct 自行处理强制应手和反冲四，
// 这样不会把“堵完我也要挡一次”误当成必败。超时独立标记。
enum class Risk { NoKillFound, Unknown, ForcedLoss };
Risk afterMove(int x, int y, bool testVct, double seconds) {
    if (seconds <= 0) return Risk::Unknown;
    place(x, y, ME);
    int a, b;
    bool incomplete = false;
    bool loses = testVct ? hasVct(OP, seconds, a, b, incomplete)
                         : hasVcf(OP, seconds, a, b, incomplete);
    undo(x, y);
    if (incomplete) return Risk::Unknown;
    return loses ? Risk::ForcedLoss : Risk::NoKillFound;
}

bool checkedBook(int &x, int &y, double budget) {
    auto hit = Opening::lookup(x,y);
    if (hit == Opening::MISS) return false;
    // VCF 先查活四、双四和反冲四。对白棋和换序命中，再查一轮活三进攻。
    double cap = min(0.045, budget * 0.06);
    if (afterMove(x, y, false, cap) != Risk::NoKillFound) return false;
    if ((ME == 2 || hit == Opening::TRANSPOSE) &&
        (cntLvl[OP][THREE] || cntLvl[OP][1] || cntLvl[OP][3] || cntLvl[OP][4])) {
        // 深层活三树若计算超时，只允许精确棋谱保留已通过冲四检查的着法。
        Risk r = afterMove(x, y, true, min(0.035, budget * 0.05));
        if (r == Risk::ForcedLoss || (r == Risk::Unknown && hit != Opening::LINE))
            return false;
    }
    return true;
}

// ================= 残局精确搜索 =================
// 最后 11 个空位，整盘至多 3^11 种填法。每个空位按空、黑、白编码成
// 三进制的一位。对同一根局面，填法确定轮到谁走，缓存不跨回合共享。
// 用 12x12 棋盘的 320 个五格窗口求“成五还缺哪些格”，自然包含长连。
namespace Ending {
constexpr int LIMIT = 11;
struct Solver {
    int n = 0, power[LIMIT + 1] = {1};
    pair<int,int> cell[LIMIT];
    unsigned bit[N][N] = {};
    vector<unsigned char> done[3];
    vector<signed char> memo;

    void prepare(const vector<Cand> &order) {
        for (auto c : order) {
            bit[c.x][c.y] = 1u << n;
            cell[n++] = {c.x,c.y};
        }
        for (int x = 0; x < N; ++x)
            for (int y = 0; y < N; ++y)
                if (!B[x][y] && !bit[x][y]) {
                    bit[x][y] = 1u << n;
                    cell[n++] = {x,y};
                }
        for (int i = 1; i <= n; ++i) power[i] = power[i-1] * 3;
        memo.assign(power[n], 2);
        for (int c = 1; c <= 2; ++c) {
            auto &win = done[c];
            win.assign(1u << n, 0);
            for (int x = 0; x < N; ++x)
                for (int y = 0; y < N; ++y)
                    for (int d = 0; d < 4; ++d) {
                        if (!inside(x + 4*DX[d], y + 4*DY[d])) continue;
                        unsigned need = 0;
                        bool blocked = false;
                        for (int i = 0; i < 5; ++i) {
                            int a = x + i*DX[d], b = y + i*DY[d];
                            if (B[a][b] == 3-c) { blocked = true; break; }
                            need |= bit[a][b];
                        }
                        if (!blocked) win[need] = 1;
                    }
            // 填满某组缺口的所有超集都能获胜。
            for (unsigned b = 1; b < win.size(); b <<= 1)
                for (unsigned mask = 0; mask < win.size(); ++mask)
                    if (mask & b) win[mask] |= win[mask ^ b];
        }
    }

    int solve(int side, unsigned us, unsigned them, int code, int &choice) {
        if (stopCheck()) return 0;
        if (memo[code] != 2) return memo[code];
        unsigned freeMask = ((1u << n) - 1) ^ (us | them);
        if (!freeMask) return 0;
        int block = -1;
        for (int i = 0; i < n; ++i) {
            unsigned b = 1u << i;
            if (!(freeMask & b)) continue;
            if (done[side][us | b]) { choice = i; return memo[code] = 1; }
            if (done[3-side][them | b]) block = i;
        }
        int best = -2;
        for (int i = 0; i < n; ++i) {
            unsigned b = 1u << i;
            if (!(freeMask & b) || (block >= 0 && i != block)) continue;
            int child = -1;
            int score = -solve(3-side, them, us | b, code + side*power[i], child);
            if (stopFlag) return 0;
            if (score > best) { best = score; choice = i; }
            if (best == 1) break;
        }
        memo[code] = static_cast<signed char>(best);
        return best;
    }
};

bool exact(const vector<Cand> &order, double budget, int &x, int &y) {
    if (order.size() > LIMIT) return false;
    int empty = 0;
    for (auto &row : B) for (int stone : row) empty += !stone;
    if (!empty || empty > LIMIT) return false;
    Solver solver;
    solver.prepare(order);
    bool incomplete;
    int choice = -1;
    return limited(budget * 0.55, incomplete, [&] {
        solver.solve(ME, 0, 0, 0, choice);
        if (stopFlag || choice < 0) return false;
        x = solver.cell[choice].first;
        y = solver.cell[choice].second;
        return true;
    });
}
} // namespace Ending

// ================= 主思考流程 =================
bool quietLog = false;
bool searched = false;              // 上一手是不是自己搜出来的（查库、算杀直接得到的不算）
void debugLog(const char *msg) { if (!quietLog) { printf("DEBUG %s\n", msg); fflush(stdout); } }

pair<int,int> think(double budget) {
    hardDeadline = subDeadline = budget;
    stopFlag = searched = false; nodes = 0;
    int x, y; bool unk;

    vector<Cand> all;
    genCands(ME, all, 1000);
    if (all.empty() && cntLvl[OP][4]) {       // 对方的活三挡不住：仍在附近挑最好的点，对手可能走错
        for (int id = 0; id < N * N; id++)
            if (!cells[id] && now.nearby.has(id))
                all.push_back({id / N, id % N, (long long)info(ME, id).S * 11 / 10 + info(OP, id).S});
        sort(all.begin(), all.end(), [](const Cand &a, const Cand &b) { return a.key > b.key; });
    }
    if (all.empty()) {                        // 没有邻近空位，随便找个空格
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) if (!B[i][j]) return {i, j};
        return {-1, -1};
    }
    if (findLvl(ME, 5, x, y)) return {x, y};  // 自己成五
    if (findLvl(OP, 5, x, y)) return {x, y};  // 堵对方的四
    if (findLvl(ME, 4, x, y)) return {x, y};  // 活四 / 双四
    int planned = BlackTree::reply();          // 从标准初盘开始的黑棋取胜树
    if (planned >= 0) { debugLog("verified line"); return {planned / N, planned % N}; }
    if (Ending::exact(all, budget, x, y)) { debugLog("endgame"); return {x, y}; }
    // 先兑现已能算出的冲四杀，再查库，避免换序命中掩盖直接胜着。
    if (hasVcf(ME, budget * WIN_VCF / 100, x, y, unk)) { debugLog("vcf win"); return {x, y}; }
    planned = WhiteScript::reply();            // 白棋应手表，表外再查推演库
    if (planned >= 0) { debugLog("book"); return {planned / N, planned % N}; }
    planned = DeepBook::reply();
    if (planned >= 0 && afterMove(planned / N, planned % N, false, min(0.045, budget * 0.06)) != Risk::ForcedLoss) {
        debugLog("deep book");
        return {planned / N, planned % N};
    }
    if (checkedBook(x, y, budget)) { debugLog("book"); return {x, y}; }

    if (hasVct(ME, budget * WIN_VCT / 100, x, y, unk)) { debugLog("vct win"); return {x, y}; }

    // ---- 根节点候选 ----
    vector<Cand> root;
    genCands(ME, root, 22);
    if (root.empty()) {                       // 对方的活三防不住：挑最好的点拖延
        root = all;
        if (root.size() > 22) root.resize(22);
    }
    if (root.size() == 1) return {root[0].x, root[0].y};

    // ---- 防守过滤：对方若有 VCF / VCT，只留能化解的点 ----
    // 仅排除对方确实有杀的候选。未测完的点交给主搜索，排在已复核的点之后。
    bool widened = false, rootFiltered = false;   // rootFiltered：根候选已被防守过滤筛过，不再放宽
    for (int pass = 0; pass < 2; pass++) {
        bool useVct = pass == 1;
        bool oppWin = useVct ? hasVct(OP, budget * GUARD_VCT / 100, x, y, unk) : hasVcf(OP, budget * GUARD_VCF / 100, x, y, unk);
        if (!oppWin) continue;
        // 对方有杀时，真正的防点常常是排序靠后的"冷门"点（实战：排第 24 的点才是唯一防法）。
        // 所以第一次过滤时不只看前 22 个候选，而是按排序把附近所有空点都试一遍（思路参考 Rapfi：根节点不截断）
        vector<Cand> pool = root;
        if (!widened) {
            for (auto &c : all) {
                bool dup = false;
                for (auto &r : root) if (r.x == c.x && r.y == c.y) { dup = true; break; }
                if (!dup) pool.push_back(c);
            }
            widened = true;
        }
        vector<Cand> safe, pending;
        double limitT = budget * (useVct ? 0.62 : 0.45);
        for (const auto &m : pool) {
            double slice = min(limitT - elapsed(), budget * (useVct ? 0.03 : 0.02));
            Risk risk = afterMove(m.x, m.y, useVct, slice);
            if (risk == Risk::NoKillFound) safe.push_back(m);
            if (risk == Risk::Unknown) pending.push_back(m);
        }
        safe.insert(safe.end(), pending.begin(), pending.end());
        if (safe.empty()) { debugLog(useVct ? "cannot stop vct" : "cannot stop vcf"); continue; }
        root.swap(safe);
        rootFiltered = true;
        if (root.size() == 1) return {root[0].x, root[0].y};
    }

    // ---- 迭代加深 PVS + 期望窗口 + 时间管理（思路来自 Rapfi）----
    searched = true;
    int bestX = root[0].x, bestY = root[0].y;
    double searchStart = elapsed();
    double soft = budget;                          // 计划用时；最好着法稳定就少用，分数下跌就多用
    // 比赛中（每步不超过 STEP_CAP）最多延长到 STEP_CAP+0.1 秒；离线长考时不延长
    double extended = budget <= STEP_CAP ? min(budget * 1.25, STEP_CAP + 0.1) : budget;
    hardDeadline = subDeadline = extended;
    int doneDepth = 0, doneScore = 0, stable = 0, lastBest = -1;
    bool rootWidened = false;
    // 算一层根节点：返回最高分，bi 为最好着法的下标
    int proved = -1;
    auto rootSearch = [&](int depth, int alpha, int beta, int &bi) {
        const int floor = alpha;
        int best = -WIN - 1;
        bi = proved = -1;
        for (size_t i = 0; i < root.size(); i++) {
            const int full = (depth - 1) * PLY;
            moveP4[0] = info(ME, root[i].x * N + root[i].y).P;
            place(root[i].x, root[i].y, ME);
            int v;
            if (i == 0) v = -search(OP, full, -beta, -alpha, 1);
            else {
                v = -search(OP, full, -alpha - 1, -alpha, 1, -1, true);
                if (v > alpha && v < beta && !stopFlag) v = -search(OP, full, -beta, -alpha, 1);
            }
            undo(root[i].x, root[i].y);
            if (stopFlag) break;
            if (v > best) { best = v; bi = (int)i; }
            if (v > alpha) alpha = v;
            if (best > floor) proved = bi;
            if (alpha >= beta) break;
        }
        return best;
    };
    for (int depth = 2; depth <= 30; depth++) {
        int bi = -1, v;
        if (depth >= 5 && doneScore > -MATE && doneScore < MATE) {
            // 期望窗口：以上一层分数为中心先用窄窗口搜，落在窗口外再逐步放宽重搜（4 倍、16 倍、全开）
            int lo = doneScore - WINDOW_LOW, hi = doneScore + WINDOW_HIGH;
            v = rootSearch(depth, lo, hi, bi);
            for (int times = 4; !stopFlag && (v <= lo || (v >= hi && v < MATE)); times *= 4) {
                if (v >= hi) {
                    // 冲破上沿：这一步已经证明比上一层的结论好。先采用它，重搜时也放最前
                    bestX = root[bi].x; bestY = root[bi].y;
                    rotate(root.begin(), root.begin() + bi, root.begin() + bi + 1);
                    hi = times > 16 ? WIN + 1 : doneScore + WINDOW_HIGH * times;
                } else lo = times > 16 || v < -MATE ? -WIN - 1 : doneScore - WINDOW_LOW * times;
                v = rootSearch(depth, lo, hi, bi);
            }
        } else v = rootSearch(depth, -WIN - 1, WIN + 1, bi);
        // 时间到了：这一层里已经完整算完、又确实高于窗口下界的着法比上一层的结论更可靠，直接采用；否则保留上一层
        if (stopFlag) {
            if (proved >= 0) { bestX = root[proved].x; bestY = root[proved].y; }
            break;
        }
        if (bi >= 0) {
            bestX = root[bi].x; bestY = root[bi].y;
            Cand c = root[bi]; root.erase(root.begin() + bi); root.insert(root.begin(), c);  // 最好的放最前
        }
        // 根节点同理：前 22 个候选全部必败时，把其余邻近空点也加进来重算这一层，
        // 不轻易认输（真正的解围着可能排在后面）
        if (v < -MATE && !rootWidened && !rootFiltered) {
            rootWidened = true;
            size_t before = root.size();
            for (auto &c : all) {
                bool dup = false;
                for (auto &r : root) if (r.x == c.x && r.y == c.y) { dup = true; break; }
                if (!dup) root.push_back(c);
            }
            if (root.size() > before) { depth--; continue; }
        }
        int moveId = bestX * N + bestY;
        stable = moveId == lastBest ? stable + 1 : 0;
        lastBest = moveId;
        if (depth >= 6 && v < doneScore - 30) soft = extended;  // 分数在跌：多想一会儿
        doneDepth = depth; doneScore = v;
        if (v > MATE || v < -MATE) break;           // 已分胜负
        double used = elapsed() - searchStart, left = soft - elapsed();
        // 离线长考可继续尝试下一层，仍由硬时限中断。比赛根据已用时间估计能否再完成一层。
        if (budget > STEP_CAP) continue;
        if (stable >= 4 && depth >= 8 && elapsed() > soft * 0.5) break;   // 最好着法连续不变，提前结束
        if (used * 0.85 > left) break;               // 下一层大概率算不完
    }
    char buf[128];
    snprintf(buf, sizeof buf, "depth=%d score=%d cands=%d nodes=%lld time=%.2f",
             doneDepth, doneScore, (int)root.size(), nodes, elapsed());
    debugLog(buf);
    return {bestX, bestY};
}

// ================= 后台思考 =================
// 轮到对方走时，替对方搜索当前局面。对方每一种应法之后的局面都会存进置换表，
// 轮到我走时直接复用。一有新指令就立刻停下。
double ponderUsed = 0;
void ponder(double limit) {
    T0 = chrono::steady_clock::now();
    pondering = true; stopFlag = false;
    hardDeadline = subDeadline = limit;
    for (int depth = 2; depth <= 30 && !stopFlag; depth++) search(OP, depth * PLY, -WIN - 1, WIN + 1, 0);
    pondering = false; stopFlag = false;
    ponderUsed += elapsed();
}

// ================= 主程序 =================
void newGame() {
    resetBoard();
    history_moves.clear();
    place(5, 5, 2); place(6, 6, 2);   // 白
    place(5, 6, 1); place(6, 5, 1);   // 黑
}

int main(int argc, char **argv) {
    double fixedBudget = 0;                   // 仅供本地测试：-q 不输出 DEBUG，-t 秒数 固定每步用时
    for (int i = 1; i < argc; i++) {
        if (string(argv[i]) == "-q") quietLog = true;
        if (string(argv[i]) == "-nobook") useBook = false;
        if (string(argv[i]) == "-t" && i + 1 < argc) fixedBudget = atof(argv[++i]);
    }
    loadBook();
    if (argc == 2 && string(argv[1]) == "-bookstats") {
        printf("sequence=%zu unambiguous=%zu ambiguous=%d invalid=%d\n",
               Opening::sequence.size(), Opening::position.size()-Opening::ambiguous,
               Opening::ambiguous, Opening::invalid);
        return Opening::invalid != 0;
    }
    memset(memo, -1, sizeof memo);
    Net::load();
    initTables();
    Net::initTables();
    initCellTable();
    initSearchTables();
    mt19937_64 rng(20261130);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int c = 0; c < 3; c++) Z[i][j][c] = rng();
    ZSIDE = rng();
    vcfCache.init(20); vctCache.init(20);
    memset(killer, -1, sizeof killer);
    newGame();

    double usedTotal = 0;
    bool firstGame = true;
    bool waiting = false;                     // 已经走完，正在等对方（这时才后台思考）
    string line;
    while (true) {
        if (PONDER && waiting && ponderUsed < PONDER_CAP - 0.5 && !inputReady()) {
            // 还在走库时只浅想一会儿，把后台思考的额度留给要自己算的中盘
            ponder(min({PONDER_CAP - ponderUsed, (GAME_BUDGET - usedTotal - ponderUsed) * 0.25, searched ? PONDER_CAP : 0.3}));
            waiting = false;                  // 每次等待只算一轮，算完就安心等输入
        }
        if (!readLine(line)) break;
        char cmd[32] = {0};
        int a = 0, b = 0, c = 0;
        int n = sscanf(line.c_str(), "%31s %d %d %d", cmd, &a, &b, &c);
        if (n < 1) continue;
        string s = cmd;
        if (s == "START") {
            ME = (n >= 2 && a == 2) ? 2 : 1;
            OP = 3 - ME;
            newGame();
            memset(history, 0, sizeof history);
            memset(drift, 0, sizeof drift);
            memset(killer, -1, sizeof killer);
            memset(goodReply, -1, sizeof goodReply);
            usedTotal = 0; ponderUsed = 0; waiting = false;
            memset(evalMemo, 0, sizeof evalMemo);
            const bool first = firstGame;
            firstGame = false;
            printf("OK\n"); fflush(stdout);
            // 执白时顺便记下黑方首手过了多久才到（毫秒）。只量进程里的第一盘，等待不占 CPU。
            firstWait = -1;
            if (first && ME == 2 && inbuf.find('\n') == string::npos) {
                auto sent = chrono::steady_clock::now();
                pollfd p; p.fd = 0; p.events = POLLIN; p.revents = 0;
                if (poll(&p, 1, -1) > 0)
                    firstWait = chrono::duration<double, milli>(chrono::steady_clock::now()-sent).count();
            }
        } else if (s == "PLACE") {
            waiting = false;
            if (n >= 3 && inside(a, b) && !B[a][b]) {   // 非法坐标/重复落子直接忽略
                place(a, b, OP);
                history_moves.push_back({a, b});
            }
        } else if (s == "SETUP") {            // 仅供本地测试：直接摆一颗子
            if (n >= 4 && inside(a, b) && !B[a][b] && (c == 1 || c == 2)) {
                place(a, b, c);
                history_moves.push_back({a, b});
            }
        } else if (s == "TURN") {
            T0 = chrono::steady_clock::now();
            waiting = false;
            // 时间分配：每步最多 STEP_CAP 秒，并保证整局用不完。
            // 整局用时按进程的 CPU 总时间算，后台思考也算在内，所以要把 ponderUsed 一起扣掉。
            int empty = 0;
            for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) if (!B[i][j]) empty++;
            double movesLeft = max(6.0, empty * 0.35);
            // 保留每个剩余回合的最低思考时间，包括允许的 25% 延时。
            int turns = (empty + 1) / 2;
            double available = GAME_BUDGET - usedTotal - ponderUsed;
            double reserve = max(0, turns - 1) * 0.07;
            double budget = max(0.05, min({STEP_CAP, available / movesLeft,
                                           (available - reserve) / 1.25}));
            if (fixedBudget > 0) budget = fixedBudget;
            auto p = think(budget);
            if (!inside(p.first, p.second) || B[p.first][p.second]) {   // 保险：绝不输出非法点
                p = {-1, -1};
                for (int i = 0; i < N && p.first < 0; i++)
                    for (int j = 0; j < N; j++) if (!B[i][j]) { p = {i, j}; break; }
            }
            if (p.first >= 0) { place(p.first, p.second, ME); history_moves.push_back(p); }
            printf("%d %d\n", p.first, p.second); fflush(stdout);
            usedTotal += elapsed();
            waiting = true;
        } else if (s == "END") {
            waiting = false;                  // 对局结束；若再来 START 也能继续
        }
    }
    return 0;
}