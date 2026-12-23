// 自己和自己下棋，攒训练样本。
//
// 下一盘棋的过程：随机挑一个开局 → 先随机走几步（让每盘棋都不一样）→ 双方都由比赛程序思考，直到分出胜负。
// 每遇到一个平静的局面就记一条样本，里面有三个标准答案：搜索给的分数、搜索选的最好一步、这盘棋最后谁赢了。
//
// 编译：clang++ -std=c++17 -O3 -DNDEBUG selfplay.cpp -o selfplay
// 用法：./selfplay 开局.txt 样本1.bin 秒数 随机种子 [每步毫秒，默认 10]
//       想快一点就换几个种子，同时开几个。
#define main engine_main            // 直接用比赛程序本身，只是不用它的 main
#include "../src/reiya.cpp"
#undef main
#include <fstream>

#pragma pack(push, 1)
struct Sample {                     // 和 train.py 里的 SAMPLE 一一对应
    int16_t score, result;          // 搜索分（210 分 = 胜算比翻 e 倍）；结局：走棋方胜 1、和 0、负 -1
    uint16_t threats;               // 9 个是非题：双方有没有能成四、四三、双活三、活三的点
    uint8_t ply, best, kind, last[2], side, board[N * N];
};
#pragma pack(pop)

mt19937_64 dice;
double chance() { return (dice() >> 11) * (1.0 / 9007199254740992.0); }     // 0～1 的随机数
int pointOf(int x, int y) { return x * N + y; }

vector<vector<int>> readOpenings(const char *path) {                        // 每行一个开局："行,列 行,列 ..."，黑先
    vector<vector<int>> all;
    ifstream in(path);
    for (string text; getline(in, text);) {
        vector<int> moves;
        int x, y, used;
        for (const char *p = text.c_str(); sscanf(p, "%d,%d%n", &x, &y, &used) == 2; p += used) moves.push_back(pointOf(x, y));
        all.push_back(moves);
    }
    return all;
}

struct Thought { int best = -1, score = 0, depth = 0; };
Thought ponderMove(int side, double seconds) {                              // 迭代加深，到时间为止
    Thought t;
    T0 = chrono::steady_clock::now();
    stopFlag = false;
    hardDeadline = subDeadline = seconds;
    for (int depth = 2; depth <= 30; depth++) {
        const int score = search(side, depth * PLY, -WIN - 1, WIN + 1, 0);
        if (stopFlag) break;                                                // 这一层没算完，用上一层的结论
        const TTEntry &e = TT[sideKey(side) & ((1u << TT_BITS) - 1)];
        if (e.key == sideKey(side) && e.mv != 255) t.best = e.mv;
        t.score = score;
        t.depth = depth;
        if (abs(score) > MATE || elapsed() > seconds * 0.45) break;         // 已分胜负，或者下一层大概率算不完
    }
    stopFlag = false;
    hardDeadline = subDeadline = 1e18;
    return t;
}
int randomMove(int side) {                                                  // 按排序分的高低随机挑一步像样的棋
    Cand list[N * N];
    const int n = min(genCands(side, list, 8), 8);
    if (!n) return -1;
    double weight[8], sum = 0;
    auto rank = [&](int i) { return double(((list[i].key + (1LL << 37)) & ((1LL << 38) - 1)) - (1LL << 37)); };
    for (int i = 0; i < n; i++) sum += weight[i] = exp((rank(i) - rank(0)) / 700.0);
    int i = 0;
    for (double u = chance() * sum; i < n - 1 && (u -= weight[i]) > 0;) i++;
    return pointOf(list[i].x, list[i].y);
}
Sample record(int side, const Thought &t, int ply) {
    const int opp = 3 - side;
    Sample s{};
    s.score = int16_t(t.score > MATE ? 30000 : t.score < -MATE ? -30000 : max(-20000, min(20000, t.score * 210 / 340)));
    s.ply = uint8_t(ply);
    s.best = uint8_t(t.best);
    s.kind = 200;
    s.last[0] = s.last[1] = 255;
    s.side = uint8_t(side);
    int bit = 0;
    for (bool yes : {cntLvl[side][3] > 0, cntLvl[side][2] > 0, cntLvl[side][1] > 0, cntLvl[side][THREE] > 0,
                     cntLvl[opp][4] > 0, cntLvl[opp][3] > 0, cntLvl[opp][2] > 0, cntLvl[opp][1] > 0, cntLvl[opp][THREE] > 0})
        s.threats |= uint16_t(yes << bit++);
    for (int id = 0; id < N * N; id++) s.board[id] = !cells[id] ? 0 : cells[id] == side ? 1 : 2;
    return s;
}

int playGame(const vector<int> &opening, double seconds, vector<Sample> &samples) {   // 返回胜方，和棋为 0
    newGame();
    fill(TT.begin(), TT.end(), TTEntry());
    memset(killer, -1, sizeof killer);
    memset(goodReply, -1, sizeof goodReply);
    memset(history, 0, sizeof history);
    memset(drift, 0, sizeof drift);
    int side = 1, winner = 0, ply = 0, x, y;
    for (int id : opening) { place(id / N, id % N, side); side = 3 - side; ply++; }
    const int randomUntil = ply + int(dice() % 7);
    for (; ply < N * N - 4; ply++, side = 3 - side) {
        const int opp = 3 - side;
        int move = -1;
        if (findLvl(side, 5, x, y)) { winner = side; break; }               // 能成五，赢了
        if (findLvl(opp, 5, x, y)) move = pointOf(x, y);                    // 对方有四，只能堵
        else {
            const bool quiet = !cntLvl[side][4] && !staticDoubleThreat(side, x, y);
            const Thought t = ponderMove(side, seconds);
            if (quiet && t.best >= 0) samples.push_back(record(side, t, ply + 4));
            if (abs(t.score) > MATE) { winner = t.score > 0 ? side : opp; break; }     // 已经算出胜负，不用下完
            move = ply < randomUntil || chance() < 0.04 ? randomMove(side) : t.best;   // 偶尔走一步别的，多见些局面
            if (move < 0 || cells[move]) move = randomMove(side);
            if (move < 0) break;
        }
        place(move / N, move % N, side);
    }
    for (Sample &s : samples) s.result = int16_t(!winner ? 0 : winner == s.side ? 1 : -1);
    return winner;
}

int main(int argc, char **argv) {
    if (argc < 5) { puts("用法：./selfplay 开局.txt 样本.bin 秒数 随机种子 [每步毫秒]"); return 1; }
    memset(memo, -1, sizeof memo);          // 和比赛程序启动时一样，把各种表建好
    Net::load();
    initTables();
    Net::initTables();
    initCellTable();
    initSearchTables();
    for (auto &row : Z) for (auto &cell : row) for (auto &key : cell) key = dice();
    ZSIDE = dice();
    vcfCache.init(16);
    vctCache.init(16);
    dice.seed(atoll(argv[4]) * 7919 + 13);

    const vector<vector<int>> openings = readOpenings(argv[1]);
    const double limit = atof(argv[3]), seconds = (argc > 5 ? atof(argv[5]) : 10) / 1000;
    const auto began = chrono::steady_clock::now();
    FILE *out = fopen(argv[2], "wb");
    long games = 0, total = 0, wins[3] = {};
    while (chrono::duration<double>(chrono::steady_clock::now() - began).count() < limit) {
        vector<Sample> samples;
        wins[playGame(openings[dice() % openings.size()], seconds, samples)]++;
        fwrite(samples.data(), sizeof(Sample), samples.size(), out);
        games++;
        total += long(samples.size());
    }
    fclose(out);
    printf("下了 %ld 盘，攒了 %ld 个局面；黑胜 %ld、白胜 %ld、和 %ld\n", games, total, wins[1], wins[2], wins[0]);
}
