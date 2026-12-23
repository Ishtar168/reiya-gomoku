// Reference only, NOT compiled: how Reiya stores and looks up its opening data.
// Every data field below is a placeholder (@...@). Build your own data; see README.md.
// Parts: Black winning strategy (a DAG of positions), an ordinary book, a White reply table with
// optional opponent-specific lines, and a hashed table of deeply analysed White positions.
namespace Assets {
constexpr size_t Rows = @Rows@, Edges = @Edges@, BookBytes = @BookBytes@;   // 取胜树的节点数、边数，普通开局库的字节数
constexpr size_t GraphBytes = Rows + 5*Edges, Total = GraphBytes + BookBytes;
constexpr size_t Tokens = @Tokens@, Literals = @Literals@, Matches = Tokens - Literals, PackedBytes = @PackedBytes@;
const char packedText[] =
@PackedText@;
const char deepText[] =
@DeepText@;
// 按列排列后做 LZ 匹配，长度、字面字节、距离高位和低位四个数据流各自用 rANS 编码。
struct Decoder {
    vector<unsigned char> packed = decode85(packedText, PackedBytes);
    size_t cursor = 0;
    unsigned read(unsigned n) {
        unsigned result = 0;
        for (unsigned j = 0; j < n && cursor < packed.size(); ++j) result |= unsigned(packed[cursor++]) << (j*8);
        return result;
    }
    vector<unsigned char> column(size_t size) {
        unsigned freq[256], start[256], total = 0;
        unsigned char symbol[4096];
        for (unsigned c = 0; c < 256; ++c) {
            start[c] = total;
            freq[c] = read(2);
            if (total + freq[c] > 4096) return {};
            fill(symbol + total, symbol + total + freq[c], (unsigned char)c);
            total += freq[c];
        }
        unsigned state = read(4);
        vector<unsigned char> out(size);
        for (auto &v : out) {
            unsigned index = state & 4095, c = symbol[index];
            v = (unsigned char)c;
            state = freq[c]*(state >> 12) + index - start[c];
            while (state < (1u << 23) && cursor < packed.size()) state = state << 8 | read(1);
        }
        return total == 4096 && state == (1u << 23) ? out : vector<unsigned char>();
    }
};
// 每条非零长度指令从此前输出复制 length+2 字节，允许源和目标重叠。
vector<unsigned char> unpack() {
    Decoder d;
    auto length = d.column(Tokens), literal = d.column(Literals), hi = d.column(Matches), lo = d.column(Matches);
    vector<unsigned char> out;
    if (length.empty() || literal.empty() || hi.empty() || lo.empty()) return out;
    out.reserve(Total);
    size_t a = 0, b = 0;
    for (unsigned n : length) {
        if (!n) { if (a < Literals) out.push_back(literal[a++]); continue; }
        size_t distance = b < Matches ? hi[b]*256u + lo[b] : 0;
        ++b;
        if (!distance || distance > out.size()) return {};
        for (n += 2; n--;) out.push_back(out[out.size() - distance]);
    }
    if (out.size() != Total) out.clear();
    return out;
}
const vector<unsigned char> &data() {      // 数据损坏时为空，三处使用者都会退回搜索
    static const vector<unsigned char> bytes = unpack();
    return bytes;
}
} // namespace Assets

// 顺序库保留原始方向优先级。另用双方各自的坐标集合识别换序。
// 两个索引都存完整键，散列冲突由容器比较原串，坐标 0 也是有效字节。
vector<pair<int,int>> history_moves;
bool useBook = true;
pair<int,int> sym(int t, int x, int y) {
    if (t & 1) swap(x, y);
    if (t & 2) { x = N - 1 - x; y = N - 1 - y; }
    return {x, y};
}
namespace Opening {
using Index = unordered_map<string, int>;
Index sequence, position;
int invalid = 0, ambiguous = 0;
size_t longest = 0;

bool initial(int x, int y) {
    return (x == 5 || x == 6) && (y == 5 || y == 6);
}
int transform(int t, int id) {
    auto p = sym(t, id / N, id % N);
    return p.first * N + p.second;
}
string boardKey(const string &moves) {
    // 轮次由串长确定。前 ceil(n/2) 字节为黑子，后半段为白子。
    string key(moves.size(), 0);
    size_t split = (moves.size() + 1) / 2;
    for (size_t i = 0; i < moves.size(); ++i)
        key[i / 2 + (i % 2 ? split : 0)] = moves[i];
    sort(key.begin(), key.begin() + split);
    sort(key.begin() + split, key.end());
    return key;
}
void add(const string &key, int reply) {
    // 同序列按数据来源的优先级保留首条。已被覆盖的旧条目不参与换序。
    if (!sequence.emplace(key, reply).second) return;
    longest = max(longest, key.size());
    for (int t = 0; t < 4; ++t) {
        string transformed;
        for (unsigned char id : key) transformed.push_back(static_cast<char>(transform(t,id)));
        int move = transform(t,reply);
        auto r = position.emplace(boardKey(transformed),move);
        if (!r.second && r.first->second >= 0 && r.first->second != move) {
            // 同一盘面有多个建议时，只走精确顺序库，换序时交给搜索。
            r.first->second = -1;
            ++ambiguous;
        }
    }
}
enum Hit { MISS, LINE, TRANSPOSE };
Hit lookup(int &x, int &y) {
    size_t n = history_moves.size();
    if (!useBook || n > longest || ME != 1 + int(n % 2)) return MISS;
    int count = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) count += B[i][j] != 0;
    if (count != 4 + int(n)) return MISS;
    string key;
    for (size_t i = 0; i < n; ++i) {
        auto p = history_moves[i];
        if (!inside(p.first,p.second) || B[p.first][p.second] != 1 + int(i%2)) return MISS;
        key.push_back(static_cast<char>(p.first * N + p.second));
    }
    for (int t = 0; t < 4; ++t) {
        string k;
        for (unsigned char id : key) k.push_back(static_cast<char>(transform(t,id)));
        auto it = sequence.find(k);
        if (it == sequence.end()) continue;
        int m = transform(t,it->second);
        x = m / N; y = m % N;
        if (!B[x][y]) return LINE;
    }
    auto it = position.find(boardKey(key));
    if (it == position.end() || it->second < 0) return MISS;
    x = it->second / N; y = it->second % N;
    return B[x][y] ? MISS : TRANSPOSE;
}
} // namespace Opening

// 记录按坐标串排序，依次存公共前缀长度、新增长度、新增坐标及应手，每个坐标一字节。启动时还原成上面两个索引。
void loadBook() {
    const auto &all = Assets::data();
    if (all.empty()) { ++Opening::invalid; return; }
    const unsigned char *p = all.data() + Assets::GraphBytes, *end = p + Assets::BookBytes;
    Opening::sequence.reserve(6500);
    Opening::position.reserve(24000);
    string key;
    while (end - p >= 3) {
        size_t same = *p++, extra = *p++;
        if (same > key.size() || extra >= size_t(end - p)) { ++Opening::invalid; return; }
        key.resize(same);
        key.append(reinterpret_cast<const char *>(p), extra);
        p += extra;
        Opening::add(key, *p++);
    }
}

// ================= 黑棋取胜树 =================
// 12×12 自由五子棋。初始四子后黑走 FirstMove，从此按白棋的每一步选择黑方应手。
// 独立验证器枚举 320 条五格窗口，逐一复核合法落子、反杀、成五以及双杀。
// 对于黑已冲四的局面只存必挡点；黑可直接成五或造两个胜点时由 think() 处理。
// 四种保色对称共用一份数据。合并相同的后续子树后按拓扑顺序编号，0 表示叶节点。
// 每行按白棋坐标递增，连续且应手相同的格合成一个闭区间。各列的解码见 Assets。
namespace BlackTree {
constexpr int FirstMove = @FirstMove@;
constexpr unsigned nodesCount = Assets::Rows, edgesCount = Assets::Edges;
static_assert(nodesCount < 65536);
struct Graph {
    const unsigned char *first, *black, *span;
    unsigned short child[edgesCount];
    unsigned offset[nodesCount+1];
    bool load() {
        if (Assets::data().empty()) return false;
        auto size=Assets::data().data();
        first=size+nodesCount;
        black=first+edgesCount;
        span=black+edgesCount;
        auto low=span+edgesCount, high=low+edgesCount;
        unsigned k=0;
        for (unsigned i=0;i<nodesCount;++i) {
            offset[i]=k;
            if (k+size[i]>edgesCount) return false;
            int end=-1;
            for (unsigned j=0;j<size[i];++j,++k) {
                if (first[k]<=end || black[k]>=N*N) return false;
                end=first[k]+span[k];
                if (end>=N*N) return false;
                unsigned delta=low[k]+256u*high[k];
                if (delta>i) return false;
                child[k]=static_cast<unsigned short>(delta?i-delta:0);
            }
        }
        offset[nodesCount]=k;
        return k==edgesCount && !size[0];
    }
    int edge(unsigned node,int white) const {
        unsigned i=offset[node],e=offset[node+1];
        while (i<e && first[i]+span[i]<white) ++i;
        return i<e && first[i]<=white ? int(i) : -1;
    }
};
int reply() {
    const size_t n=history_moves.size();
    if (!useBook || ME!=1 || n%2 || n>=50) return -1;
    if (n==0) return B[FirstMove/N][FirstMove%N] ? -1 : FirstMove;
    static Graph graph;
    static const bool loaded=graph.load();
    if (!loaded) return -1;
    // 只允许完整的交替历史命中。预置局面或偏离策略的历史可退回常规搜索。
    for (int t=0;t<4;++t) {
        auto at=[&](size_t i) {
            auto [x,y]=history_moves[i];
            if (!inside(x,y) || B[x][y]!=1+int(i%2)) return -1;
            return Opening::transform(t,x*N+y);
        };
        if (at(0)!=FirstMove) continue;
        unsigned row=nodesCount-1;
        for (size_t i=1;i<n;i+=2) {
            int k=graph.edge(row,at(i));
            if (k<0) break;
            int b=graph.black[k];
            if (i+1==n) {
                int m=Opening::transform(t,b);
                return B[m/N][m%N] ? -1 : m;
            }
            if (at(i+1)!=b) break;
            row=graph.child[k];
        }
    }
    return -1;
}
} // namespace BlackTree

// ================= 白棋应手表 =================
constexpr int code64(char c) {
    return c>='A'&&c<='Z' ? c-'A' : c>='a'&&c<='z' ? c-'a'+26 : c>='0'&&c<='9' ? c-'0'+52 : c=='+' ? 62 : 63;
}
// 白方应手表，只认原方向、原手序；表外的局面照旧交给开局库和搜索。
// 深度优先排列，每个节点三个字符共 18 位：黑方着法*144+白方应手、是否有后续、是否还有兄弟分支。
namespace WhiteScript {
const char common[] =
@Common@;
// 专用路线：各家程序的启动耗时不同，执白时从答完 OK 到收到首手的等待时间（毫秒）能透露对手是谁。
// 等待时间落在 [low,high] 时改用对应路线，这些路线在该对手的公开对局里守住过。把 Recognize 改成 false 就全部关掉。
// 我方启动越快，等得越久。窗口要按自己程序的启动时间定，改动启动流程后要重新算。
constexpr bool Recognize = true;
@Special@struct Rival { double low, high; const char *line; size_t size; };
constexpr Rival rivals[] = {
@Rivals@};
struct Node { int black, white; bool child, sibling; };
Node at(const char *p) {
    int v = code64(p[0])<<12 | code64(p[1])<<6 | code64(p[2]);
    return {(v>>2)/144, (v>>2)%144, (v&2)!=0, (v&1)!=0};
}
const char *skip(const char *p) {                         // 跳过以 p 为根的整棵子树
    Node n = at(p); p += 3;
    if (n.child) for (;;) { bool more = at(p).sibling; p = skip(p); if (!more) break; }
    return p;
}
int walk(const char *p, size_t size) {
    const size_t n = history_moves.size();
    if (size < 3) return -1;
    for (size_t i = 0; i < n; i += 2) {
        auto [x,y] = history_moves[i];
        if (!inside(x,y) || B[x][y] != 1) return -1;
        Node k = at(p);
        while (k.black != x*N+y) { if (!k.sibling) return -1; p = skip(p); k = at(p); }
        if (i+1 == n) return B[k.white/N][k.white%N] ? -1 : k.white;
        auto [r,c] = history_moves[i+1];
        if (!inside(r,c) || B[r][c] != 2 || r*N+c != k.white || !k.child) return -1;
        p += 3;
    }
    return -1;
}
int reply() {
    if (!useBook || ME != 2 || history_moves.size()%2 == 0) return -1;
    if (Recognize && firstWait >= 0) for (const Rival &r : rivals) if (firstWait >= r.low && firstWait <= r.high) {
        int m = walk(r.line,r.size);
        if (m >= 0) return m;
    }
    return walk(common,sizeof common-1);
}
} // namespace WhiteScript

// ================= 白棋推演库 =================
// 每条 6 字节：40 位局面键 + 8 位应手，按键递增排列。局面键是全部棋子散列值之和的高 40 位，
// 初盘有四种对称，各查一次，所以换了方向或手序也能命中。
namespace DeepBook {
constexpr size_t Count = @DeepCount@;
unsigned long long mix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
int reply() {
    if (!Count || !useBook || ME != 2 || history_moves.size() % 2 == 0) return -1;
    static const vector<unsigned char> table = decode85(Assets::deepText, Count * 6);
    auto record = [&](size_t i) {
        unsigned long long v = 0;
        for (int j = 0; j < 6; ++j) v = v << 8 | table[i*6 + j];
        return v;
    };
    for (int t = 0; t < 4; ++t) {
        unsigned long long h = 0;
        for (int id = 0; id < N*N; ++id)
            if (cells[id]) h += mix((unsigned long long)(cells[id] - 1) * N*N + Opening::transform(t, id));
        const unsigned long long key = h >> 24;
        size_t lo = 0, hi = Count;
        while (lo < hi) { size_t mid = (lo + hi) / 2; if (record(mid) >> 8 < key) lo = mid + 1; else hi = mid; }
        if (lo == Count || record(lo) >> 8 != key) continue;
        int m = Opening::transform(t, int(record(lo) & 255));      // 每种对称变换都是自己的逆
        if (m < N*N && !cells[m]) return m;
    }
    return -1;
}
} // namespace DeepBook

