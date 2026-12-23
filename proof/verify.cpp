// Standalone verifier for a Black winning strategy in 12x12 free-style Gomoku.
// Shares no code with the engine: a plain board, and five-in-a-row found by walking lines.
//
//   c++ -std=c++17 -O3 verify.cpp -o verify
//   ./verify strategy.bin FIRST_MOVE [shard shards]        cell index = row * 12 + column
//
// strategy.bin is a depth-first listing for the position after Black's first move:
//   node := { white_move  black_reply  node } 255          white moves in increasing order
// A White move that is not listed claims that Black wins on the spot, either by making five
// or by making two separate five-threats while White has none. Every claim is checked here.
#include <cstdio>
#include <cstdlib>
#include <vector>
const int N = 12, CELLS = N * N;
char cell[N + 2][N + 2];                               // 0 empty, 1 Black, 2 White, 3 border
const int DR[4] = {0, 1, 1, 1}, DC[4] = {1, 0, 1, -1};
std::vector<unsigned char> tree;
size_t at = 0;
long long positions = 0, listed = 0, finished = 0;

[[noreturn]] void fail(const char *why) { std::printf("REJECTED: %s (byte %zu)\n", why, at); std::exit(1); }
char &on(int m) { return cell[m / N + 1][m % N + 1]; }
int next() { if (at >= tree.size()) fail("file ends early"); return tree[at++]; }

// Would a stone of this colour on the empty cell m complete five or more in a row?
bool makesFive(int m, int colour) {
    const int r = m / N + 1, c = m % N + 1;
    for (int d = 0; d < 4; d++) {
        int run = 1;
        for (int s = -1; s <= 1; s += 2)
            for (int y = r + s * DR[d], x = c + s * DC[d]; cell[y][x] == colour; y += s * DR[d], x += s * DC[d]) run++;
        if (run >= 5) return true;
    }
    return false;
}
int fivePoints(int colour, int *where = nullptr) {     // how many cells win at once for this colour
    int n = 0;
    for (int m = 0; m < CELLS; m++) if (!on(m) && makesFive(m, colour)) { if (where) *where = m; n++; }
    return n;
}
// Black to move: can he win by five, or by a move that leaves two five-points and White none?
bool winsOnTheSpot() {
    if (fivePoints(1)) return true;
    int w = -1;
    const int whites = fivePoints(2, &w);
    if (whites > 1) return false;
    for (int m = 0; m < CELLS; m++) {
        if (on(m) || (whites && m != w)) continue;     // a White five-threat has to be blocked
        const int r = m / N + 1, c = m % N + 1;
        on(m) = 1;
        int n = 0;                                     // a new five-point lies on a line through m, within 4 cells
        for (int d = 0; d < 4 && n < 2; d++)
            for (int k = -4; k <= 4; k++) {
                const int y = r + k * DR[d], x = c + k * DC[d];
                if (!k || y < 1 || y > N || x < 1 || x > N || cell[y][x]) continue;
                if (makesFive((y - 1) * N + x - 1, 1)) n++;
            }
        on(m) = 0;
        if (n >= 2) return true;
    }
    return false;
}
void skip() { for (;;) { if (next() == 255) return; next(); skip(); } }

void visit(int depth, int shard, int shards) {         // White to move
    if (fivePoints(2)) fail("White can make five");
    int block = -1;
    const int threats = fivePoints(1, &block);
    if (threats < 2)                                   // with two threats White cannot stop both: won
        for (int m = 0; m < CELLS; m++) {
            if (on(m) || (threats && m != block)) continue;        // ignoring a threat loses at once
            int reply = -1;
            if (at < tree.size() && tree[at] == m) { at++; reply = next(); }
            if (!depth && m % shards != shard) { if (reply >= 0) skip(); continue; }
            on(m) = 2;
            positions++;
            if (reply < 0) { if (!winsOnTheSpot()) fail("unlisted White move is not an immediate win"); finished++; }
            else {
                if (reply >= CELLS || on(reply)) fail("illegal Black reply");
                on(reply) = 1; listed++;
                visit(depth + 1, shard, shards);
                on(reply) = 0;
            }
            on(m) = 0;
        }
    if (next() != 255) fail("unexpected entry");
}
int main(int argc, char **argv) {
    if (argc < 3) { std::puts("usage: verify strategy.bin FIRST_MOVE [shard shards]"); return 2; }
    if (FILE *f = std::fopen(argv[1], "rb")) { for (int c; (c = std::fgetc(f)) != EOF;) tree.push_back(c); std::fclose(f); }
    else { std::puts("cannot open the strategy file"); return 2; }
    for (int i = 0; i < N + 2; i++) cell[0][i] = cell[N + 1][i] = cell[i][0] = cell[i][N + 1] = 3;
    on(5 * N + 6) = on(6 * N + 5) = 1;                 // prescribed opening: Black (5,6) (6,5), White (5,5) (6,6)
    on(5 * N + 5) = on(6 * N + 6) = 2;
    const int first = std::atoi(argv[2]);
    if (first < 0 || first >= CELLS || on(first)) fail("illegal first move");
    on(first) = 1;
    visit(0, argc > 4 ? std::atoi(argv[3]) : 0, argc > 4 ? std::atoi(argv[4]) : 1);
    if (at != tree.size()) fail("trailing data");
    std::printf("OK %lld White moves checked, %lld answered from the file, %lld won on the spot\n", positions, listed, finished);
}
