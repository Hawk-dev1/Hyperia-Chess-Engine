/*
 * Hyperia v2: a UCI chess engine with NNUE eval, by Hawkdev1.
 * carries on from my old HCE line. net is (768->96)x2->1 screlu, lazy smp,
 * fail soft PVS. bench == 4003360.
 * build: g++ -O3 -march=native -DNDEBUG -std=c++17 -pthread -static -o Hyperia_v2.exe Hyperia_v2.cpp
 */

#include <iostream>
#include <string>
#include <sstream>
#include <algorithm>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <atomic>
#include <thread>
#include <vector>
#include <memory>
#include <fstream>
#include <cstdlib>
#if defined(__AVX2__)
  #include <immintrin.h>
#endif
#ifdef _WIN32
  #include <windows.h>
  #include <io.h>
  #include <fcntl.h>
#else
  #include <sys/select.h>
  #include <unistd.h>
#endif

using namespace std;

typedef uint64_t U64;

// types & constants

enum { WHITE, BLACK };
enum { PAWN = 1, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum {
    A1, B1, C1, D1, E1, F1, G1, H1,
    A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3,
    A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5,
    A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7,
    A8, B8, C8, D8, E8, F8, G8, H8,
    NO_SQ = 64
};
enum { WKCAS = 1, WQCAS = 2, BKCAS = 4, BQCAS = 8 };

typedef uint16_t Move;

inline Move packMove(int from, int to, int type = 0, int promo = 0) {
    return (Move)(from | (to << 6) | (type << 12) | (promo << 14));
}
inline int fromSq(Move m)  { return m & 63; }
inline int toSq(Move m)    { return (m >> 6) & 63; }
inline int moveFlag(Move m)  { return (m >> 12) & 3; }
inline int promoOf(Move m) { return ((m >> 14) & 3) + KNIGHT; }

const Move MOVE_NONE = 0;

inline int makePiece(int color, int pieceType) { return (color << 3) | pieceType; }
inline int typeOf(int piece)                { return piece & 7; }
inline int colorOf(int piece)               { return piece >> 3; }
inline int fileOf(int sq)                   { return sq & 7; }
inline int rankOf(int sq)                   { return sq >> 3; }
inline int squareAt(int file, int rank)         { return (rank << 3) | file; }

const int INF_SCORE  = 32001;
const int MATE_SCORE = 32000;
const int MAX_PLY    = 128;
const int MAX_MOVES  = 256;
const int TT_NO_EVAL = -32768; // no-eval sentinel (INT16_MIN)

// bitboard utilities

const U64 FileABB    = 0x0101010101010101ULL;
const U64 FileBBB    = FileABB << 1;
const U64 FileGBB    = FileABB << 6;
const U64 FileHBB    = FileABB << 7;
const U64 LightSqBB  = 0x55AA55AA55AA55AAULL;
const U64 DarkSqBB   = 0xAA55AA55AA55AA55ULL;
const U64 Rank1BB    = 0xFFULL;
const U64 Rank3BB    = Rank1BB << 16;
const U64 Rank6BB    = Rank1BB << 40;
const U64 Rank8BB    = Rank1BB << 56;

inline U64 sqBB(int sq)       { return 1ULL << sq; }
inline int popcount(U64 b)    { return __builtin_popcountll(b); }
inline int lsb(U64 b)         { return __builtin_ctzll(b); }
inline int popLsb(U64& b)     { int sq = lsb(b); b &= b - 1; return sq; }

// nnue: net, accumulator, simd inference.
// embedded (768->96)x2->1 perspective net, bullet trained. QA=255 QB=64 SCALE=400.
// accumulators kept incremental across make/unmake. screlu(x)*w == x*(x*w) via
// madd(v, mullo(v,w)); only exact while |w| <= 128 (net tops out at 127). scalar
// path matches avx2 exactly. simd layout follows Sp00ph/icarus + algorithmica.org/hpc/simd.
#include "nnue_weights_v2.h"
namespace nnue {
    // HL_REAL = trained neurons; HL = padded up to a multiple of 16 for the AVX2 loops.
    // pad lanes are zero (net() below) so eval is bit-identical to the unpadded net.
    constexpr int HL_REAL = 96;
    constexpr int HL = (HL_REAL + 15) / 16 * 16;
    constexpr int QA = 255, QB = 64, SCALE = 400;
    static_assert(HL % 16 == 0, "AVX2 path processes 16 int16 lanes at a time");

    struct Net {
        int16_t l0w[768][HL];   // feature weights (feature-major; pad cols 0)
        int16_t l0b[HL];        // feature bias
        int16_t l1w[2 * HL];    // output weights: STM [0,HL_REAL), NTM [HL,HL+HL_REAL)
        int16_t l1b;            // output bias
    };
    // scatter the HL_REAL-wide packed file into the HL-wide padded struct, zeroing pads.
    static_assert(sizeof(nnue_weights) >= (size_t)(768 * HL_REAL + HL_REAL + 2 * HL_REAL + 1) * 2,
                  "embedded weights header too small for HL_REAL");
    inline const Net& net() {
        static const Net n = [] {
            Net t;
            std::memset(&t, 0, sizeof(Net));
            const int16_t* s = reinterpret_cast<const int16_t*>(nnue_weights);
            size_t o = 0;
            for (int f = 0; f < 768; f++)
                for (int i = 0; i < HL_REAL; i++) t.l0w[f][i] = s[o++];
            for (int i = 0; i < HL_REAL; i++) t.l0b[i]      = s[o++];
            for (int i = 0; i < HL_REAL; i++) t.l1w[i]      = s[o++];   // STM weights
            for (int i = 0; i < HL_REAL; i++) t.l1w[HL + i] = s[o++];   // NTM weights
            t.l1b = s[o++];
            return t;
        }();
        return n;
    }

    // side-relative accumulator (one per perspective). 32-byte aligned for AVX2 loads.
    struct Accumulator {
        alignas(32) int16_t acc[2][HL];
    };

    // perspective feature index for one piece. t = pieceType-1, sq LERF.
    inline int featureW(int c, int t, int sq) { return (c == WHITE ? 0 : 384) + t * 64 + sq; }
    inline int featureB(int c, int t, int sq) { return (c == BLACK ? 0 : 384) + t * 64 + (sq ^ 56); }

    inline int screlu(int x) { int y = x < 0 ? 0 : (x > QA ? QA : x); return y * y; }

    inline void accCopy(Accumulator& dst, const Accumulator& src) {
#if defined(__AVX2__)
        for (int p = 0; p < 2; p++)
            for (int i = 0; i < HL; i += 16)
                _mm256_store_si256((__m256i*)(dst.acc[p] + i),
                                   _mm256_load_si256((const __m256i*)(src.acc[p] + i)));
#else
        std::memcpy(&dst, &src, sizeof(Accumulator));
#endif
    }

    // a += feature row (fW white persp, fB black persp).
    inline void accAdd(Accumulator& a, int fW, int fB) {
        const Net& N = net();
        const int16_t* w0 = N.l0w[fW];
        const int16_t* w1 = N.l0w[fB];
#if defined(__AVX2__)
        for (int i = 0; i < HL; i += 16) {
            _mm256_store_si256((__m256i*)(a.acc[0] + i),
                _mm256_add_epi16(_mm256_load_si256((const __m256i*)(a.acc[0] + i)),
                                 _mm256_loadu_si256((const __m256i*)(w0 + i))));
            _mm256_store_si256((__m256i*)(a.acc[1] + i),
                _mm256_add_epi16(_mm256_load_si256((const __m256i*)(a.acc[1] + i)),
                                 _mm256_loadu_si256((const __m256i*)(w1 + i))));
        }
#else
        for (int i = 0; i < HL; i++) { a.acc[0][i] += w0[i]; a.acc[1][i] += w1[i]; }
#endif
    }

    // a -= feature row.
    inline void accSub(Accumulator& a, int fW, int fB) {
        const Net& N = net();
        const int16_t* w0 = N.l0w[fW];
        const int16_t* w1 = N.l0w[fB];
#if defined(__AVX2__)
        for (int i = 0; i < HL; i += 16) {
            _mm256_store_si256((__m256i*)(a.acc[0] + i),
                _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(a.acc[0] + i)),
                                 _mm256_loadu_si256((const __m256i*)(w0 + i))));
            _mm256_store_si256((__m256i*)(a.acc[1] + i),
                _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(a.acc[1] + i)),
                                 _mm256_loadu_si256((const __m256i*)(w1 + i))));
        }
#else
        for (int i = 0; i < HL; i++) { a.acc[0][i] -= w0[i]; a.acc[1][i] -= w1[i]; }
#endif
    }

    // add/remove a piece on a square in an accumulator.
    inline void accAddPiece(Accumulator& a, int pc, int sq) {
        int c = colorOf(pc), t = typeOf(pc) - 1;
        accAdd(a, featureW(c, t, sq), featureB(c, t, sq));
    }
    inline void accSubPiece(Accumulator& a, int pc, int sq) {
        int c = colorOf(pc), t = typeOf(pc) - 1;
        accSub(a, featureW(c, t, sq), featureB(c, t, sq));
    }

    // acc = bias (start of a from-scratch refresh).
    inline void accInit(Accumulator& a) {
        const Net& N = net();
        for (int i = 0; i < HL; i++) { a.acc[0][i] = N.l0b[i]; a.acc[1][i] = N.l0b[i]; }
    }

    // output layer: stm-relative centipawn eval. bit-exact across avx2/scalar.
    inline int forward(const Accumulator& a, int stm) {
        const Net& N = net();
        const int16_t* us   = a.acc[stm];
        const int16_t* them = a.acc[stm ^ 1];
        int out;
#if defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa   = _mm256_set1_epi16((int16_t)QA);
        __m256i sum = _mm256_setzero_si256();
        for (int i = 0; i < HL; i += 16) {
            __m256i u  = _mm256_load_si256((const __m256i*)(us + i));
            __m256i t  = _mm256_load_si256((const __m256i*)(them + i));
            __m256i uw = _mm256_loadu_si256((const __m256i*)(N.l1w + i));
            __m256i tw = _mm256_loadu_si256((const __m256i*)(N.l1w + HL + i));
            u = _mm256_max_epi16(zero, _mm256_min_epi16(qa, u));   // clamp to [0, QA]
            t = _mm256_max_epi16(zero, _mm256_min_epi16(qa, t));
            // screlu(x)*w = x*(x*w); x*w fits int16 since x<=255 and |w|<=127.
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(u, _mm256_mullo_epi16(u, uw)));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(t, _mm256_mullo_epi16(t, tw)));
        }
        // hsum 8 int32 lanes
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum),
                                  _mm256_extracti128_si256(sum, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xEE));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x55));
        out = _mm_cvtsi128_si32(s);
#else
        out = 0;
        for (int i = 0; i < HL; i++) out += screlu(us[i])   * N.l1w[i];
        for (int i = 0; i < HL; i++) out += screlu(them[i]) * N.l1w[HL + i];
#endif
        out /= QA;
        out += N.l1b;
        out *= SCALE;
        out /= (QA * QB);
        return out;
    }
}

// attack tables

U64 PawnAttacks[2][64], KnightAttacks[64], KingAttacks[64];
U64 BishopTable[64][512], RookTable[64][4096];

struct MagicEntry { U64 mask, magic; int shift; };
MagicEntry BishopMagics[64], RookMagics[64];

inline U64 bishopAttacks(int sq, U64 occ) {
    occ &= BishopMagics[sq].mask;
    return BishopTable[sq][(occ * BishopMagics[sq].magic) >> BishopMagics[sq].shift];
}
inline U64 rookAttacks(int sq, U64 occ) {
    occ &= RookMagics[sq].mask;
    return RookTable[sq][(occ * RookMagics[sq].magic) >> RookMagics[sq].shift];
}
inline U64 queenAttacks(int sq, U64 occ) { return bishopAttacks(sq, occ) | rookAttacks(sq, occ); }

U64 slidingAttacks(int sq, U64 occ, bool bish) {
    U64 result = 0;
    int dr[] = { 1,  1, -1, -1,  1, -1,  0,  0 };
    int df[] = { 1, -1,  1, -1,  0,  0,  1, -1 };
    int start = bish ? 0 : 4;
    int end   = bish ? 4 : 8;
    for (int d = start; d < end; d++) {
        int cr = rankOf(sq) + dr[d];
        int cf = fileOf(sq) + df[d];
        while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
            int s = squareAt(cf, cr);
            result |= sqBB(s);
            if (occ & sqBB(s)) break;
            cr += dr[d];
            cf += df[d];
        }
    }
    return result;
}

U64 blockerMask(int sq, bool bish) {
    U64 result = 0;
    int dr[] = { 1,  1, -1, -1,  1, -1,  0,  0 };
    int df[] = { 1, -1,  1, -1,  0,  0,  1, -1 };
    int start = bish ? 0 : 4;
    int end   = bish ? 4 : 8;
    for (int d = start; d < end; d++) {
        int cr = rankOf(sq) + dr[d];
        int cf = fileOf(sq) + df[d];
        while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
            int nr = cr + dr[d], nf = cf + df[d];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8)
                result |= sqBB(squareAt(cf, cr));
            cr += dr[d];
            cf += df[d];
        }
    }
    return result;
}

U64 occFromIndex(int idx, U64 mask) {
    U64 occ = 0;
    while (mask) {
        int sq = popLsb(mask);
        if (idx & 1) occ |= sqBB(sq);
        idx >>= 1;
    }
    return occ;
}

U64 randState = 1070372ULL;
U64 rand64()    { randState ^= randState >> 12; randState ^= randState << 25; randState ^= randState >> 27; return randState * 2685821657736338717ULL; }
U64 sparseRand(){ return rand64() & rand64() & rand64(); }

void buildMagics() {
    for (int isBish = 0; isBish <= 1; isBish++) {
        for (int sq = 0; sq < 64; sq++) {
            U64 mask  = blockerMask(sq, isBish);
            int bits  = popcount(mask);
            int shift = 64 - bits;
            int sz    = 1 << bits;

            U64 occ[4096], atk[4096];
            for (int i = 0; i < sz; i++) {
                occ[i] = occFromIndex(i, mask);
                atk[i] = slidingAttacks(sq, occ[i], isBish);
            }

            while (true) {
                U64 magic = sparseRand();
                if (popcount((mask * magic) & 0xFF00000000000000ULL) < 6) continue;

                U64* tbl = isBish ? BishopTable[sq] : RookTable[sq];
                int  mx  = isBish ? 512 : 4096;
                memset(tbl, 0, sizeof(U64) * mx);

                bool ok = true;
                for (int i = 0; i < sz; i++) {
                    int idx = (int)((occ[i] * magic) >> shift);
                    if (!tbl[idx])
                        tbl[idx] = atk[i];
                    else if (tbl[idx] != atk[i]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    (isBish ? BishopMagics[sq] : RookMagics[sq]) = { mask, magic, shift };
                    break;
                }
            }
        }
    }
}

void buildAttackTables() {
    for (int sq = 0; sq < 64; sq++) {
        U64 bb = sqBB(sq);
        PawnAttacks[WHITE][sq] = ((bb << 7) & ~FileHBB) | ((bb << 9) & ~FileABB);
        PawnAttacks[BLACK][sq] = ((bb >> 9) & ~FileHBB) | ((bb >> 7) & ~FileABB);
        KnightAttacks[sq] = ((bb << 17) & ~FileABB)
                      | ((bb << 15) & ~FileHBB)
                      | ((bb << 10) & ~(FileABB | FileBBB))
                      | ((bb <<  6) & ~(FileGBB | FileHBB))
                      | ((bb >> 15) & ~FileABB)
                      | ((bb >> 17) & ~FileHBB)
                      | ((bb >>  6) & ~(FileABB | FileBBB))
                      | ((bb >> 10) & ~(FileGBB | FileHBB));
        KingAttacks[sq] = (bb << 8) | (bb >> 8)
                    | ((bb << 1) & ~FileABB) | ((bb >> 1) & ~FileHBB)
                    | ((bb << 9) & ~FileABB) | ((bb << 7) & ~FileHBB)
                    | ((bb >> 7) & ~FileABB) | ((bb >> 9) & ~FileHBB);
    }
    buildMagics();
}

// zobrist

U64 ZobristPiece[16][64], ZobristCastle[16], ZobristEp[8], ZobristSide;

void buildZobrist() {
    U64 s = 8367482183826ULL;
    auto r = [&]() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; };
    for (int p = 0; p < 16; p++)
        for (int sq = 0; sq < 64; sq++)
            ZobristPiece[p][sq] = r();
    for (int i = 0; i < 16; i++) ZobristCastle[i] = r();
    for (int i = 0; i < 8; i++)  ZobristEp[i] = r();
    ZobristSide = r();
}

// piece values
// PeSTO midgame values; used only for the NMP non-pawn-material guard.
const int mgVal[7] = { 0, 82, 337, 365, 477, 1025, 0 };

// lmr table

int LmrTable[64][64];

void buildLmrTable() {
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++)
            LmrTable[d][m] = max(1, (int)(0.77 + log(d) * log(m) / 2.36));
}

// castle mask

int CastleRights[64];

void buildCastleMasks() {
    for (int i = 0; i < 64; i++) CastleRights[i] = 15;
    CastleRights[A1] = ~WQCAS & 15;
    CastleRights[E1] = ~(WKCAS | WQCAS) & 15;
    CastleRights[H1] = ~WKCAS & 15;
    CastleRights[A8] = ~BQCAS & 15;
    CastleRights[E8] = ~(BKCAS | BQCAS) & 15;
    CastleRights[H8] = ~BKCAS & 15;
}

// position

struct Position {
    U64 pBB[7], cBB[2];
    int board[64];
    int stm, castling, enPas, halfmoves, fullmoves;
    U64 hash, pawnKey;

    struct Undo {
        int castling, enPas, halfmoves, captured;
        U64 hash, pawnKey;
    };
    Undo undoStack[1024];
    int ply, gamePly;
    U64 hashHist[4096];

    // nnue accumulator stack, indexed by ply (parallel to undoStack). heap-allocated
    // in loadFen(); +headroom for the accs[ply+1] write.
    static const int ACC_STACK = 1088;
    nnue::Accumulator* accs = nullptr;

    Position() = default;
    ~Position() { delete[] accs; }
    Position(const Position&) = delete;            // owns accs; must never be copied
    Position& operator=(const Position&) = delete;

    void rebuildAccumulator();                     // rebuild accs[ply] from the board

    U64 allPieces() const { return cBB[WHITE] | cBB[BLACK]; }

    void clear() {
        memset(pBB, 0, sizeof(pBB));
        memset(cBB, 0, sizeof(cBB));
        memset(board, 0, sizeof(board));
        stm = 0; castling = 0; enPas = NO_SQ;
        halfmoves = 0; fullmoves = 1;
        hash = 0; pawnKey = 0;
        ply = 0; gamePly = 0;
    }

    void addPieceAt(int pc, int sq) {
        int pt = typeOf(pc), c = colorOf(pc);
        board[sq] = pc;
        pBB[pt] |= sqBB(sq);
        cBB[c]  |= sqBB(sq);
        hash ^= ZobristPiece[pc][sq];
        if (pt == PAWN) pawnKey ^= ZobristPiece[pc][sq];
    }

    void clearSquare(int sq) {
        int pc = board[sq], pt = typeOf(pc), c = colorOf(pc);
        board[sq] = 0;
        pBB[pt] ^= sqBB(sq);
        cBB[c]  ^= sqBB(sq);
        hash ^= ZobristPiece[pc][sq];
        if (pt == PAWN) pawnKey ^= ZobristPiece[pc][sq];
    }

    void relocatePiece(int from, int to) {
        int pc = board[from], pt = typeOf(pc), c = colorOf(pc);
        hash ^= ZobristPiece[pc][from] ^ ZobristPiece[pc][to];
        if (pt == PAWN) pawnKey ^= ZobristPiece[pc][from] ^ ZobristPiece[pc][to];
        U64 ft = sqBB(from) | sqBB(to);
        board[from] = 0;
        board[to]   = pc;
        pBB[pt] ^= ft;
        cBB[c]  ^= ft;
    }

    bool squareAttacked(int sq, int by) const {
        U64 occ = allPieces();
        if (PawnAttacks[by ^ 1][sq] & pBB[PAWN]  & cBB[by]) return true;
        if (KnightAttacks[sq]       & pBB[KNIGHT] & cBB[by]) return true;
        if (KingAttacks[sq]         & pBB[KING]   & cBB[by]) return true;
        if (bishopAttacks(sq, occ)  & (pBB[BISHOP] | pBB[QUEEN]) & cBB[by]) return true;
        if (rookAttacks(sq, occ)    & (pBB[ROOK]   | pBB[QUEEN]) & cBB[by]) return true;
        return false;
    }

    bool kingInCheck() const {
        return squareAttacked(lsb(pBB[KING] & cBB[stm]), stm ^ 1);
    }

    void loadFen(const string& fen) {
        clear();
        istringstream ss(fen);
        string bd, sd, cas, ep;
        ss >> bd >> sd >> cas >> ep >> halfmoves >> fullmoves;

        int sq = 56;
        for (char c : bd) {
            if (c == '/') {
                sq -= 16;
            } else if (c >= '1' && c <= '8') {
                sq += c - '0';
            } else {
                int pc = 0;
                switch (c) {
                    case 'P': pc = makePiece(WHITE, PAWN);   break;
                    case 'N': pc = makePiece(WHITE, KNIGHT); break;
                    case 'B': pc = makePiece(WHITE, BISHOP); break;
                    case 'R': pc = makePiece(WHITE, ROOK);   break;
                    case 'Q': pc = makePiece(WHITE, QUEEN);  break;
                    case 'K': pc = makePiece(WHITE, KING);   break;
                    case 'p': pc = makePiece(BLACK, PAWN);   break;
                    case 'n': pc = makePiece(BLACK, KNIGHT); break;
                    case 'b': pc = makePiece(BLACK, BISHOP); break;
                    case 'r': pc = makePiece(BLACK, ROOK);   break;
                    case 'q': pc = makePiece(BLACK, QUEEN);  break;
                    case 'k': pc = makePiece(BLACK, KING);   break;
                }
                addPieceAt(pc, sq);
                sq++;
            }
        }

        stm = (sd == "w") ? WHITE : BLACK;
        castling = 0;
        for (char c : cas) {
            if (c == 'K') castling |= WKCAS;
            if (c == 'Q') castling |= WQCAS;
            if (c == 'k') castling |= BKCAS;
            if (c == 'q') castling |= BQCAS;
        }
        enPas = (ep != "-") ? squareAt(ep[0] - 'a', ep[1] - '1') : NO_SQ;

        hash ^= ZobristCastle[castling];
        if (enPas != NO_SQ) hash ^= ZobristEp[fileOf(enPas)];
        if (stm == BLACK)  hash ^= ZobristSide;
        hashHist[0] = hash;

        if (!accs) accs = new nnue::Accumulator[ACC_STACK];
        rebuildAccumulator(); // ply==0: build accs[0]
    }

    // clone full state and rebuild the accumulator. seeds each lazy smp worker from
    // the GUI root (undoStack not copied: search only reads slots it wrote itself).
    void cloneFrom(const Position& o) {
        memcpy(pBB,   o.pBB,   sizeof(pBB));
        memcpy(cBB,   o.cBB,   sizeof(cBB));
        memcpy(board, o.board, sizeof(board));
        stm = o.stm; castling = o.castling; enPas = o.enPas;
        halfmoves = o.halfmoves; fullmoves = o.fullmoves;
        hash = o.hash; pawnKey = o.pawnKey;
        ply = o.ply; gamePly = o.gamePly;
        int n = gamePly + 1; if (n > 4096) n = 4096;
        memcpy(hashHist, o.hashHist, sizeof(U64) * n);
        if (!accs) accs = new nnue::Accumulator[ACC_STACK];
        rebuildAccumulator(); // build accs[ply]
    }

    bool playMove(Move m) {
        int from     = fromSq(m), to = toSq(m), type = moveFlag(m);
        int pc       = board[from];
        int captured = (type == 2) ? makePiece(stm ^ 1, PAWN) : board[to];

        Undo& u = undoStack[ply];
        u = { castling, enPas, halfmoves, captured, hash, pawnKey };

        // NNUE: accs[ply+1] = accs[ply] + this move's feature deltas. uses pre-move
        // identities (stm not yet flipped, board not yet mutated).
        {
            nnue::Accumulator& na = accs[ply + 1];
            nnue::accCopy(na, accs[ply]);
            nnue::accSubPiece(na, pc, from);
            if (type == 2)                                       // en passant
                nnue::accSubPiece(na, makePiece(stm ^ 1, PAWN), to + (stm == WHITE ? -8 : 8));
            else if (captured)
                nnue::accSubPiece(na, captured, to);
            if (type == 1)                                       // promotion
                nnue::accAddPiece(na, makePiece(stm, promoOf(m)), to);
            else
                nnue::accAddPiece(na, pc, to);
            if (type == 3) {                                     // castling: rook
                if (to > from) { nnue::accSubPiece(na, makePiece(stm, ROOK), from + 3);
                                 nnue::accAddPiece(na, makePiece(stm, ROOK), from + 1); }
                else           { nnue::accSubPiece(na, makePiece(stm, ROOK), from - 4);
                                 nnue::accAddPiece(na, makePiece(stm, ROOK), from - 1); }
            }
        }

        if (type == 2)     clearSquare(to + (stm == WHITE ? -8 : 8)); // en passant
        else if (captured) clearSquare(to);

        relocatePiece(from, to);

        if (type == 1) {                                              // promotion
            clearSquare(to);
            addPieceAt(makePiece(stm, promoOf(m)), to);
        }
        if (type == 3) {                                              // castling: rook
            if (to > from) relocatePiece(from + 3, from + 1);
            else           relocatePiece(from - 4, from - 1);
        }

        hash ^= ZobristCastle[castling];
        castling &= CastleRights[from] & CastleRights[to];
        hash ^= ZobristCastle[castling];

        if (enPas != NO_SQ) { hash ^= ZobristEp[fileOf(enPas)]; enPas = NO_SQ; }
        if (typeOf(pc) == PAWN && abs(to - from) == 16) {
            enPas = (from + to) / 2;
            hash ^= ZobristEp[fileOf(enPas)];
        }

        halfmoves = (typeOf(pc) == PAWN || captured) ? 0 : halfmoves + 1;
        stm ^= 1;
        hash ^= ZobristSide;
        if (stm == WHITE) fullmoves++;
        ply++;
        gamePly++;

        // legality: own king left in check?
        if (squareAttacked(lsb(pBB[KING] & cBB[stm ^ 1]), stm)) {
            undoMove(m);
            return false;
        }
        if (gamePly < 4096) hashHist[gamePly] = hash;
        return true;
    }

    void undoMove(Move m) {
        ply--;
        gamePly--;
        stm ^= 1;
        if (stm == BLACK) fullmoves--;

        int from = fromSq(m), to = toSq(m), type = moveFlag(m);
        Undo& u  = undoStack[ply];

        if (type == 1) { clearSquare(to); addPieceAt(makePiece(stm, PAWN), to); } // undo promo
        relocatePiece(to, from);
        if (type == 2)       addPieceAt(u.captured, to + (stm == WHITE ? -8 : 8)); // restore EP pawn
        else if (u.captured) addPieceAt(u.captured, to);
        if (type == 3) {                                              // restore rook
            if (to > from) relocatePiece(from + 1, from + 3);
            else           relocatePiece(from - 1, from - 4);
        }

        castling  = u.castling;
        enPas      = u.enPas;
        halfmoves = u.halfmoves;
        hash      = u.hash;
        pawnKey  = u.pawnKey;
    }

    void playNull() {
        Undo& u = undoStack[ply];
        u = { castling, enPas, halfmoves, 0, hash, pawnKey };
        if (enPas != NO_SQ) { hash ^= ZobristEp[fileOf(enPas)]; enPas = NO_SQ; }
        stm ^= 1;
        hash ^= ZobristSide;
        nnue::accCopy(accs[ply + 1], accs[ply]); // null: board/acc unchanged
        ply++;
        gamePly++;
        if (gamePly < 4096) hashHist[gamePly] = hash;
    }

    void undoNull() {
        ply--;
        gamePly--;
        stm ^= 1;
        Undo& u   = undoStack[ply];
        castling  = u.castling;
        enPas      = u.enPas;
        halfmoves = u.halfmoves;
        hash      = u.hash;
        pawnKey  = u.pawnKey;
    }

    // 2-fold in search (ply>0), 3-fold from root.
    bool hasRepetition() const {
        int count = 0;
        for (int i = gamePly - 2; i >= max(0, gamePly - halfmoves); i -= 2) {
            if (hashHist[i] == hash) {
                count++;
                if (ply > 0)    return true;
                if (count >= 2) return true;
            }
        }
        return false;
    }

    bool isDrawn() const {
        if (halfmoves >= 100) return true;
        if (hasRepetition())   return true;
        if (pBB[PAWN] | pBB[ROOK] | pBB[QUEEN]) return false;
        int n = popcount(pBB[KNIGHT]), b = popcount(pBB[BISHOP]);
        if (n + b <= 1) return true; // KvK, KNvK, KBvK
        // KNN vs K
        if (b == 0 && n == 2
            && (popcount(cBB[WHITE]) == 3 || popcount(cBB[BLACK]) == 3)) return true;
        // KB vs KB, same-colour: draw
        if (n == 0 && b == 2 && popcount(pBB[BISHOP] & cBB[WHITE]) == 1) {
            U64 bs = pBB[BISHOP];
            if (((bs & LightSqBB) == bs) || ((bs & DarkSqBB) == bs)) return true;
        }
        // K + same-colour bishops vs K
        if (n == 0 && b >= 2) {
            U64 bs = pBB[BISHOP];
            if (((bs & LightSqBB) == bs) || ((bs & DarkSqBB) == bs)) {
                if (popcount(cBB[WHITE]) == 1 || popcount(cBB[BLACK]) == 1) return true;
            }
        }
        return false;
    }

    int nonPawnMaterial(int c) const {
        return popcount(pBB[KNIGHT] & cBB[c]) * mgVal[KNIGHT]
             + popcount(pBB[BISHOP] & cBB[c]) * mgVal[BISHOP]
             + popcount(pBB[ROOK]   & cBB[c]) * mgVal[ROOK]
             + popcount(pBB[QUEEN]  & cBB[c]) * mgVal[QUEEN];
    }
};

// move generation

struct MoveList {
    Move moves[MAX_MOVES];
    int  scores[MAX_MOVES];
    int  count = 0;
    void add(Move m) { moves[count++] = m; }
};

void genMoves(const Position& pos, MoveList& ml) {
    int us   = pos.stm, them = us ^ 1;
    U64 our  = pos.cBB[us], their = pos.cBB[them];
    U64 occ  = our | their, empty = ~occ;
    U64 pawns = pos.pBB[PAWN] & our;

    if (us == WHITE) {
        U64 p1 = (pawns << 8) & empty;
        U64 p2 = ((p1 & Rank3BB) << 8) & empty;
        U64 pr = p1 & Rank8BB; p1 &= ~Rank8BB;
        while (p1) { int to = popLsb(p1); ml.add(packMove(to - 8, to)); }
        while (p2) { int to = popLsb(p2); ml.add(packMove(to - 16, to)); }
        while (pr) { int to = popLsb(pr); for (int p = 0; p < 4; p++) ml.add(packMove(to - 8, to, 1, p)); }
        U64 cL = ((pawns << 7) & ~FileHBB) & their;
        U64 cR = ((pawns << 9) & ~FileABB) & their;
        U64 pL = cL & Rank8BB; cL &= ~Rank8BB;
        U64 pR = cR & Rank8BB; cR &= ~Rank8BB;
        while (cL) { int to = popLsb(cL); ml.add(packMove(to - 7, to)); }
        while (cR) { int to = popLsb(cR); ml.add(packMove(to - 9, to)); }
        while (pL) { int to = popLsb(pL); for (int p = 0; p < 4; p++) ml.add(packMove(to - 7, to, 1, p)); }
        while (pR) { int to = popLsb(pR); for (int p = 0; p < 4; p++) ml.add(packMove(to - 9, to, 1, p)); }
        if (pos.enPas != NO_SQ) {
            U64 ep = PawnAttacks[BLACK][pos.enPas] & pawns;
            while (ep) { int f = popLsb(ep); ml.add(packMove(f, pos.enPas, 2)); }
        }
    } else {
        U64 p1 = (pawns >> 8) & empty;
        U64 p2 = ((p1 & Rank6BB) >> 8) & empty;
        U64 pr = p1 & Rank1BB; p1 &= ~Rank1BB;
        while (p1) { int to = popLsb(p1); ml.add(packMove(to + 8, to)); }
        while (p2) { int to = popLsb(p2); ml.add(packMove(to + 16, to)); }
        while (pr) { int to = popLsb(pr); for (int p = 0; p < 4; p++) ml.add(packMove(to + 8, to, 1, p)); }
        U64 cL = ((pawns >> 9) & ~FileHBB) & their;
        U64 cR = ((pawns >> 7) & ~FileABB) & their;
        U64 pL = cL & Rank1BB; cL &= ~Rank1BB;
        U64 pR = cR & Rank1BB; cR &= ~Rank1BB;
        while (cL) { int to = popLsb(cL); ml.add(packMove(to + 9, to)); }
        while (cR) { int to = popLsb(cR); ml.add(packMove(to + 7, to)); }
        while (pL) { int to = popLsb(pL); for (int p = 0; p < 4; p++) ml.add(packMove(to + 9, to, 1, p)); }
        while (pR) { int to = popLsb(pR); for (int p = 0; p < 4; p++) ml.add(packMove(to + 7, to, 1, p)); }
        if (pos.enPas != NO_SQ) {
            U64 ep = PawnAttacks[WHITE][pos.enPas] & pawns;
            while (ep) { int f = popLsb(ep); ml.add(packMove(f, pos.enPas, 2)); }
        }
    }

    for (int pt = KNIGHT; pt <= QUEEN; pt++) {
        U64 pcs = pos.pBB[pt] & our;
        while (pcs) {
            int from = popLsb(pcs);
            U64 atk;
            if      (pt == KNIGHT) atk = KnightAttacks[from];
            else if (pt == BISHOP) atk = bishopAttacks(from, occ);
            else if (pt == ROOK)   atk = rookAttacks(from, occ);
            else                   atk = queenAttacks(from, occ);
            atk &= ~our;
            while (atk) { int to = popLsb(atk); ml.add(packMove(from, to)); }
        }
    }

    int ksq = lsb(pos.pBB[KING] & our);
    U64 km  = KingAttacks[ksq] & ~our;
    while (km) { int to = popLsb(km); ml.add(packMove(ksq, to)); }

    // castling
    if (us == WHITE) {
        if ((pos.castling & WKCAS) && !(occ & 0x60ULL)
            && !pos.squareAttacked(E1, BLACK) && !pos.squareAttacked(F1, BLACK) && !pos.squareAttacked(G1, BLACK))
            ml.add(packMove(E1, G1, 3));
        if ((pos.castling & WQCAS) && !(occ & 0x0EULL)
            && !pos.squareAttacked(E1, BLACK) && !pos.squareAttacked(D1, BLACK) && !pos.squareAttacked(C1, BLACK))
            ml.add(packMove(E1, C1, 3));
    } else {
        if ((pos.castling & BKCAS) && !(occ & (0x60ULL << 56))
            && !pos.squareAttacked(E8, WHITE) && !pos.squareAttacked(F8, WHITE) && !pos.squareAttacked(G8, WHITE))
            ml.add(packMove(E8, G8, 3));
        if ((pos.castling & BQCAS) && !(occ & (0x0EULL << 56))
            && !pos.squareAttacked(E8, WHITE) && !pos.squareAttacked(D8, WHITE) && !pos.squareAttacked(C8, WHITE))
            ml.add(packMove(E8, C8, 3));
    }
}

void genCaptures(const Position& pos, MoveList& ml) {
    int us   = pos.stm, them = us ^ 1;
    U64 our  = pos.cBB[us], their = pos.cBB[them];
    U64 occ  = our | their;
    U64 pawns = pos.pBB[PAWN] & our;

    if (us == WHITE) {
        U64 cL    = ((pawns << 7) & ~FileHBB) & their;
        U64 cR    = ((pawns << 9) & ~FileABB) & their;
        U64 pL    = cL & Rank8BB; cL &= ~Rank8BB;
        U64 pR    = cR & Rank8BB; cR &= ~Rank8BB;
        U64 ppush = (pawns << 8) & ~occ & Rank8BB;
        while (cL)    { int to = popLsb(cL);    ml.add(packMove(to - 7, to)); }
        while (cR)    { int to = popLsb(cR);    ml.add(packMove(to - 9, to)); }
        while (pL)    { int to = popLsb(pL);    for (int p = 0; p < 4; p++) ml.add(packMove(to - 7, to, 1, p)); }
        while (pR)    { int to = popLsb(pR);    for (int p = 0; p < 4; p++) ml.add(packMove(to - 9, to, 1, p)); }
        while (ppush) { int to = popLsb(ppush); for (int p = 0; p < 4; p++) ml.add(packMove(to - 8, to, 1, p)); }
        if (pos.enPas != NO_SQ) {
            U64 ep = PawnAttacks[BLACK][pos.enPas] & pawns;
            while (ep) { int f = popLsb(ep); ml.add(packMove(f, pos.enPas, 2)); }
        }
    } else {
        U64 cL    = ((pawns >> 9) & ~FileHBB) & their;
        U64 cR    = ((pawns >> 7) & ~FileABB) & their;
        U64 pL    = cL & Rank1BB; cL &= ~Rank1BB;
        U64 pR    = cR & Rank1BB; cR &= ~Rank1BB;
        U64 ppush = (pawns >> 8) & ~occ & Rank1BB;
        while (cL)    { int to = popLsb(cL);    ml.add(packMove(to + 9, to)); }
        while (cR)    { int to = popLsb(cR);    ml.add(packMove(to + 7, to)); }
        while (pL)    { int to = popLsb(pL);    for (int p = 0; p < 4; p++) ml.add(packMove(to + 9, to, 1, p)); }
        while (pR)    { int to = popLsb(pR);    for (int p = 0; p < 4; p++) ml.add(packMove(to + 7, to, 1, p)); }
        while (ppush) { int to = popLsb(ppush); for (int p = 0; p < 4; p++) ml.add(packMove(to + 8, to, 1, p)); }
        if (pos.enPas != NO_SQ) {
            U64 ep = PawnAttacks[WHITE][pos.enPas] & pawns;
            while (ep) { int f = popLsb(ep); ml.add(packMove(f, pos.enPas, 2)); }
        }
    }

    for (int pt = KNIGHT; pt <= QUEEN; pt++) {
        U64 pcs = pos.pBB[pt] & our;
        while (pcs) {
            int from = popLsb(pcs);
            U64 atk;
            if      (pt == KNIGHT) atk = KnightAttacks[from];
            else if (pt == BISHOP) atk = bishopAttacks(from, occ);
            else if (pt == ROOK)   atk = rookAttacks(from, occ);
            else                   atk = queenAttacks(from, occ);
            atk &= their;
            while (atk) { int to = popLsb(atk); ml.add(packMove(from, to)); }
        }
    }

    int ksq = lsb(pos.pBB[KING] & our);
    U64 kc  = KingAttacks[ksq] & their;
    while (kc) { int to = popLsb(kc); ml.add(packMove(ksq, to)); }
}

// see

const int SeeVal[7] = { 0, 100, 300, 300, 500, 900, 20000 };

int see(const Position& pos, Move m) {
    int from   = fromSq(m), to = toSq(m), type = moveFlag(m);
    int target = (type == 2) ? PAWN : typeOf(pos.board[to]);
    if (!target && type != 2 && type != 1) return 0;

    int attacker = typeOf(pos.board[from]);
    int gain[32], d = 0;
    gain[d] = SeeVal[target];
    if (type == 1) gain[d] += SeeVal[promoOf(m)] - SeeVal[PAWN];

    U64 occ = pos.allPieces() ^ sqBB(from);
    if (type == 2) occ ^= sqBB(to + (pos.stm == WHITE ? -8 : 8));

    U64 diag   = pos.pBB[BISHOP] | pos.pBB[QUEEN];
    U64 orth   = pos.pBB[ROOK]   | pos.pBB[QUEEN];
    U64 allAtk = (PawnAttacks[BLACK][to] & pos.pBB[PAWN] & pos.cBB[WHITE])
               | (PawnAttacks[WHITE][to] & pos.pBB[PAWN] & pos.cBB[BLACK])
               | (KnightAttacks[to] & pos.pBB[KNIGHT])
               | (bishopAttacks(to, occ) & diag)
               | (rookAttacks(to, occ)   & orth)
               | (KingAttacks[to] & pos.pBB[KING]);
    allAtk &= occ;

    int side = pos.stm ^ 1;
    if (type == 1) attacker = promoOf(m);

    while (true) {
        d++;
        gain[d] = SeeVal[attacker] - gain[d - 1];
        if (max(-gain[d - 1], gain[d]) < 0) break;

        U64 sideAtk = allAtk & pos.cBB[side];
        if (!sideAtk) break;

        int pt;
        for (pt = PAWN; pt <= KING; pt++) {
            U64 bb = sideAtk & pos.pBB[pt];
            if (bb) {
                U64 fb = bb & (~bb + 1);
                occ ^= fb;
                if (pt == PAWN || pt == BISHOP || pt == QUEEN) allAtk |= bishopAttacks(to, occ) & diag;
                if (pt == ROOK || pt == QUEEN)                 allAtk |= rookAttacks(to, occ)   & orth;
                allAtk &= occ;
                break;
            }
        }
        attacker = pt;
        side ^= 1;
    }

    while (--d) gain[d - 1] = -max(-gain[d - 1], gain[d]);
    return gain[0];
}

// nnue evaluation
// from scratch refresh (needs the full Position type) plus the evaluate() entry
// point; the net, accumulator and simd all live in the nnue namespace above.

void Position::rebuildAccumulator() {
    nnue::Accumulator& a = accs[ply];
    nnue::accInit(a);
    U64 occ = allPieces();
    while (occ) {
        int sq = lsb(occ);
        occ &= occ - 1;
        nnue::accAddPiece(a, board[sq], sq);
    }
}

int evalNetwork(const Position& pos) {
    return nnue::forward(pos.accs[pos.ply], pos.stm);
}

int evaluate(const Position& pos) {
    return evalNetwork(pos);
}

// transposition table

enum { TT_EXACT, TT_ALPHA, TT_BETA };

uint8_t ttAge = 0;

struct TTEntry {
    U64      key;
    int16_t  score, eval;
    Move     bestMove;
    int8_t   depth;
    uint8_t  flag, gen;
};

const int TT_BUCKET_SIZE = 4;
struct TTBucket {
    TTEntry entries[TT_BUCKET_SIZE];
};

TTBucket* tt     = nullptr;
size_t    ttMask = 0;

void ttResize(int mb) {
    delete[] tt;
    size_t buckets = (size_t)mb * 1024 * 1024 / sizeof(TTBucket);
    ttMask = 1;
    while (ttMask <= buckets) ttMask <<= 1;
    ttMask >>= 1;
    ttMask--;
    tt = new TTBucket[ttMask + 1]();
}

void ttWipe() { memset(tt, 0, (ttMask + 1) * sizeof(TTBucket)); ttAge = 0; }

int ttUsage() {
    int cnt = 0;
    for (int i = 0; i < 1000 && i <= (int)ttMask; i++)
        for (int j = 0; j < TT_BUCKET_SIZE; j++)
            if (tt[i].entries[j].key != 0 && tt[i].entries[j].gen == ttAge)
                cnt++;
    return cnt * 1000 / (min(1000, (int)(ttMask + 1)) * TT_BUCKET_SIZE);
}

void ttPrefetchEntry(U64 key) { __builtin_prefetch(&tt[key & ttMask]); }

TTEntry* ttLookup(U64 key, bool& ttHit) {
    TTBucket& bucket = tt[key & ttMask];
    for (int i = 0; i < TT_BUCKET_SIZE; i++) {
        if (bucket.entries[i].key == key) {
            ttHit = true;
            bucket.entries[i].gen = ttAge;
            return &bucket.entries[i];
        }
    }
    ttHit = false;

    // pick a replacement: prefer empty, then oldest/shallowest. clamp depth >=0 so
    // quiescence (negative depth) entries don't outrank shallow stale ones.
    auto entryScore = [](const TTEntry& e) -> int {
        if (e.key == 0) return -10000;
        int d = max(0, (int)e.depth);
        return (e.gen != ttAge) ? d : d + 256;
    };
    TTEntry* replace = &bucket.entries[0];
    int replaceScore = entryScore(*replace);
    for (int i = 1; i < TT_BUCKET_SIZE; i++) {
        int eScore = entryScore(bucket.entries[i]);
        if (eScore < replaceScore) { replace = &bucket.entries[i]; replaceScore = eScore; }
    }
    return replace;
}

void ttSave(U64 key, int score, int eval, Move bestMove, int depth, int flag, int ply) {
    bool dummy;
    TTEntry* tte = ttLookup(key, dummy);

    // keep a deeper same-pos entry unless the new info is better
    if (tte->key == key && tte->gen == ttAge && depth < tte->depth - 3 && flag != TT_EXACT)
        return;

    // store mate scores relative to this node
    if (score >= MATE_SCORE - MAX_PLY) score += ply;
    else if (score <= -MATE_SCORE + MAX_PLY) score -= ply;

    if (bestMove == MOVE_NONE && tte->key == key) bestMove = tte->bestMove;

    // smp: write the payload first, publish the 8 byte key last behind a fence. on
    // x86 TSO a probe that sees the key also sees the matching payload, so no torn entries.
    tte->score    = (int16_t)score;
    tte->eval     = (int16_t)eval;
    tte->bestMove = bestMove;
    tte->depth    = (int8_t)depth;
    tte->flag     = (uint8_t)flag;
    tte->gen      = ttAge;
    std::atomic_signal_fence(std::memory_order_release);
    tte->key      = key;
}

int scoreFromTt(int s, int ply) {
    if (s >= MATE_SCORE - MAX_PLY) return s - ply;
    if (s <= -MATE_SCORE + MAX_PLY) return s + ply;
    return s;
}

// search state

// history update helpers (stateless).
inline void bumpHistory(int& e, int b)      { e += b - e * abs(b) / 16384; }
inline void bumpHistory16(int16_t& e, int b){ e += (int16_t)(b - (int)e * abs(b) / 16384); }
inline int  historyBonus(int d)               { return min(d * d + 120 * d - 120, 1856); }

// correction history: tracks static eval error, indexed by pawn hash. a second
// table keyed on king squares catches non pawn shifts (king moves, castling).
// the tables live per thread in Worker; these helpers are stateless.
const int CORR_HIST_SIZE      = 16384;
const int CORR_HIST_KING_SIZE = 16384;

inline int corrIndex(U64 pawnKey) { return (int)(pawnKey % CORR_HIST_SIZE); }
inline int corrKingIndex(int wKsq, int bKsq) {
    return (wKsq * 64 + bKsq) & (CORR_HIST_KING_SIZE - 1);
}

inline void bumpCorrection(int& slot, int error, int bonus) {
    int scaled = error * bonus;
    slot += scaled - slot * abs(scaled) / (16384 * 256);
    slot = max(-8192, min(8192, slot));
}

struct SearchStack {
    int  staticEval;
    Move currentMove;
    int  movedPiece;
    int  ply;
};

// one shared stop flag. any thread sets it, everyone sees it via info.stopped().
atomic<bool> stopFlag{false};

// shared search controls (time/limits/depth). set before threads launch, then read
// only during search. the only mid search writer is checkStop() on main (stopFlag).
struct SearchInfo {
    chrono::time_point<chrono::steady_clock> startTime;
    int  allocTime, hardTime;
    bool useTime;
    int  maxDepth;
    // node limits, 0 = off. soft = stop at next ID boundary once past it;
    // hard = emergency cut inside pvSearch/quiesce.
    int  softNodeLimit = 0;
    int  hardNodeLimit = 0;

    int elapsed() const {
        return (int)chrono::duration_cast<chrono::milliseconds>(
            chrono::steady_clock::now() - startTime).count();
    }
    void checkStop() {
        if (useTime && elapsed() >= hardTime) stopFlag.store(true, memory_order_relaxed);
        extern void drainPending();
        drainPending();
    }
    bool stopped() const { return stopFlag.load(memory_order_relaxed); }
};
SearchInfo info;

// lazy smp: per thread search worker.
// each thread owns a Worker (board, accumulators, heuristic tables, stack, PV, node
// counter) and searches on its own, sharing only the TT, stopFlag and time controls.
// thread 0 is "main": prints info, runs the clock, raises stopFlag to stop the rest.
// the move we play is a depth/score vote across threads.
const int MAX_MULTIPV = 16;   // max analysis lines (UCI MultiPV)
struct Worker {
    int  threadId = 0;
    bool isMain   = false;

    long long nodes    = 0;   // nodes this thread searched
    int       seldepth = 0;

    Position pos;             // this thread's own board + accumulators

    // per thread heuristic tables
    Move    killers[MAX_PLY][2];
    int     history[2][64][64];
    Move    counterMove[16][64];
    int16_t contHist[16][64][16][64];
    int     captureHist[16][64][7];
    int     corrHist[2][CORR_HIST_SIZE];          // [color][pawnKey % size]
    int     corrHistKing[2][CORR_HIST_KING_SIZE]; // [color][(wKsq*64+bKsq) & mask]

    SearchStack ss[MAX_PLY + 4];
    Move        pvTable[MAX_PLY][MAX_PLY];
    int         pvLen[MAX_PLY];
    // nodes spent in each root move's subtree, keyed by from/to. drives the node
    // based (effort) time scaling on main.
    long long   rootMoveNodes[64][64];

    // last completed iteration's result (for the thread vote)
    Move bestMove       = MOVE_NONE;
    int  bestScore      = 0;
    int  completedDepth = 0;
    Move rootPV[MAX_PLY];
    int  rootPVLen      = 0;

    // multipv (analysis / GUI arrows). only line 0 drives play; at the default
    // MultiPV=1 these go unused and search is identical.
    int  pvIdx          = 0;            // which line is currently being searched
    int  rootExclCount  = 0;            // # of root moves to skip (earlier lines)
    Move rootExcl[MAX_MULTIPV];         // the moves chosen by lines < pvIdx
    int  prevScoreMulti[MAX_MULTIPV];   // per line previous depth score (aspiration)
    int  multiPvScore[MAX_MULTIPV];
    int  multiPvLineLen[MAX_MULTIPV];
    Move multiPvLine[MAX_MULTIPV][MAX_PLY];

    // zero all heuristic tables (construction + ucinewgame).
    void wipeTables() {
        memset(killers,      0, sizeof(killers));
        memset(history,      0, sizeof(history));
        memset(counterMove,  0, sizeof(counterMove));
        memset(contHist,     0, sizeof(contHist));
        memset(captureHist,  0, sizeof(captureHist));
        memset(corrHist,     0, sizeof(corrHist));
        memset(corrHistKing, 0, sizeof(corrHistKing));
    }

    // per search setup: pull in the root, reset counters, age history. heuristic
    // tables persist across moves; only fully wiped on ucinewgame (wipeTables).
    void setupForSearch(const Position& root) {
        pos.cloneFrom(root);
        nodes          = 0;
        seldepth       = 0;
        bestMove       = MOVE_NONE;
        bestScore      = 0;
        completedDepth = 0;
        rootPVLen      = 0;
        memset(killers,       0, sizeof(killers));
        memset(rootMoveNodes, 0, sizeof(rootMoveNodes));
        // age history (halve) so move ordering carries between moves.
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 64; b++)
                for (int c = 0; c < 64; c++)
                    history[a][b][c] /= 2;
        for (int i = 0; i < MAX_PLY + 4; i++) {
            ss[i].staticEval  = -INF_SCORE;
            ss[i].currentMove = MOVE_NONE;
            ss[i].movedPiece  = 0;
            ss[i].ply         = i;
        }
    }

    int  evalWithCorr(int staticEval, int stm, U64 pawnKey, int wKsq, int bKsq);
    void updateCorrection(int stm, U64 pawnKey, int wKsq, int bKsq,
                        int searchScore, int staticEval, int depth);
    void orderMoves(const Position& pos, MoveList& ml, Move ttMove, int ply, Move prevMove = MOVE_NONE);
    int  quiesce(Position& pos, int alpha, int beta, int ply, int qsDepth = 0);
    int  pvSearch(Position& pos, int alpha, int beta, int depth, int ply, bool doNull,
                bool cutNode = false, Move prevMove = MOVE_NONE, Move excludedMove = MOVE_NONE);
    void iterativeDeepen();   // per thread iterative deepening
};

// The thread pool. workers[0] is the main thread; helpers are 1..numThreads-1.
const int MAX_THREADS = 256;
int numThreads = 1;
int multiPV    = 1;   // UCI MultiPV: number of analysis lines to report
std::vector<std::unique_ptr<Worker>> workers;

void resizeThreadPool(int n) {
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    workers.clear();
    for (int i = 0; i < n; i++) {
        workers.push_back(std::make_unique<Worker>());
        workers[i]->threadId = i;
        workers[i]->isMain   = (i == 0);
        workers[i]->wipeTables();
    }
    numThreads = n;
}

// Total nodes searched across all threads (for UCI reporting and node limits).
long long nodesSearched() {
    long long s = 0;
    for (auto& w : workers) s += w->nodes;
    return s;
}

// correction history (per thread, defined in Worker)
int Worker::evalWithCorr(int staticEval, int stm, U64 pawnKey, int wKsq, int bKsq) {
    int idxP = corrIndex(pawnKey);
    int idxK = corrKingIndex(wKsq, bKsq);
    int corr = corrHist[stm][idxP] + corrHistKing[stm][idxK];
    return staticEval + corr / 128;
}

void Worker::updateCorrection(int stm, U64 pawnKey, int wKsq, int bKsq,
                            int searchScore, int staticEval, int depth) {
    if (abs(searchScore) >= MATE_SCORE - MAX_PLY) return;
    int error = searchScore - staticEval;
    int bonus = min(depth * depth, 256);
    bumpCorrection(corrHist[stm][corrIndex(pawnKey)], error, bonus);
    bumpCorrection(corrHistKing[stm][corrKingIndex(wKsq, bKsq)], error, bonus);
}

bool moveCaptures(const Position& pos, Move m) {
    return pos.board[toSq(m)] != 0 || moveFlag(m) == 2;
}

void Worker::orderMoves(const Position& pos, MoveList& ml, Move ttMove, int ply, Move prevMove) {
    int prevPc = 0, prevTo = 0;
    if (prevMove != MOVE_NONE) {
        prevPc = pos.board[toSq(prevMove)];
        prevTo = toSq(prevMove);
    }
    Move cm = (prevMove != MOVE_NONE && prevPc > 0 && prevPc < 16 && prevTo < 64)
            ? counterMove[prevPc][prevTo] : MOVE_NONE;

    for (int i = 0; i < ml.count; i++) {
        Move m = ml.moves[i];

        if (m == ttMove) { ml.scores[i] = 10000000; continue; }

        if (moveCaptures(pos, m) || moveFlag(m) == 1) {
            // SEE based capture ordering
            int seeVal = see(pos, m);
            if (seeVal >= 0)
                ml.scores[i] = 5000000 + seeVal;  // winning/equal: above killers
            else
                ml.scores[i] = -5000000 + seeVal; // losing: below quiets

            if (moveFlag(m) == 1) ml.scores[i] += 3000; // promotion bonus

            // capture history bonus
            int mp     = pos.board[fromSq(m)];
            int victim = typeOf(pos.board[toSq(m)]);
            if (moveFlag(m) == 2) victim = PAWN;
            if (mp > 0 && mp < 16 && victim < 7)
                ml.scores[i] += captureHist[mp][toSq(m)][victim] / 16;

        } else if (m == killers[ply][0]) {
            ml.scores[i] = 900000;
        } else if (m == killers[ply][1]) {
            ml.scores[i] = 800000;
        } else if (m == cm) {
            ml.scores[i] = 700000;
        } else {
            int sc = history[pos.stm][fromSq(m)][toSq(m)];
            int cp = pos.board[fromSq(m)];

            // continuation history, 1 ply back
            if (ply > 0) {
                int pp = ss[ply - 1].movedPiece, pt = toSq(ss[ply - 1].currentMove);
                if (pp > 0 && pp < 16 && pt < 64 && cp > 0 && cp < 16)
                    sc += (int)contHist[pp][pt][cp][toSq(m)];
            }
            // 2 ply back
            if (ply >= 2) {
                int pp = ss[ply - 2].movedPiece, pt = toSq(ss[ply - 2].currentMove);
                if (pp > 0 && pp < 16 && pt < 64 && cp > 0 && cp < 16)
                    sc += (int)contHist[pp][pt][cp][toSq(m)] / 2;
            }
            // 4 ply back (follow up history)
            if (ply >= 4) {
                int pp = ss[ply - 4].movedPiece, pt = toSq(ss[ply - 4].currentMove);
                if (pp > 0 && pp < 16 && pt < 64 && cp > 0 && cp < 16)
                    sc += (int)contHist[pp][pt][cp][toSq(m)] / 4;
            }
            ml.scores[i] = sc;
        }
    }
}

Move selectNext(MoveList& ml, int idx) {
    int best = idx;
    for (int i = idx + 1; i < ml.count; i++)
        if (ml.scores[i] > ml.scores[best]) best = i;
    swap(ml.moves[idx],  ml.moves[best]);
    swap(ml.scores[idx], ml.scores[best]);
    return ml.moves[idx];
}

string moveToUci(Move m) {
    const char promoChars[] = "nbrq";
    string s;
    s += (char)('a' + fileOf(fromSq(m)));
    s += (char)('1' + rankOf(fromSq(m)));
    s += (char)('a' + fileOf(toSq(m)));
    s += (char)('1' + rankOf(toSq(m)));
    if (moveFlag(m) == 1) s += promoChars[(m >> 14) & 3];
    return s;
}

Move uciToMove(const Position& pos, const string& s) {
    int from  = squareAt(s[0] - 'a', s[1] - '1');
    int to    = squareAt(s[2] - 'a', s[3] - '1');
    int type  = 0, promo = 0;
    if (s.length() > 4) {
        type = 1;
        switch (s[4]) {
            case 'n': promo = 0; break;
            case 'b': promo = 1; break;
            case 'r': promo = 2; break;
            case 'q': promo = 3; break;
        }
    }
    if (typeOf(pos.board[from]) == KING && abs(fileOf(from) - fileOf(to)) > 1) type = 3;
    if (typeOf(pos.board[from]) == PAWN && to == pos.enPas) type = 2;
    return packMove(from, to, type, promo);
}

// TT move legality check: prevents hash collision blunders
bool ttMovePlausible(const Position& pos, Move m) {
    if (m == MOVE_NONE) return false;
    int from = fromSq(m), to = toSq(m);
    if (from < 0 || from > 63 || to < 0 || to > 63) return false;
    int pc = pos.board[from];
    if (!pc) return false;                                  // no piece on from square
    if (colorOf(pc) != pos.stm) return false;              // wrong color
    if (pos.board[to] && colorOf(pos.board[to]) == pos.stm) return false; // capturing own piece
    int pt = typeOf(pc);
    if (pt == PAWN) {
        int dir = (pos.stm == WHITE) ? 1 : -1;
        int rf  = rankOf(from), rt = rankOf(to);
        if (fileOf(from) == fileOf(to)) {
            // Push
            if (rt - rf != dir && !(rt - rf == 2 * dir && rf == (pos.stm == WHITE ? 1 : 6))) return false;
            if (pos.board[to]) return false;                         // blocked
            if (abs(rt - rf) == 2 && pos.board[(from + to) / 2]) return false; // blocked double push
        } else {
            // Capture
            if (abs(fileOf(from) - fileOf(to)) != 1) return false;
            if (rt - rf != dir) return false;
            if (!pos.board[to] && to != pos.enPas) return false;     // not a capture and not EP
        }
    }
    if (pt == KNIGHT && !(KnightAttacks[from] & sqBB(to))) return false;
    if (pt == KING && moveFlag(m) != 3 && !(KingAttacks[from] & sqBB(to))) return false;
    if (pt == BISHOP || pt == ROOK || pt == QUEEN) {
        U64 occ = pos.allPieces();
        if (pt == BISHOP && !(bishopAttacks(from, occ) & sqBB(to))) return false;
        if (pt == ROOK   && !(rookAttacks(from, occ) & sqBB(to)))   return false;
        if (pt == QUEEN  && !(queenAttacks(from, occ) & sqBB(to)))  return false;
    }
    return true;
}

// quiescence

int Worker::quiesce(Position& pos, int alpha, int beta, int ply, int qsDepth) {
    nodes++;
    if (isMain && !(nodes & 4095)) info.checkStop();
    if (info.hardNodeLimit > 0 && nodes >= info.hardNodeLimit && completedDepth >= 1) {
        stopFlag.store(true, memory_order_relaxed);  // honour the node cap, but only after depth 1
        return 0;
    }
    if (info.stopped()) return 0;

    bool ttHit;
    TTEntry* tte = ttLookup(pos.hash, ttHit);
    if (ttHit) {
        int s = scoreFromTt(tte->score, ply);
        if (tte->flag == TT_EXACT)                return s;
        if (tte->flag == TT_ALPHA && s <= alpha)  return s;
        if (tte->flag == TT_BETA  && s >= beta)   return s;
    }

    bool kingInCheck = pos.kingInCheck();
    int stand;
    if (kingInCheck) {
        stand = -INF_SCORE;
    } else {
        stand = evaluate(pos);
        if (ttHit && tte->eval != TT_NO_EVAL) stand = tte->eval;
    }

    if (ply >= MAX_PLY) return kingInCheck ? 0 : stand;
    if (!kingInCheck) {
        if (stand >= beta) {
            ttSave(pos.hash, stand, stand, MOVE_NONE, 0, TT_BETA, ply);
            return stand;
        }
        if (stand > alpha)  alpha = stand;
    }

    int  bestScore = kingInCheck ? -INF_SCORE : stand;
    Move bestMove  = MOVE_NONE;

    MoveList ml;
    if (kingInCheck) genMoves(pos, ml);
    else         genCaptures(pos, ml);

    // order the moves
    Move qttMove = ttHit ? tte->bestMove : MOVE_NONE;
    if (qttMove != MOVE_NONE && !ttMovePlausible(pos, qttMove)) qttMove = MOVE_NONE;

    for (int i = 0; i < ml.count; i++) {
        Move m = ml.moves[i];
        if (m == qttMove) { ml.scores[i] = 10000000; continue; }
        int v = typeOf(pos.board[toSq(m)]);
        if (moveFlag(m) == 2) v = PAWN;
        ml.scores[i] = v * 100 - typeOf(pos.board[fromSq(m)]);
        if (moveFlag(m) == 1) ml.scores[i] += promoOf(m) * 200 + 500;
    }

    int ms = 0;
    for (int i = 0; i < ml.count; i++) {
        selectNext(ml, i);
        Move m = ml.moves[i];

        if (!kingInCheck) {
            // delta pruning
            int delta = SeeVal[typeOf(pos.board[toSq(m)])] + 200;
            if (moveFlag(m) == 2) delta = SeeVal[PAWN] + 200;
            if (moveFlag(m) == 1) delta += SeeVal[promoOf(m)] - SeeVal[PAWN];
            if (stand + delta < alpha) continue;
            // SEE pruning
            if (see(pos, m) < 0) continue;
        }

        if (!pos.playMove(m)) continue;
        ttPrefetchEntry(pos.hash);
        int score = -quiesce(pos, -beta, -alpha, ply + 1, qsDepth - 1);
        pos.undoMove(m);
        ms++;

        if (info.stopped()) return 0;
        if (score > bestScore) {
            bestScore = score;
            bestMove  = m;
            if (score > alpha) {
                alpha = score;
                if (score >= beta) break;
            }
        }
    }

    if (kingInCheck && ms == 0) return -MATE_SCORE + ply;

    ttSave(pos.hash, bestScore, kingInCheck ? TT_NO_EVAL : stand, bestMove, qsDepth,
            (bestScore >= beta) ? TT_BETA : TT_ALPHA, ply);
    return bestScore;
}

// main search
// (pvTable, pvLen and rootMoveNodes are per thread Worker members.)

int Worker::pvSearch(Position& pos, int alpha, int beta, int depth, int ply, bool doNull,
                   bool cutNode, Move prevMove, Move excludedMove)
{
    if (ply >= MAX_PLY) return evaluate(pos);
    pvLen[ply] = ply;
    if (ply > seldepth) seldepth = ply;

    bool isPV    = (beta - alpha > 1);
    bool isRoot  = (ply == 0);
    bool kingInCheck = pos.kingInCheck();

    if (!isRoot && pos.isDrawn()) {
        // a touch of contempt so we don't drift into a draw when winning,
        // jittered by node parity to dodge repetition blindness.
        return 1 - (int)(nodes & 2);
    }
    if (depth <= 0) return quiesce(pos, alpha, beta, ply);

    nodes++;
    if (isMain && !(nodes & 4095)) info.checkStop();
    if (info.hardNodeLimit > 0 && nodes >= info.hardNodeLimit && completedDepth >= 1) {
        stopFlag.store(true, memory_order_relaxed);  // honour the node cap, but only after depth 1
        return 0;
    }
    if (info.stopped()) return 0;

    if (!isRoot) {
        alpha = max(alpha, -MATE_SCORE + ply);
        beta  = min(beta,   MATE_SCORE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    // tt probe
    bool     ttHit;
    TTEntry* tte      = ttLookup(pos.hash, ttHit);
    Move     ttMove   = MOVE_NONE;
    int      ttScore  = 0;
    int      ttDepth  = ttHit ? (int)tte->depth : -1;

    if (ttHit) {
        ttMove  = tte->bestMove;
        ttScore = scoreFromTt(tte->score, ply);
        // validate the TT move so a hash collision can't make us play junk
        if (ttMove != MOVE_NONE && !ttMovePlausible(pos, ttMove)) ttMove = MOVE_NONE;
        if (!isPV && ttDepth >= depth && excludedMove == MOVE_NONE) {
            if (tte->flag == TT_EXACT)                    return ttScore;
            if (tte->flag == TT_ALPHA && ttScore <= alpha) return ttScore;
            if (tte->flag == TT_BETA  && ttScore >= beta)  return ttScore;
        }
    }

    // static eval
    int wKsq = lsb(pos.pBB[KING] & pos.cBB[WHITE]);
    int bKsq = lsb(pos.pBB[KING] & pos.cBB[BLACK]);
    int rawStaticEval;
    int staticEval;
    if (kingInCheck) {
        rawStaticEval = staticEval = -INF_SCORE;
    } else {
        rawStaticEval = evaluate(pos);
        if (ttHit && tte->eval != TT_NO_EVAL) rawStaticEval = tte->eval;
        // apply correction history (pawn key + king squares)
        staticEval = evalWithCorr(rawStaticEval, pos.stm, pos.pawnKey, wKsq, bKsq);
        // let a TT score sharpen the static eval
        if (ttHit && ttDepth >= depth - 3) {
            if (tte->flag == TT_EXACT
                || (tte->flag == TT_BETA  && ttScore > staticEval)
                || (tte->flag == TT_ALPHA && ttScore < staticEval))
                staticEval = ttScore;
        }
    }
    ss[ply].staticEval = staticEval;

    // improving flag: compare with ply-2 (or ply-4 if ply-2 was in check)
    bool improving = false;
    if (!kingInCheck) {
        if (ply >= 2 && ss[ply - 2].staticEval != -INF_SCORE)
            improving = staticEval > ss[ply - 2].staticEval;
        else if (ply >= 4 && ss[ply - 4].staticEval != -INF_SCORE)
            improving = staticEval > ss[ply - 4].staticEval;
    }

    // pre-move pruning (non-PV, not in check, no excluded move)
    if (!isPV && !kingInCheck && excludedMove == MOVE_NONE) {

        // reverse futility pruning
        if (depth <= 11 && staticEval - (improving ? 65 : 85) * depth >= beta)
            return staticEval;

        // null move pruning. skip if a deep enough TT entry already says we
        // fail low (the static eval would be lying here).
        bool ttSaysFailLow = ttHit && tte->flag == TT_ALPHA
                          && ttScore < beta && ttDepth >= depth - 3;
        if (doNull && depth >= 3 && staticEval >= beta && !ttSaysFailLow
            && pos.nonPawnMaterial(pos.stm) >= mgVal[ROOK]) {
            int R = 3 + depth / 3 + min((staticEval - beta) / 200, 3);
            if (!improving) R++;
            R = min(R, depth - 1);
            pos.playNull();
            ss[ply].currentMove = MOVE_NONE;
            ss[ply].movedPiece  = 0;
            int score = -pvSearch(pos, -beta, -beta + 1, depth - R, ply + 1, false, !cutNode);
            pos.undoNull();
            if (info.stopped()) return 0;
            if (score >= beta) {
                if (score >= MATE_SCORE - MAX_PLY) score = beta;
                // verification search at high depth
                if (depth >= 13) {
                    int vScore = pvSearch(pos, beta - 1, beta, depth - R, ply, false, false, prevMove);
                    if (vScore >= beta) return score;
                } else {
                    return score;
                }
            }
        }

        // razoring
        if (depth <= 3 && staticEval + 300 + 250 * depth <= alpha) {
            int score = quiesce(pos, alpha, beta, ply);
            if (score <= alpha) return score;
        }

        // probcut: if a shallow search with raised beta confirms, prune
        if (depth >= 5 && abs(beta) < MATE_SCORE - MAX_PLY) {
            int probBeta = beta + (improving ? 160 : 200);
            MoveList pcml;
            genCaptures(pos, pcml);
            for (int i = 0; i < pcml.count; i++) {
                Move m = pcml.moves[i];
                int v  = typeOf(pos.board[toSq(m)]);
                if (moveFlag(m) == 2) v = PAWN;
                int mp = pos.board[fromSq(m)];
                pcml.scores[i] = v * 100 - typeOf(mp);
                // fold capture history into the probcut ordering
                if (mp > 0 && mp < 16 && v < 7)
                    pcml.scores[i] += captureHist[mp][toSq(m)][v] / 16;
            }
            int seeMargin = probBeta - staticEval;
            for (int i = 0; i < pcml.count; i++) {
                selectNext(pcml, i);
                Move m = pcml.moves[i];
                // tighter SEE: must win at least probBeta - staticEval
                if (see(pos, m) < max(0, seeMargin)) continue;
                if (!pos.playMove(m)) continue;
                ss[ply].currentMove = m;
                ss[ply].movedPiece  = pos.board[toSq(m)];
                int score = -quiesce(pos, -probBeta, -probBeta + 1, ply + 1);
                if (score >= probBeta)
                    score = -pvSearch(pos, -probBeta, -probBeta + 1, depth - 4, ply + 1, true, !cutNode);
                pos.undoMove(m);
                if (score >= probBeta) return score;
            }
        }
    }

    // internal iterative reduction
    if (depth >= 3 && ttMove == MOVE_NONE && !excludedMove) depth--;
    if (depth >= 6 && cutNode && ttMove == MOVE_NONE)       depth--; // extra reduction at cut nodes

    // singular extension (worked out here, applied to the TT move below)
    int  singularExtension = 0;
    if (depth >= 6 && ttMove != MOVE_NONE && excludedMove == MOVE_NONE
        && ttHit && ttDepth >= depth - 3 && tte->flag != TT_ALPHA
        && abs(ttScore) < MATE_SCORE - MAX_PLY)
    {
        int sBeta  = ttScore - 3 * depth;
        int sScore = pvSearch(pos, sBeta - 1, sBeta, (depth - 1) / 2, ply, false, cutNode, prevMove, ttMove);
        if (sScore < sBeta) {
            singularExtension = 1;
            // double extension when the singular margin is big; allowed at PV
            // nodes too, just with a stricter margin.
            int dblMargin = isPV ? 30 : 20;
            if (sScore < sBeta - dblMargin && ply < 2 * info.maxDepth)
                singularExtension = 2;
        } else if (sBeta >= beta) {
            // multicut: TT move is singular but not enough, and beta is reachable
            return sBeta;
        } else if (ttScore >= beta) {
            // negative extension for the TT move
            singularExtension = -1;
        }
    }

    // main move loop
    MoveList ml;
    genMoves(pos, ml);
    orderMoves(pos, ml, ttMove, ply, prevMove);

    Move bestMove      = MOVE_NONE;
    int  bestScore     = -INF_SCORE;
    int  movesSearched = 0;
    int  flag          = TT_ALPHA;
    bool isCap_best    = false;

    Move quietsSearched[64]; int quietCount = 0;
    Move capsSearched[32];   int capCount   = 0;

    for (int i = 0; i < ml.count; i++) {
        selectNext(ml, i);
        Move m = ml.moves[i];
        if (m == excludedMove) continue;
        // multipv: at the root, skip moves already taken by earlier PV lines so
        // this line reports the next best one. rootExclCount==0 when MultiPV==1.
        if (isRoot && rootExclCount > 0) {
            bool skip = false;
            for (int e = 0; e < rootExclCount; e++) if (rootExcl[e] == m) { skip = true; break; }
            if (skip) continue;
        }

        bool isCap = moveCaptures(pos, m) || moveFlag(m) == 1;

        // late move pruning, non-PV only
        if (!isPV && !kingInCheck && !isCap && depth <= 8
            && movesSearched >= (improving ? 3 + depth * depth : 2 + depth * depth / 2))
            continue;

        // futility pruning (eased off when improving)
        if (!isPV && !kingInCheck && !isCap && depth <= 8 && movesSearched > 0
            && staticEval + (improving ? 150 : 120) * depth + 80 < alpha)
            continue;

        // SEE pruning (eased off when improving)
        if (!isPV && depth <= 9 && !kingInCheck && movesSearched > 0) {
            int seeCap  = improving ? -depth * 80 : -depth * 90;
            int seeQuiet = improving ? -depth * 15 : -depth * 20;
            if (isCap  && see(pos, m) < seeCap)  continue;
            if (!isCap && see(pos, m) < seeQuiet) continue;
        }

        // history pruning (eased off when improving)
        if (!isPV && !kingInCheck && !isCap && depth <= 8 && movesSearched > 3) {
            int h = history[pos.stm][fromSq(m)][toSq(m)];
            int histThreshold = improving ? -1500 * depth : -2000 * depth;
            if (h < histThreshold) continue;
        }

        // grab the moving piece BEFORE playMove (cont hist needs the pre-move piece)
        int movingPiece = pos.board[fromSq(m)];
        if (moveFlag(m) == 1) movingPiece = makePiece(pos.stm, promoOf(m)); // promotions: use the promoted piece

        long long nodesBeforeMove = isRoot ? nodes : 0; // for node-based time scaling
        if (!pos.playMove(m)) continue;
        ttPrefetchEntry(pos.hash);
        bool givesCheck = pos.kingInCheck(); // opponent is in check after our move
        ss[ply].currentMove = m;
        ss[ply].movedPiece  = movingPiece;

        // per-move extension
        int ext = kingInCheck ? 1 : 0; // check extension
        if (m == ttMove)
            ext = max(ext, singularExtension); // singular extension for TT move only
        if (moveFlag(m) == 1 && promoOf(m) == QUEEN)
            ext = max(ext, 1); // queen promotion extension

        int newDepth = depth - 1 + ext;
        int score;

        // step 1: LMR (reduced depth, null window) for late moves
        bool doLMR = (movesSearched >= 2 + isPV && depth >= 3);
        if (doLMR) {
            int R = LmrTable[min(depth, 63)][min(movesSearched, 63)];
            if (givesCheck) R--; // reduce less for moves that give check
            if (isCap) {
                R = max(0, R - 1);
            } else {
                if (!isPV)    R++;
                if (!improving) R++;
                if (cutNode)  R += 2;
                if (m == killers[ply][0] || m == killers[ply][1]) R--;

                // history-based reduction tweak (stm is flipped after playMove)
                int hist = history[pos.stm ^ 1][fromSq(m)][toSq(m)];
                R -= hist / 5000;

                // continuation history tweak, 1 ply back
                if (ply > 0) {
                    int pp = ss[ply - 1].movedPiece, pt = toSq(ss[ply - 1].currentMove);
                    if (pp > 0 && pp < 16 && pt < 64 && movingPiece > 0 && movingPiece < 16)
                        R -= contHist[pp][pt][movingPiece][toSq(m)] / 8000;
                }
                // 2 ply back
                if (ply >= 2) {
                    int pp = ss[ply - 2].movedPiece, pt = toSq(ss[ply - 2].currentMove);
                    if (pp > 0 && pp < 16 && pt < 64 && movingPiece > 0 && movingPiece < 16)
                        R -= contHist[pp][pt][movingPiece][toSq(m)] / 16000;
                }
            }
            R = max(1, min(R, newDepth - 1));
            int reducedDepth = newDepth - R;
            score = -pvSearch(pos, -(alpha + 1), -alpha, reducedDepth, ply + 1, true, true, m);
            // full-depth null-window re-search if the reduced one beat alpha
            if (score > alpha && reducedDepth < newDepth)
                score = -pvSearch(pos, -(alpha + 1), -alpha, newDepth, ply + 1, true, !cutNode, m);
        } else if (!isPV || movesSearched == 0) {
            // first PV move gets a full window; non-PV always a null window
            score = -pvSearch(pos, -beta, -alpha, newDepth, ply + 1, true,
                            isPV ? false : !cutNode, m);
        } else {
            // later PV move, no LMR: null-window scout
            score = -pvSearch(pos, -(alpha + 1), -alpha, newDepth, ply + 1, true, true, m);
        }

        // step 2: PV re-search at full window when the scout/LMR looks good
        if (isPV && movesSearched > 0 && score > alpha && score < beta)
            score = -pvSearch(pos, -beta, -alpha, newDepth, ply + 1, true, false, m);

        pos.undoMove(m);

        if (isCap && capCount < 32)   capsSearched[capCount++]   = m;
        else if (!isCap && quietCount < 64) quietsSearched[quietCount++] = m;
        movesSearched++;
        if (isRoot) rootMoveNodes[fromSq(m)][toSq(m)] += nodes - nodesBeforeMove;

        if (info.stopped()) return 0;

        if (score > bestScore) {
            bestScore = score;
            bestMove  = m;
            isCap_best = isCap;
            if (score > alpha) {
                alpha = score;
                flag  = TT_EXACT;
                // update PV
                pvTable[ply][ply] = m;
                for (int j = ply + 1; j < pvLen[ply + 1]; j++)
                    pvTable[ply][j] = pvTable[ply + 1][j];
                pvLen[ply] = pvLen[ply + 1];

                if (score >= beta) {
                    flag      = TT_BETA;
                    int bonus = historyBonus(depth);

                    if (!isCap) {
                        // update killers
                        if (killers[ply][0] != m) {
                            killers[ply][1] = killers[ply][0];
                            killers[ply][0] = m;
                        }
                        // reward the best quiet, penalise the others we tried
                        bumpHistory(history[pos.stm][fromSq(m)][toSq(m)], bonus);
                        for (int q = 0; q < quietCount; q++) {
                            Move qm = quietsSearched[q];
                            if (qm != m)
                                bumpHistory(history[pos.stm][fromSq(qm)][toSq(qm)], -bonus);
                        }

                        // continuation history update, 1 ply back
                        if (prevMove != MOVE_NONE) {
                            int pp = pos.board[toSq(prevMove)], pt = toSq(prevMove);
                            if (pp > 0 && pp < 16 && pt < 64) {
                                counterMove[pp][pt] = m;
                                int cp = movingPiece; // movingPiece handles promotions
                                if (cp > 0 && cp < 16) {
                                    bumpHistory16(contHist[pp][pt][cp][toSq(m)], bonus);
                                    for (int q = 0; q < quietCount; q++) {
                                        Move qm  = quietsSearched[q];
                                        int  qpc = pos.board[fromSq(qm)];
                                        if (qm != m && qpc > 0 && qpc < 16)
                                            bumpHistory16(contHist[pp][pt][qpc][toSq(qm)], -bonus);
                                    }
                                }
                            }
                        }

                        // 2 ply back
                        if (ply >= 2 && ss[ply - 2].currentMove != MOVE_NONE) {
                            int pp = ss[ply - 2].movedPiece, pt = toSq(ss[ply - 2].currentMove);
                            if (pp > 0 && pp < 16 && pt < 64) {
                                int cp = movingPiece; // movingPiece handles promotions
                                if (cp > 0 && cp < 16) {
                                    bumpHistory16(contHist[pp][pt][cp][toSq(m)], bonus);
                                    for (int q = 0; q < quietCount; q++) {
                                        Move qm  = quietsSearched[q];
                                        int  qpc = pos.board[fromSq(qm)];
                                        if (qm != m && qpc > 0 && qpc < 16)
                                            bumpHistory16(contHist[pp][pt][qpc][toSq(qm)], -bonus);
                                    }
                                }
                            }
                        }
                    } else {
                        // capture history update
                        int mp = movingPiece; // movingPiece handles promotions
                        int v  = typeOf(pos.board[toSq(m)]);
                        if (moveFlag(m) == 2) v = PAWN;
                        if (mp > 0 && mp < 16 && v < 7) {
                            bumpHistory(captureHist[mp][toSq(m)][v], bonus);
                            for (int q = 0; q < capCount; q++) {
                                Move cm2 = capsSearched[q];
                                if (cm2 == m) continue;
                                int cp2 = pos.board[fromSq(cm2)];
                                int cv  = typeOf(pos.board[toSq(cm2)]);
                                if (moveFlag(cm2) == 2) cv = PAWN;
                                if (cp2 > 0 && cp2 < 16 && cv < 7)
                                    bumpHistory(captureHist[cp2][toSq(cm2)][cv], -bonus);
                            }
                        }
                        // penalise quiets we tried before this capture cutoff
                        for (int q = 0; q < quietCount; q++) {
                            Move qm = quietsSearched[q];
                            bumpHistory(history[pos.stm][fromSq(qm)][toSq(qm)], -bonus);
                        }
                    }
                    break;
                }
            }
        }
    }

    if (movesSearched == 0) {
        return kingInCheck ? -MATE_SCORE + ply : 0; // checkmate or stalemate
    }

    if (excludedMove == MOVE_NONE) {
        ttSave(pos.hash, bestScore, kingInCheck ? TT_NO_EVAL : rawStaticEval, bestMove, depth, flag, ply);

        // update correction history when the result is trustworthy
        if (!kingInCheck && bestMove != MOVE_NONE && !isCap_best
            && !(flag == TT_ALPHA && bestScore >= rawStaticEval)
            && !(flag == TT_BETA  && bestScore <= rawStaticEval))
            updateCorrection(pos.stm, pos.pawnKey, wKsq, bKsq, bestScore, rawStaticEval, depth);
    }
    return bestScore;
}

// iterative deepening

// one worker's ID loop. every thread runs it; only main prints info + enforces
// time/soft node limits. helpers just keep deepening until stopFlag, feeding the
// TT. each finished iteration publishes bestMove/score/depth/PV for the vote.
void Worker::iterativeDeepen() {
    Position& pos     = this->pos;
    Move localBest    = MOVE_NONE;
    Move prevBestMove = MOVE_NONE;
    int  prevScore    = 0, prevPrevScore = 0, stability = 0;

    // best line so far, kept across iterations so we never emit an empty PV.
    Move savedPV[MAX_PLY];
    int  savedPVLen = 0;

    // multipv: clamp line count to legal root moves. at the default MultiPV=1 this
    // collapses to one line and search is bit identical to single pv.
    int effMultiPV = 1;
    if (multiPV > 1) {
        MoveList rml; genMoves(pos, rml);
        int legal = 0;
        for (int i = 0; i < rml.count; i++)
            if (pos.playMove(rml.moves[i])) { pos.undoMove(rml.moves[i]); legal++; }
        effMultiPV = max(1, min(multiPV, min(legal, MAX_MULTIPV)));
        for (int i = 0; i < MAX_MULTIPV; i++) prevScoreMulti[i] = 0;
    }

    for (int depth = 1; depth <= info.maxDepth; depth++) {
        rootExclCount = 0;
        bool aborted  = false;

        // search each PV line; line pi excludes the best moves of lines 0..pi-1.
        for (int pi = 0; pi < effMultiPV; pi++) {
            pvIdx = pi;
            int score;
            int aspBase = (effMultiPV > 1) ? prevScoreMulti[pi] : prevScore;

            if (depth >= 5) {
                // aspiration window
                int delta      = 12;
                int aspAlpha   = aspBase - delta;
                int aspBeta    = aspBase + delta;

                while (true) {
                    score = pvSearch(pos, aspAlpha, aspBeta, depth, 0, true);
                    if (info.stopped()) break;
                    if (score <= aspAlpha) {
                        aspBeta   = (aspAlpha + aspBeta) / 2;
                        aspAlpha  = max(aspAlpha - delta, -INF_SCORE);
                        delta    += delta / 3 + 5;
                    } else if (score >= aspBeta) {
                        aspBeta  = min(aspBeta + delta, INF_SCORE);
                        delta   += delta / 3 + 5;
                    } else {
                        break;
                    }
                }
            } else {
                score = pvSearch(pos, -INF_SCORE, INF_SCORE, depth, 0, true);
            }

            if (info.stopped() && depth > 1) { aborted = true; break; }

            prevScoreMulti[pi] = score;
            multiPvScore[pi]   = score;

            // record this line from pvTable[0] (best of the non-excluded moves).
            Move lineMove = MOVE_NONE;
            if (pvLen[0] > 0) {
                multiPvLineLen[pi] = pvLen[0];
                for (int i = 0; i < pvLen[0]; i++) multiPvLine[pi][i] = pvTable[0][i];
                lineMove = pvTable[0][0];
                rootExcl[rootExclCount++] = lineMove;   // exclude it from later lines
            } else {
                multiPvLineLen[pi] = 0;
            }

            // emit this PV line (main thread only). GUIs draw an arrow per line.
            if (isMain) {
                long long total   = nodesSearched();
                int       elapsed = info.elapsed();
                long long nps     = elapsed > 0 ? (total * 1000 / elapsed) : total;
                cout << "info depth " << depth
                     << " seldepth " << max(depth, seldepth)
                     << " multipv " << (pi + 1) << " score ";
                if (abs(score) >= MATE_SCORE - MAX_PLY) {
                    int mate = (score > 0) ? (MATE_SCORE - score + 1) / 2
                                           : -(MATE_SCORE + score + 1) / 2;
                    cout << "mate " << mate;
                } else {
                    cout << "cp " << score;
                }
                cout << " nodes " << total << " nps " << nps
                     << " hashfull " << ttUsage() << " tbhits 0"
                     << " time " << elapsed << " pv";
                if (multiPvLineLen[pi] > 0) {
                    for (int i = 0; i < multiPvLineLen[pi]; i++) cout << " " << moveToUci(multiPvLine[pi][i]);
                } else if (lineMove != MOVE_NONE) {
                    cout << " " << moveToUci(lineMove);
                }
                cout << endl;
            }
        }

        if (aborted) break;

        // line 0 is the move we actually play; it drives PV / time / voting.
        prevPrevScore = prevScore;
        prevScore     = multiPvScore[0];

        if (multiPvLineLen[0] > 0) {
            savedPVLen = multiPvLineLen[0];
            for (int i = 0; i < savedPVLen; i++) savedPV[i] = multiPvLine[0][i];
            localBest = savedPV[0];
        } else if (savedPVLen == 0 && localBest != MOVE_NONE) {
            savedPV[0]  = localBest;
            savedPVLen  = 1;
        }
        stability     = (localBest == prevBestMove) ? min(stability + 1, 10) : 0;
        prevBestMove  = localBest;

        // publish this iteration's result for the final thread vote.
        bestMove       = localBest;
        bestScore      = prevScore;
        completedDepth = depth;
        rootPVLen      = savedPVLen;
        for (int i = 0; i < savedPVLen; i++) rootPV[i] = savedPV[i];

        if (isMain) {
            long long total   = nodesSearched();
            int       elapsed = info.elapsed();

            // time management (main thread only).
            if (info.useTime) {
                double tf = 1.0;
                // stability: spend less time when the best move is sticky
                if      (stability >= 6) tf *= 0.50;
                else if (stability >= 4) tf *= 0.65;
                else if (stability >= 2) tf *= 0.80;
                else if (stability == 0) tf *= 1.20;
                // score drop: spend more time when the score is falling
                if (depth >= 6) {
                    int drop = prevPrevScore - prevScore;
                    if      (drop >  60) tf *= 1.70;
                    else if (drop >  30) tf *= 1.40;
                    else if (drop >  10) tf *= 1.15;
                    else if (drop < -30) tf *= 0.70; // score improving = use less time
                }
                // effort scaling: lots of nodes on the best move = easy choice, spend
                // less; effort spread out = hard, spend more. uses this thread's own
                // node counts so the ratio lines up.
                if (depth >= 6 && localBest != MOVE_NONE && nodes > 0) {
                    double ratio = (double)rootMoveNodes[fromSq(localBest)][toSq(localBest)]
                                 / (double)nodes;
                    double nodeScale = 1.72 - 0.90 * ratio;   // ratio 0.80, 1.00
                    if (nodeScale < 0.80) nodeScale = 0.80;
                    if (nodeScale > 1.45) nodeScale = 1.45;
                    tf *= nodeScale;
                }
                if (elapsed >= (int)(info.allocTime * tf)) break;
            }

            // soft node limit: stop at this ID boundary once we're past it.
            if (info.softNodeLimit > 0 && total >= info.softNodeLimit) break;
        }
    }
}

// thread voting: pick the move we actually play from all workers' results.
// each thread votes for its move with weight (score - worstScore + k) *
// completedDepth, so deeper, better-scoring searches count for more, and a
// proven winning mate always wins. (same weighted-vote idea Stockfish uses.)
Worker* voteBestThread() {
    Worker* best = workers[0].get();
    if (numThreads == 1) return best;

    int minScore = INF_SCORE;
    for (auto& w : workers)
        if (w->completedDepth > 0) minScore = min(minScore, w->bestScore);
    if (minScore == INF_SCORE) return best; // nobody finished a depth

    struct Vote { Move m; long long v; };
    std::vector<Vote> tally;
    auto addVote = [&](Move m, long long v) {
        for (auto& e : tally) if (e.m == m) { e.v += v; return; }
        tally.push_back({m, v});
    };
    for (auto& w : workers) {
        if (w->completedDepth == 0 || w->bestMove == MOVE_NONE) continue;
        addVote(w->bestMove, (long long)(w->bestScore - minScore + 10) * w->completedDepth);
    }
    auto votesFor = [&](Move m) -> long long {
        for (auto& e : tally) if (e.m == m) return e.v;
        return 0;
    };

    for (auto& w : workers) {
        Worker* c = w.get();
        if (c->completedDepth == 0 || c->bestMove == MOVE_NONE) continue;
        bool bestMate = abs(best->bestScore) >= MATE_SCORE - MAX_PLY && best->bestScore > 0;
        bool candMate = abs(c->bestScore)    >= MATE_SCORE - MAX_PLY && c->bestScore > 0;
        if (candMate) {
            // prefer a winning mate; among mates prefer the shorter (higher score).
            if (!bestMate || c->bestScore > best->bestScore) best = c;
        } else if (bestMate) {
            // keep the existing winning mate.
        } else if (votesFor(c->bestMove) > votesFor(best->bestMove)) {
            best = c;
        } else if (votesFor(c->bestMove) == votesFor(best->bestMove)
                   && c->completedDepth > best->completedDepth) {
            best = c;
        }
    }
    return best;
}

// launch the helper threads on the root, run main's search in place, then join
// and return the voted best move. the TT generation is bumped once here, shared
// by all threads.
Move searchRoot(const Position& root) {
    stopFlag.store(false, memory_order_relaxed);
    info.startTime = chrono::steady_clock::now();
    ttAge++;

    if (workers.empty()) resizeThreadPool(numThreads);
    for (auto& w : workers) w->setupForSearch(root);

    // spawn helpers (1..numThreads-1); the main worker runs right here.
    std::vector<std::thread> pool;
    pool.reserve(numThreads > 1 ? numThreads - 1 : 0);
    for (int i = 1; i < numThreads; i++)
        pool.emplace_back([i] { workers[i]->iterativeDeepen(); });

    workers[0]->iterativeDeepen();

    // main is done deciding: tell helpers to wind down, then join them all.
    stopFlag.store(true, memory_order_relaxed);
    for (auto& t : pool) t.join();

    Worker* best = voteBestThread();
    Move    bestMove = best->bestMove;

    // if the vote picked a non-main thread, surface its line before bestmove so
    // the GUI's shown PV matches the move we actually play.
    if (best != workers[0].get() && best->rootPVLen > 0) {
        long long total   = nodesSearched();
        int       elapsed = info.elapsed();
        long long nps     = elapsed > 0 ? (total * 1000 / elapsed) : total;
        cout << "info depth " << best->completedDepth
             << " seldepth " << max(best->completedDepth, best->seldepth)
             << " multipv 1 score ";
        int sc = best->bestScore;
        if (abs(sc) >= MATE_SCORE - MAX_PLY) {
            int mate = (sc > 0) ? (MATE_SCORE - sc + 1) / 2 : -(MATE_SCORE + sc + 1) / 2;
            cout << "mate " << mate;
        } else {
            cout << "cp " << sc;
        }
        cout << " nodes " << total << " nps " << nps
             << " hashfull " << ttUsage() << " tbhits 0 time " << elapsed << " pv";
        for (int i = 0; i < best->rootPVLen; i++) cout << " " << moveToUci(best->rootPV[i]);
        cout << endl;
    }

    // safety net: never emit an illegal/empty bestmove. fall back to any thread
    // that found one, else the first legal root move.
    if (bestMove == MOVE_NONE) {
        for (auto& w : workers)
            if (w->bestMove != MOVE_NONE) { bestMove = w->bestMove; break; }
    }
    if (bestMove == MOVE_NONE) {
        MoveList ml; genMoves(workers[0]->pos, ml);
        for (int i = 0; i < ml.count; i++)
            if (workers[0]->pos.playMove(ml.moves[i])) {
                workers[0]->pos.undoMove(ml.moves[i]);
                bestMove = ml.moves[i];
                break;
            }
    }
    return bestMove;
}

// uci

Position pos;
atomic<bool> quitRequested{false};

// non blocking stdin check, so we can catch "stop"/"quit"/"isready" mid search
// without a background thread (threading on win/mingw was flaky with 2 engines).
bool inputWaiting() {
#ifdef _WIN32
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    if (h == NULL || h == INVALID_HANDLE_VALUE) return false;
    DWORD type = GetFileType(h);
    if (type == FILE_TYPE_PIPE) {
        DWORD avail = 0;
        if (!PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) return false;
        return avail > 0;
    } else if (type == FILE_TYPE_CHAR) {
        return WaitForSingleObject(h, 0) == WAIT_OBJECT_0;
    }
    // disk/unknown: assume always available, getline won't block on EOF.
    return true;
#else
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(0, &rfds);
    struct timeval tv = {0, 0};
    return select(1, &rfds, NULL, NULL, &tv) > 0;
#endif
}

#ifndef DATAGEN_NO_MAIN
void logFromGui(const std::string& s); // defined below (UCI I/O logging)
// drain pending UCI commands mid search. honor "stop"/"quit" right away, answer
// "isready"; ignore the rest (GUI should send "stop" before anything else).
void drainPending() {
    while (inputWaiting()) {
        string line;
        if (!getline(cin, line)) {
            quitRequested.store(true, memory_order_relaxed);
            stopFlag.store(true, memory_order_relaxed);
            return;
        }
        logFromGui(line);
        istringstream is(line);
        string tok;
        if (!(is >> tok)) continue;
        if (tok == "stop") {
            stopFlag.store(true, memory_order_relaxed);
        } else if (tok == "quit") {
            quitRequested.store(true, memory_order_relaxed);
            stopFlag.store(true, memory_order_relaxed);
            return;
        } else if (tok == "isready") {
            cout << "readyok" << endl;
        }
        // other commands mid-search are protocol violations, so ignore them.
    }
}
#endif // DATAGEN_NO_MAIN

void cmdGo(istringstream& is) {
    string tok;
    int  wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1, depth = MAX_PLY;
    int  movestogo = 0;
    bool infinite = false;
    bool wtimeSet = false, btimeSet = false, movetimeSet = false, nodesSet = false;
    long long nodesLimit = 0;

    while (is >> tok) {
        if      (tok == "wtime")     { is >> wtime;  wtimeSet = true; }
        else if (tok == "btime")     { is >> btime;  btimeSet = true; }
        else if (tok == "winc")      is >> winc;
        else if (tok == "binc")      is >> binc;
        else if (tok == "movetime")  { is >> movetime; movetimeSet = true; }
        else if (tok == "depth")     is >> depth;
        else if (tok == "nodes")     { is >> nodesLimit; nodesSet = true; }
        else if (tok == "movestogo") is >> movestogo;
        else if (tok == "infinite")  infinite = true;
    }

    info.maxDepth      = min(depth, MAX_PLY - 1);
    info.useTime       = false;
    info.softNodeLimit = 0;   // reset each "go" so a prior "go nodes" can't leak
    info.hardNodeLimit = 0;

    // clock present for stm? check the token, not its value; wtime 0 or even
    // negative still means we're on a clock and must move (else we stall + lose).
    bool haveClock = (pos.stm == WHITE) ? wtimeSet : btimeSet;

    if (movetimeSet) {
        info.useTime  = true;
        info.allocTime = max(movetime, 1);
        info.hardTime  = max(movetime, 1);
    } else if (!infinite && haveClock) {
        int tl  = max((pos.stm == WHITE) ? wtime : btime, 1); // clamp 0/neg, move now
        int inc = max((pos.stm == WHITE) ? winc  : binc, 0);
        info.useTime = true;

        int safeTime  = max(tl - 50, 1);               // 50ms safety margin for move overhead
        int movesLeft;
        if (movestogo > 0)
            movesLeft = max(movestogo, 1);              // use actual movestogo from UCI
        else
            movesLeft = max(10, 30 - pos.fullmoves / 3); // smoother estimate

        // when the increment is big relative to time, lean on it more
        int incUsage = (inc > 0 && tl > inc * 2) ? inc * 9 / 10 : inc * 3 / 4;
        int base     = safeTime / movesLeft + incUsage;
        base         = max(base, 1);
        base         = min(base, safeTime / 3);         // never use more than 1/3 of remaining time

        info.allocTime = base;
        info.hardTime  = min(base * 4, safeTime / 2);   // tighter hard limit (was base*5, 3/4)
        info.hardTime  = max(info.hardTime, 1);
    }

    // "go nodes N": fixed node budget. soft limit (total nodes, checked each ID
    // boundary) is smp correct + guarantees depth 1; hard limit is a tight per
    // thread cap for the single thread case.
    if (nodesSet) {
        info.useTime = false;
        int n = (int)min(max(nodesLimit, 1LL), 2147483647LL);
        info.softNodeLimit = n;
        info.hardNodeLimit = n;
    }

    Move best = searchRoot(pos);
    cout << "bestmove " << moveToUci(best) << endl;
}

void cmdPosition(istringstream& is) {
    string tok;
    is >> tok;
    if (tok == "startpos") {
        pos.loadFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        is >> tok; // consume "moves" token if present
    } else if (tok == "fen") {
        string fen;
        while (is >> tok && tok != "moves") fen += tok + " ";
        pos.loadFen(fen);
    }
    while (is >> tok) {
        if (tok == "moves") continue;
        Move m = uciToMove(pos, tok);
        pos.playMove(m);
    }
}

// standard bench positions
const string BenchFens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/3P1N1P/PPP1NPP1/R2Q1RK1 w - - 0 10",
    "r1bqkbnr/pppppppp/2n5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
    "2r3k1/pp3pp1/4p2p/3pP3/1P1P4/P3R3/5PPP/6K1 w - - 0 1",
    "r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    "r1b1kb1r/ppqp1ppp/2n1pn2/8/3NP3/2N1B3/PPP2PPP/R2QKB1R w KQkq - 5 7",
};

void runBench() {
    // bench is single threaded and deterministic: a fresh zero-init Worker, so the
    // node count doesn't depend on earlier UCI commands (Threads/go). handy for
    // checking a rebuild didn't change search behaviour.
    auto w = std::make_unique<Worker>();
    w->isMain   = true;
    w->threadId = 0;
    w->wipeTables();

    long long totalN = 0;
    auto start = chrono::steady_clock::now();
    info.maxDepth      = 10;
    info.useTime       = false;
    info.softNodeLimit = 0;
    info.hardNodeLimit = 0;

    for (const string& fen : BenchFens) {
        Position bpos;
        bpos.loadFen(fen);
        stopFlag.store(false, memory_order_relaxed);
        info.startTime = chrono::steady_clock::now();
        ttAge++;
        w->setupForSearch(bpos); // copy pos, age history, clear killers/ss, nodes=0

        for (int depth = 1; depth <= 10; depth++) {
            w->pvSearch(w->pos, -INF_SCORE, INF_SCORE, depth, 0, true);
            if (info.stopped()) break;
        }
        totalN += w->nodes;
    }

    auto end = chrono::steady_clock::now();
    int elapsed = (int)chrono::duration_cast<chrono::milliseconds>(end - start).count();
    long long nps = elapsed > 0 ? totalN * 1000 / elapsed : totalN;
    cout << totalN << " nodes " << nps << " nps" << endl;
}

void sendIdAndOptions() {
    cout << "id name Hyperia v2" << endl;
    cout << "id author Hawkdev1" << endl;
    cout << "option name Hash type spin default 64 min 1 max 1024" << endl;
    cout << "option name Threads type spin default 1 min 1 max " << MAX_THREADS << endl;
    cout << "option name MultiPV type spin default 1 min 1 max " << MAX_MULTIPV << endl;
    cout << "uciok" << endl;
}

// optional UCI i/o logging. turn on with ` log <file>` or HYPERIA_LOG; off by
// default. "< " lines came from the GUI, everything else is what we sent.
std::ofstream g_uciLog;
struct TeeBuf : std::streambuf {
    std::streambuf *a, *b;
    TeeBuf(std::streambuf* a_, std::streambuf* b_) : a(a_), b(b_) {}
    int overflow(int c) override {
        if (c == EOF) return 0;
        if (a->sputc((char)c) == EOF) return EOF;
        b->sputc((char)c);
        return c;
    }
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        a->sputn(s, n); b->sputn(s, n); return n;
    }
    int sync() override { b->pubsync(); return a->pubsync(); }
};
void startUciLog(const std::string& path) {
    if (path.empty()) return;
    g_uciLog.open(path, std::ios::out | std::ios::app);
    if (!g_uciLog.is_open()) return;
    static TeeBuf tee(std::cout.rdbuf(), g_uciLog.rdbuf());
    std::cout.rdbuf(&tee);   // mirror all engine output into the log too
}
inline void logFromGui(const std::string& s) {
    if (g_uciLog.is_open()) { g_uciLog << "< " << s << "\n"; g_uciLog.flush(); }
}

void runUciLoop() {
    sendIdAndOptions();
    ttResize(64);
    resizeThreadPool(1);

    string line, tok;
    while (getline(cin, line)) {
        logFromGui(line);
        istringstream is(line);
        is >> tok;

        if (tok == "uci") {
            sendIdAndOptions();
        } else if (tok == "isready") {
            cout << "readyok" << endl;
        } else if (tok == "setoption") {
            string name, value;
            is >> name; // "name"
            if (name == "name") {
                is >> name;
                is >> value; // "value"
                if (value == "value") is >> value;
                if (name == "Hash")    { try { ttResize(stoi(value));    } catch (...) {} }
                if (name == "Threads") { try { resizeThreadPool(stoi(value)); } catch (...) {} }
                if (name == "MultiPV") { try { multiPV = max(1, min(MAX_MULTIPV, stoi(value))); } catch (...) {} }
            }
        } else if (tok == "ucinewgame") {
            ttWipe();
            for (auto& w : workers) w->wipeTables();
        } else if (tok == "position") {
            cmdPosition(is);
        } else if (tok == "go") {
            cmdGo(is);
            if (quitRequested.load(memory_order_relaxed)) break;
        } else if (tok == "stop") {
            // No search is running here (cmdGo is synchronous); ignore.
        } else if (tok == "bench") {
            runBench();
        } else if (tok == "quit") {
            break;
        }
    }
}

void initEngine() {
    buildAttackTables();
    buildZobrist();
    buildLmrTable();
    buildCastleMasks();
}

#ifndef DATAGEN_NO_MAIN
int main(int argc, char** argv) {
#ifdef _WIN32
    // UCI is LF only. windows text mode tacks a CR on every \n, which some GUIs
    // (ChessUI) choke on, no analysis arrow. binary mode = what we cout is what
    // the GUI gets.
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stdin),  _O_BINARY);
#endif
    // Optional UCI I/O logging: ` log <file>` or HYPERIA_LOG=<file>.
    {
        std::string logPath;
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            if ((a == "--log" || a == "-log") && i + 1 < argc) logPath = argv[++i];
        }
        if (logPath.empty()) { const char* e = std::getenv("HYPERIA_LOG"); if (e) logPath = e; }
        startUciLog(logPath);
    }
    initEngine();
    pos.loadFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    runUciLoop();
    delete[] tt;
    return 0;
}
#endif // DATAGEN_NO_MAIN
