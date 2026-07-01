#include "shared_functions.h"
#include <random>
#include <unordered_map>
#include <set>
using namespace std;

// ---------------------------------------------------------------------------
// Fully dynamic (2 + eps)-approximate k-centers, following Sections 3 and 4 of
//   Bateni, Esfandiari, Fichtenberger, Henzinger, Jayaram, Wang, Zhou,
//   "Optimal Fully Dynamic k-Centers Clustering" (arXiv:2112.07050).
//
// Section 3 reduces k-centers to the k-Bounded MIS problem: for every scale
// gamma in a geometric grid one builds the gamma-threshold graph G_gamma, in
// which (x, y) is an edge iff d(x, y) <= gamma, and maintains a top-(k+1)
// Lexicographically First Maximal Independent Set (LFMIS) of it under a random
// ranking pi. The smallest gamma whose LFMIS has size <= k yields a clustering
// of cost <= gamma, while the next-smaller scale being infeasible certifies a
// lower bound of gamma / (2 + eps) -- hence a (2 + eps)-approximation.
//
// Section 4 gives the data structure and Algorithms 1-3 that maintain that
// top-(k+1) LFMIS with a (modified) leader mapping under vertex insertions and
// deletions. This file implements one "guess" per scale exactly as in
// sozio.cpp / Ours2eps.cpp, with the guess being the Section-4 data structure
// for its threshold graph. Edges are queried on demand from the metric:
//   (u, v) in E_gamma  <=>  d(u, v) <= gamma.
// ---------------------------------------------------------------------------

mt19937_64 rng(42);
// pi(v) is drawn once per point id and shared across all scales, mirroring the
// single random ranking pi : V -> [0, 1] used throughout Section 4.
uniform_real_distribution<double> unit(0.0, 1.0);

struct item {
    int id;
    vector<double> coords;
    uint_fast64_t pi;  //random rank
    bool unclustered;
    item* leader;
    linked_node<item>* node;
    linked_list<item>* F;

    item(int id, vector<double> coords): id(id), coords(coords), pi(rng()), unclustered(false), leader(NULL), node(NULL), F(new linked_list<item>()) {}
};

double dist(item &a, item &b) {
    return dist(a.coords, b.coords);
}

struct guess {
    int k;
    double gamma;

    // Lk+1 is the ordered set L_{k+1} of leaders, kept sorted by pi in a linked
    // list, with |Lk+1| <= k + 1. The paper proves Lk+1 = LFMIS_{k+1}(G, pi)
    // after every update. centers stores the same vertices for O(1) indexed
    // access when emitting a solution.
    linked_list<item> Lk1;

    // Q is the priority queue of unclustered vertices: points that are neither
    // leaders nor followers because Lk+1 is already full of lower-ranked
    // vertices. Ordered by pi; std::set is used as an indexed priority queue so
    // that an unclustered vertex can also be erased in O(log n) on deletion.
    set<pair<uint_fast64_t,item*>> Q;
    unordered_map<int, linked_node<item>*> nodes_by_id;

    guess(int k, double gamma) : k(k), gamma(gamma) {}

    bool adjacent(const item &a, const item &b) {
        // Edge of the gamma-threshold graph G_gamma. Distinct endpoints only:
        // a vertex is never its own neighbour. Queried in (effectively)
        // constant time, the adjacency-oracle assumption of Section 4.
        if (a.id == b.id) return false;
        item x = a, y = b;
        return dist(x, y) <= gamma;
    }

    double max_rank_in_Lk1() {
        // max_{u in Lk+1} pi(u); Lk+1 is sorted by pi so this is the tail.
        return Lk1.end->value.pi;
    }

    // --- followers of a removed leader become unclustered -------------------
    // When a leader v leaves Lk+1 (it is deleted, demoted, or becomes a
    // follower), every w in F_v loses its leader: set l(w) = perp and push w
    // into Q. This is the repeated "for each w in F_v" block of Algorithms 2-3.
    void release_followers(item &v) {
        linked_list<item>* fv = v.F;
        for (auto fnode : fv->iter()) {
            item* w = &fnode->value;
            fv->del(fnode);
            w->leader = NULL;
            w->unclustered = true;
            Q.insert({w->pi, w});
        }
    }

    // Make v a fresh leader: append it to Lk+1 (sorted by pi) and give it an
    // empty follower list.
    void make_leader(item &v) {
        auto lnode = v.node;
        // Insert into Lk+1 keeping the list sorted by pi.
        linked_node<item>* cur = Lk1.start;
        while (cur && cur->value.pi < v.pi) cur = cur->next;
        if (!cur) {
            Lk1.append(lnode);
        } else if (!cur->prev) {
            lnode->next = cur;
            cur->prev = lnode;
            Lk1.start = lnode;
            Lk1.size++;
        } else {
            lnode->prev = cur->prev;
            lnode->next = cur;
            cur->prev->next = lnode;
            cur->prev = lnode;
            Lk1.size++;
        }
        v.leader = NULL;
        v.unclustered = false;
    }

    // Make v a follower of leader u: append v to F_u and set l(v) = u.
    void make_follower(item &v, item &u) {
        u.F->append(v.node);
        v.leader = &u;
        v.unclustered = false;
    }

    // Remove leader u from Lk+1 and push it, with its rank, into Q. Its
    // follower list F_u is left intact -- its followers keep following u while
    // u is an inactive leader sitting in the queue.
    void demote_leader_to_queue(item &u) {
        Lk1.del(u.node);
        u.leader = NULL;
        u.unclustered = true;
        Q.insert({u.pi, &u});
    }

    // === Algorithm 2: Insert(v, pi(v)) =====================================
    void Insert(item &v) {
        // Line 1: if Lk+1 is full and v outranks everyone in it, v cannot be
        // part of LFMIS_{k+1} yet -- defer it to the queue.
        if (Lk1.size == k + 1 && v.pi > max_rank_in_Lk1()) {
            v.unclustered = true;
            v.leader = NULL;
            Q.insert({v.pi, &v});
            return;
        }

        // Line 4: S = Lk+1 ∩ N(v), the leaders adjacent to v in G_gamma.
        vector<linked_node<item>*> S;
        for (auto lnode : Lk1.iter())
            if (adjacent(lnode->value, v))
                S.push_back(lnode);

        if (S.empty()) {
            // Lines 5-9: v has no leader neighbour, so it joins the LFMIS.
            make_leader(v);
            if (Lk1.size == k + 2) {
                // Overflow: evict the highest-ranked leader into the queue.
                demote_leader_to_queue(Lk1.end->value);
            }
        } else {
            // Line 11: u* = lowest-ranked leader neighbour of v.
            linked_node<item>* ustar = S[0];
            for (auto s : S)
                if (s->value.pi < ustar->value.pi) ustar = s;

            if (ustar->value.pi < v.pi) {
                // Lines 12-16: a lower-ranked leader eliminates v, so v becomes
                // a follower of u*. Line 13 ("if v is a leader") covers v being
                // an active leader in Lk+1; in our re-Insert flow v has just
                // been pulled from Lk+1 / Q, so any follower list it still owns
                // -- whether it was an active or an inactive leader -- must be
                // released first (lines 14-15).
                if (v.F->size) release_followers(v);
                make_follower(v, ustar->value);
            } else {
                // Lines 17-19: v outranks every leader neighbour. All of them
                // are eliminated by v: their followers are released, they
                // leave Lk+1, and they become followers of v. v itself becomes
                // the leader.
                make_leader(v);
                for (auto s : S) {
                    release_followers(s->value);
                    Lk1.del(s);
                    make_follower(s->value, v);
                }
            }
        }
    }

    // === Algorithm 3: Delete(v) ============================================
    void Delete(item &v) {

        if (v.leader != NULL) {
            // Lines 1-2: v just leaves its leader's follower list.
            v.leader->F->del(v.node);
        } else if (v.unclustered) {
            // Lines 3-8: v is in the queue. If it is an (inactive) leader, its
            // followers are released first.
            if (v.F->size)
                release_followers(v);
            Q.erase({v.pi, &v});
        } else if (v.leader == NULL) {
            // Lines 9-12: v is an active leader; release its followers and
            // drop it from Lk+1.
            release_followers(v);
            Lk1.del(v.node);
        }

        delete v.F;       // F is heap-allocated in the item ctor; nobody else owns it
        delete v.node;
    }

    // === Algorithm 1: Process Update =======================================
    void ProcessUpdate(int v, OpType op, const vector<double>* coords) {
        if (op == ::Insert) {
            // Line 2: generate pi(v) (drawn once, shared across scales) and
            // set l(v) = perp.
            linked_node<item>* node = new linked_node<item>(item(v, *coords));
            node->value.node = node;
            Insert(node->value);                                  // Line 3
            nodes_by_id[v] = node;
        } else {                                        // Line 5
            Delete(nodes_by_id[v]->value);
            nodes_by_id.erase(v);
        }

        // Lines 6-8: drain the queue while either Lk+1 has spare room, or the
        // queue's minimum outranks the current worst leader (so that top
        // element provably belongs in LFMIS_{k+1}).
        while (!Q.empty() &&
               ((int)Lk1.size <= k ||
                Q.begin()->first < max_rank_in_Lk1())) {
            item* u = Q.begin()->second;
            Q.erase(Q.begin());
            u->unclustered = false;
            u->leader = NULL;
            Insert(*u);
        }
    }

    // A scale is feasible when its top-(k+1) LFMIS has size at most k, i.e. it
    // is a genuine maximal independent set of size <= k. Equivalently Q must be
    // empty: a non-empty queue certifies an independent set of size k + 1.
    bool feasible() {
        return (int)Lk1.size <= k && Q.empty();
    }
};

// Prints the centers (the LFMIS) of the lowest-gamma feasible guess.
// Pads with the last center so exactly k ids are printed, matching the
// output convention of sozio.cpp and Ours2eps.cpp.
void print_solution(vector<guess>& guesses, int k) {
    for (auto& g : guesses) {
        if (g.feasible()) {
            int cnt = 0, last = -1;
            for (auto lnode : g.Lk1.iter()) {
                cout << lnode->value.id << " ";
                last = lnode->value.id;
                cnt++;
            }
            for (int i = cnt; i < k && cnt > 0; i++)
                cout << last << " ";
            cout << "\n";
            return;
        }
    }
    cout << "\n";
}

int main(int argc, char *argv[]) {

    if (argc != 3) {
        cout << "Usage: ./bateni K eps\n";
        return 0;
    }

    int k = atoi(argv[1]);
    double eps = atof(argv[2]);

    // Section 3 builds one threshold graph per scale r = rmin, (1+eps/2) rmin,
    // ... ; generate_guesses produces exactly this geometric grid.
    vector<double> Gamma = generate_guesses(eps);
    vector<guess> guesses;
    for (auto gamma : Gamma)
        guesses.push_back(guess(k, gamma));

    // Streaming input: only the current operation lives in memory.
    int n, d;
    read_header(n, d);
    (void)n; (void)d;

    Benchmarking bench;
    operation op;
    vector<double> coords;
    while (read_op(op, coords)) {
        if (op.f == Insert) {
            bench.n_saved_points += guesses.size();
            bench.start();
            for (auto& guess : guesses)
                guess.ProcessUpdate(op.id, Insert, &coords);
            bench.stop_update();
        } else if (op.f == Delete) {
            bench.n_saved_points -= guesses.size();
            bench.start();
            for (auto& guess : guesses)
                guess.ProcessUpdate(op.id, Delete, NULL);
            bench.stop_update();
        } else {
            bench.start();
            print_solution(guesses, k);
            bench.stop_query();
        }
        bench.max_saved_points = max(bench.max_saved_points, bench.n_saved_points);
    }

    bench.report("bateni");

}