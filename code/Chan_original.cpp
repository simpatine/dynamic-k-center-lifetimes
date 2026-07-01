#include "shared_functions.h"
#include <vector>
#include <random>
#include <unordered_map>
using namespace std;
 
static const unsigned int NOT_IN_SET = (unsigned int)-1;
 
// Reproducible shuffle, mirroring sozio.cpp's fixed-seed choice so the two
// implementations differ only in algorithm, not in RNG seeding.
static mt19937 rng(42);
 
// -------------------------------------------------------------------------
// Global point store, shared across all levels.
//
// Coordinates live once, indexed by a dense INTERNAL index.  External ids
// (dense 0..n-1 from the generator, but possibly sparse in general) are mapped
// to internal indices, and freed internal indices are recycled so the store
// stays sized to the active set rather than the whole stream.
// -------------------------------------------------------------------------
struct PointStore {
    vector<vector<double>> coords; // coords[idx] : coordinates of internal idx
    vector<int>            ext_id;  // ext_id[idx] : external id of internal idx
    vector<int>            freelist;
    unordered_map<int,int> idx_of;  // external id -> internal idx
 
    int capacity() const { return (int)coords.size(); }
};
 
// Per-element location inside a level's set collection.
struct ElemPtr {
    unsigned int set_index;
    unsigned int pointer; // position within sets[set_index]
    ElemPtr() : set_index(NOT_IN_SET), pointer(NOT_IN_SET) {}
};
 
// -------------------------------------------------------------------------
// One level = one guess gamma. Direct translation of Fully_adv_cluster.
// -------------------------------------------------------------------------
struct Level {
    unsigned int nb = 0;          // number of currently used clusters
    unsigned int k;               // max clusters
    double radius;                // assignment threshold (= 2*gamma)
 
    vector<unsigned int> centers; // centers[i] = internal idx of cluster i's center
    vector<double>       true_rad;// exact radius reached by each cluster
 
    // The set collection: sets[0..k-1] are clusters, sets[k] is U.
    vector<vector<unsigned int>> sets;
    vector<ElemPtr>              elm_ptr; // indexed by internal idx (shared by all sets here)
 
    PointStore* store = nullptr;
 
    Level(unsigned int k, double radius, PointStore* store)
        : k(k), radius(radius), centers(k + 1, 0), true_rad(k + 1, 0.0),
          sets(k + 1), elm_ptr(store->capacity()), store(store) {}
 
    // Grow elm_ptr when the store gains a brand-new internal index.
    void on_capacity_grow() {
        if ((int)elm_ptr.size() < store->capacity())
            elm_ptr.resize(store->capacity());
    }
 
    double dist_idx(unsigned int a, unsigned int b) {
        return dist(store->coords[a], store->coords[b]);
    }
 
    // --- set_collection primitives (O(1)) --------------------------------
    void set_add(unsigned int set_index, unsigned int e) {
        elm_ptr[e].set_index = set_index;
        elm_ptr[e].pointer   = (unsigned int)sets[set_index].size();
        sets[set_index].push_back(e);
    }
 
    void set_remove(unsigned int e) {
        unsigned int s   = elm_ptr[e].set_index;
        unsigned int pos = elm_ptr[e].pointer;
        unsigned int last = sets[s].back();
        sets[s][pos] = last;
        elm_ptr[last].pointer = pos;
        sets[s].pop_back();
        elm_ptr[e].set_index = NOT_IN_SET;
        elm_ptr[e].pointer   = NOT_IN_SET;
    }
 
    unsigned int get_set_index(unsigned int e) const { return elm_ptr[e].set_index; }
 
    // --- fully_adv_k_center_add ------------------------------------------
    void add(unsigned int index) {
        for (unsigned int i = 0; i < nb; i++) {
            double tmp = dist_idx(index, centers[i]);
            if (radius >= tmp) {              // join first center within radius
                set_add(i, index);
                true_rad[i] = max(true_rad[i], tmp);
                return;
            }
        }
        set_add(nb, index);                  // set nb; == k means it lands in U
        if (nb < k) {
            centers[nb]  = index;
            true_rad[nb] = 0.0;
            nb++;
        }
    }
 
    // --- fully_adv_k_center_delete ---------------------------------------
    void del(unsigned int element_index) {
        unsigned int cluster_index = get_set_index(element_index);
        set_remove(element_index);
 
        if (cluster_index < k && element_index == centers[cluster_index]) {
            nb = cluster_index;
 
            // remove_all_elements_after_set: sweep sets [cluster_index..k].
            vector<unsigned int> helper;
            for (unsigned int s = cluster_index; s <= k; s++) {
                for (unsigned int e : sets[s]) {
                    elm_ptr[e].set_index = NOT_IN_SET;
                    elm_ptr[e].pointer   = NOT_IN_SET;
                    helper.push_back(e);
                }
                sets[s].clear();
            }
 
            // shuffle_array (Fisher-Yates, same construction as the original)
            unsigned int sz = (unsigned int)helper.size();
            if (sz) {
                for (unsigned int i = 0; i + 1 < sz; i++) {
                    unsigned int pick = i + (unsigned int)(rng() % (sz - i));
                    swap(helper[i], helper[pick]);
                }
            }
 
            for (unsigned int i = 0; i < sz; i++)
                add(helper[i]);
        }
    }
 
    bool feasible() const { return sets[k].empty(); } // U empty
};
 
// -------------------------------------------------------------------------
// Driver: owns the point store and one Level per guess.
// -------------------------------------------------------------------------
struct Solver {
    PointStore store;
    vector<Level> levels;
    int k;
 
    Solver(int k, const vector<double>& Gamma) : k(k) {
        levels.reserve(Gamma.size());
        for (double gamma : Gamma)
            levels.emplace_back((unsigned int)k, 2.0 * gamma, &store);
    }
 
    // Allocate (or recycle) an internal index for a freshly inserted id.
    unsigned int alloc_idx(int id, const vector<double>& coords) {
        int idx;
        if (!store.freelist.empty()) {
            idx = store.freelist.back();
            store.freelist.pop_back();
            store.coords[idx] = coords;
            store.ext_id[idx] = id;
        } else {
            idx = store.capacity();
            store.coords.push_back(coords);
            store.ext_id.push_back(id);
            for (auto& lvl : levels) lvl.on_capacity_grow();
        }
        store.idx_of[id] = idx;
        return (unsigned int)idx;
    }
 
    void Insert(int id, const vector<double>& coords) {
        unsigned int idx = alloc_idx(id, coords);
        for (auto& lvl : levels) lvl.add(idx);
    }
 
    void Delete(int id) {
        auto it = store.idx_of.find(id);
        if (it == store.idx_of.end()) return; // unknown id: nothing to do
        unsigned int idx = (unsigned int)it->second;
        for (auto& lvl : levels) lvl.del(idx);
        store.idx_of.erase(it);
        store.freelist.push_back((int)idx); // recycle the slot
    }
 
    // Smallest-radius feasible level; pads to k ids like sozio.cpp.
    void print_solution() {
        for (auto& lvl : levels) {
            if (lvl.feasible()) {
                for (unsigned int i = 0; i < lvl.nb; i++)
                    cout << store.ext_id[lvl.centers[i]] << " ";
                for (unsigned int i = lvl.nb; i < (unsigned int)k && lvl.nb > 0; i++)
                    cout << store.ext_id[lvl.centers[lvl.nb - 1]] << " ";
                cout << "\n";
                return;
            }
        }
    }
};
 
int main(int argc, char* argv[]) {
    if (argc != 3) {
        cout << "Usage: ./Chan_original K eps\n";
        return 0;
    }
 
    int    k   = atoi(argv[1]);
    double eps = atof(argv[2]);
 
    vector<double> Gamma = generate_guesses(eps);
    Solver solver(k, Gamma);
 
    int n, d;
    read_header(n, d);
    (void)n; (void)d;
 
    Benchmarking bench;
    operation op;
    vector<double> coords;
    while (read_op(op, coords)) {
        if (op.f == Insert) {
            bench.n_saved_points += (int)Gamma.size();
            bench.start();
            solver.Insert(op.id, coords);
            bench.stop_update();
        } else if (op.f == Delete) {
            bench.n_saved_points -= (int)Gamma.size();
            bench.start();
            solver.Delete(op.id);
            bench.stop_update();
        } else {
            bench.start();
            solver.print_solution();
            bench.stop_query();
        }
        bench.max_saved_points = max(bench.max_saved_points, bench.n_saved_points);
    }
 
    bench.report("chan-original");
    return 0;
}
 
