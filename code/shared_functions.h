#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include <math.h>
#include <chrono>
#include <cstdlib> 
#include <cctype>
#include <sys/resource.h>
using namespace std;

const double DMIN = 1e-10;
const double DMAX = 1e1;

template<typename T>
struct linked_node {
    T value;
    linked_node<T> *prev, *next;

    linked_node<T>(T value) : value(value), prev(NULL), next(NULL){};
};

template<typename T>
struct linked_list {
    linked_node<T> *start, *end;
    int size;

    void append(linked_node<T>* point) {
        if(end){
            end->next = point;
            point->prev = end;
        }else{
            start = point;
            point->prev = NULL;
        }
        point->next = NULL;
        end = point;
        size++;
    }

    void del(linked_node<T>* point) {
        if(point->prev)
            point->prev->next = point->next;
        else if(point->next)
            start = point->next;
        else start = NULL;

        if(point->next)
            point->next->prev = point->prev;
        else if(point->prev)
            end = point->prev;
        else end = NULL;

        size--;
    }

    vector<linked_node<T>*> iter(){
        vector<linked_node<T>*> nodes;
        linked_node<T> *it = start;
        while(it){
            nodes.push_back(it);
            it = it->next;
        }
        return nodes;
    }

    linked_list() : start(NULL), end(NULL), size(0) {};
};

// Concatenates lists a and b into a new list.
// Warning: this splices a and b together in place; they must not be
// used after this call.
template<typename T>
linked_list<T> concat(linked_list<T>* a, linked_list<T>* b){
    linked_list<T> c;
    c.size = a->size + b->size;

    if(!a->start){
        c.start = b->start;
        c.end = b->end;
        return c;
    }

    if(!b->start){
        c.start = a->start;
        c.end = a->end;
        return c;
    }

    c.start = a->start;
    c.end = b->end;
    a->end->next = b->start;
    b->start->prev = a->end;

    return c;
}

template<typename T>
struct collection {

    vector<T*> items;
    int size = 0;

    // Records the element's index inside `items` so del() can locate it
    // in O(1) without a scan. Mirrors how a linked_node knows its own
    // position via prev/next.
    void append(T* point){
        point->pos = (int)items.size();
        items.push_back(point);
        size++;
    }

    // O(1) swap-remove: move the last element into the vacated slot and
    // pop the tail. Does NOT free the node -- node lifetime is owned
    // solely by guess::Delete, exactly as in the linked_list version.
    void del(T* point){
        int p = point->pos;
        T* last = items.back();
        items[p] = last;
        last->pos = p;
        items.pop_back();
        size--;
    }

    // Returns every live node (a snapshot copy). No freeing, no filtering:
    // the priority queue is the sole deletion driver, so iter() must never
    // take ownership. `t` is unused, kept for call-site compatibility.
    vector<T*> iter(){
        return items;
    }

};

template<typename T>
collection<T> concat(collection<T>* a, collection<T>* b){
    collection<T> c;
    c.size = a->size + b->size;
    c.items = move(a->items);
    c.items.insert(c.items.end(), make_move_iterator(b->items.begin()), make_move_iterator(b->items.end()));
    // Indices changed by the merge, so reindex pos for every element to
    // keep del()'s swap-remove valid.
    for(int i = 0; i < (int)c.items.size(); i++)
        c.items[i]->pos = i;
    return c;
}

// =========================================================================
// Distance metric
// =========================================================================
//
// Every algorithm's own dist(item&, item&) delegates to this single
// dist(vector,vector), so switching the metric here switches it for the
// whole toolchain without touching any algorithm source.
//
// The active metric is chosen ONCE from the environment variable
// KCENTER_METRIC, read on the first call to dist():
//
//     (unset) / "euclidean"                      -> Euclidean (default)
//     "spherical" / "haversine" / "great_circle" -> great-circle (km)
//
// arena.py sets this variable on the algorithm subprocess from the sweep
// config's options.metric, so a sweep can request spherical distances
// without recompiling.

enum class Metric { Euclidean, Spherical };

// Standard L2 distance over all coordinates.
inline double euclidean_dist(const vector<double> &a, const vector<double> &b){
    int d = a.size();
    double norm = 0;
    for(int i = 0; i < d; i++){
        norm += (a[i]-b[i])*(a[i]-b[i]);
    }
    return sqrt(norm);
}

// Great-circle (haversine) distance in KILOMETRES.
//
// Each point is expected to be [latitude, longitude] in DEGREES. (This is
// the column order of the SNAP loc-Gowalla check-ins file: user, time,
// latitude, longitude, location-id. If your parser emits longitude first,
// either swap the two columns there or swap a[0]/a[1] below.)
//
// Only the first two coordinates are used; spherical distance is only
// meaningful for points on a sphere, so run spherical sweeps with d == 2.
//
// The haversine form is used rather than the spherical law of cosines
// because it stays numerically accurate for points that are close
// together. The argument to sqrt is clamped to [0, 1] to absorb
// floating-point overshoot near antipodal/identical points.
inline double spherical_dist(const vector<double> &a, const vector<double> &b){
    //const double R  = 6371.0;                       // mean Earth radius, km
    const double PI = 3.14159265358979323846;
    const double deg2rad = PI / 180.0;

    double lat1 = a[0] * deg2rad, lon1 = a[1] * deg2rad;
    double lat2 = b[0] * deg2rad, lon2 = b[1] * deg2rad;

    double dlat = lat2 - lat1;
    double dlon = lon2 - lon1;

    double s_lat = sin(dlat / 2.0);
    double s_lon = sin(dlon / 2.0);
    double h = s_lat * s_lat + cos(lat1) * cos(lat2) * s_lon * s_lon;

    if(h < 0.0) h = 0.0;
    if(h > 1.0) h = 1.0;

    return 2.0 * asin(sqrt(h));
}

// Resolve the metric from KCENTER_METRIC. Unknown / unset values fall back
// to Euclidean so existing synthetic sweeps are byte-for-byte unaffected.
inline Metric resolve_metric_from_env(){
    const char* raw = getenv("KCENTER_METRIC");
    if(!raw) return Metric::Euclidean;

    string s(raw);
    for(char& c : s) c = (char)tolower((unsigned char)c);

    if(s == "spherical" || s == "haversine" ||
       s == "great_circle" || s == "greatcircle"){
        return Metric::Spherical;
    }
    return Metric::Euclidean;   // "" , "euclidean", or anything unrecognised
}

// The active metric is resolved EXACTLY ONCE, during dynamic initialisation
// before main() runs, so getenv()/string work never touches the hot path.
// `const` at namespace scope has internal linkage, so each algorithm (a
// single translation unit) gets its own copy with no ODR concerns.
const Metric g_metric = resolve_metric_from_env();

// Hot path: a single, perfectly-predicted branch followed by a fully
// inlinable metric body. There is no thread-safe-static guard here -- that
// guard (an atomic load + branch on every call) is what made the previous
// version pay for selection on every distance, especially badly at -O3.
inline double dist(const vector<double> &a, const vector<double> &b){
    if(g_metric == Metric::Spherical)
        return spherical_dist(a, b);
    return euclidean_dist(a, b);
}

enum OpType {
    Insert,
    Delete,
    Query
};

struct operation{
    int t, tdel;
    int id;
    OpType f;

    operation(int time, int p_id, OpType f, int tdel) : t(time), tdel(tdel), id(p_id), f(f){};
    operation() : t(0), tdel(-1), id(0), f(OpType::Insert){};

    bool operator< (const operation& a)const& {
        return t < a.t;
    }
};

// =========================================================================
// Streaming input
// =========================================================================
//
// Algorithms used to call input() once and receive a (points_vector,
// operations_vector) pair holding the whole dataset; for n in the millions
// this dominates memory. The streaming variant below reads exactly one
// header and one operation at a time from stdin, so the algorithm never
// holds more than the current operation's coordinates in addition to its
// own data structures. The format on the wire is unchanged.

// Reads the "n d" header line.
inline void read_header(int& n, int& d){
    cin >> n >> d;
    string rest;
    getline(cin, rest);
}

// Reads the next operation from stdin. For Insert ops, fills `coords` with
// the point's coordinates (cleared and re-filled on every call); for other
// ops `coords` is left untouched. Returns false at end of stream.
//
// Maintains an internal Insert counter equivalent to the `t` variable of
// input(): only Insert operations advance it, so Delete and Query share
// the t of their surrounding context, just like before.
inline bool read_op(operation& op, vector<double>& coords){
    static int t = 0;

    string line;
    if(!getline(cin, line)) return false;
    if(line.empty()) return false;

    stringstream sin(line);
    char type;
    sin >> type;

    if(type == 'I'){
        int time, p_id;
        sin >> time >> p_id;
        coords.clear();
        char c;
        sin >> c;  // '['
        while(c != ']'){
            double coor;
            sin >> coor;
            coords.push_back(coor);
            sin >> c;  // ';' or ']'
        }
        int dtime = -1;
        sin >> dtime;
        op = operation(time, p_id, OpType::Insert, dtime);
        t += 1;
        return true;
    }else if(type == 'D'){
        int time, p_id;
        sin >> time >> p_id;
        op = operation(time, p_id, OpType::Delete, -1);
        return true;
    }else if(type == 'Q'){
        int time;
        sin >> time;
        op = operation(time, 0, OpType::Query, -1);
        return true;
    }
    return false;
}

// =========================================================================
// Legacy bulk input (kept for callers that still want it; not used by the
// streaming algorithms).
// =========================================================================
tuple<vector<vector<double>>, vector<operation>> input(){

    int n, d, t = 0;
    vector<vector<double>> pts;
    vector<operation> ops;
    string line;

    cin >> n >> d;
    (void)d;
    getline(cin, line);
    while(getline(cin, line)){
        stringstream sin(line);

        char type;
        sin >> type;
        if(type == 'I') {
            int time, p_id;
            sin >> time >> p_id;
            pts.push_back(vector<double>());
            char c;
            sin >> c;
            while(c != ']') {
                double coor;
                sin >> coor;
                pts.back().push_back(coor);
                sin >> c;
            }
            int dtime;
            sin >> dtime;
            ops.push_back(operation(time, p_id, OpType::Insert, dtime));
            t += 1;
        }else if(type == 'D') {
            int time, p_id;
            sin >> time >> p_id;
            ops.push_back(operation(time, p_id, OpType::Delete, -1));
        }else if(type == 'Q') {
            int time;
            sin >> time;
            ops.push_back(operation(time, 0, OpType::Query, -1));
        }
    }

    return tuple<vector<vector<double>>, vector<operation>>(pts, ops);
}

vector<double> generate_guesses(double eps = 0.1, double dmin = DMIN, double dmax = DMAX){
    vector<double> Gamma;

    Gamma.push_back(dmin);
    while(Gamma.back() < dmax)
        Gamma.push_back(Gamma.back()*(1.0+eps));

    return Gamma;
}

// Accumulates wall-clock time spent in update vs. query work and the
// number of each kind of operation, then reports peak RSS via getrusage.
// Results are emitted as a JSON object on stderr so that stdout stays
// reserved for the actual k-center solution.
struct Benchmarking {
    using clock = chrono::steady_clock;

    double update_ns = 0.0;      // total nanoseconds spent in updates
    double query_ns  = 0.0;      // total nanoseconds spent in queries
    double max_update_ns = 0.0;  // maximal nanoseconds spent in an update
    double max_query_ns = 0.0;   // maximal nanoseconds spent in a query
    long   n_updates = 0;        // number of update ops (insertions + deletions)
    long   n_queries = 0;        // number of query ops
    int    n_saved_points = 0;   // current number of points stored by the algorithm
    int    max_saved_points = 0; // maximal number of points stored by the algorithm
    clock::time_point mark;

    void start() { mark = clock::now(); }

    void stop_update() {
        double elapsed = chrono::duration<double, nano>(clock::now() - mark).count();
        update_ns += elapsed;
        max_update_ns = max(max_update_ns, elapsed);
        n_updates++;
    }

    void stop_query() {
        double elapsed = chrono::duration<double, nano>(clock::now() - mark).count();
        query_ns += elapsed;
        max_query_ns = max(max_query_ns, elapsed);
        n_queries++;
    }

    // Peak resident set size in kilobytes (ru_maxrss is in KB on Linux).
    long peak_rss_kb() const {
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        return ru.ru_maxrss;
    }

    void report(const string& algo_name) const {
        double avg_update = n_updates ? update_ns / n_updates : 0.0;
        double avg_query  = n_queries ? query_ns  / n_queries : 0.0;
        cerr << "{"
             << "\"algorithm\":\"" << algo_name << "\","
             << "\"n_updates\":" << n_updates << ","
             << "\"n_queries\":" << n_queries << ","
             << "\"total_update_ns\":" << (long long)update_ns << ","
             << "\"total_query_ns\":" << (long long)query_ns << ","
             << "\"avg_update_ns\":" << avg_update << ","
             << "\"avg_query_ns\":" << avg_query << ","
             << "\"max_update_ns\":" << max_update_ns << ","
             << "\"max_query_ns\":" << max_query_ns << ","
             << "\"peak_rss_kb\":" << peak_rss_kb() << ","
             << "\"max_saved_points\":" << max_saved_points
             << "}" << endl;
    }
};