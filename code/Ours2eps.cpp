#include "shared_functions.h"
#include<queue>
using namespace std;

struct item{
    int id;
    linked_list<item>* cluster;
    bool is_center;
    int tdel;
    vector<double> coords;
};

double dist(item &a, item &b){
    return dist(a.coords, b.coords);
}

struct guess{
    int k;
    double gamma;

    // C[i] is cluster D_i in the paper; centers[i] is its center c_i,
    // stored as a node pointer so its coordinates are reachable directly.
    // l counts the currently-used clusters. Points that fit nowhere
    // sit in the unclustered list U.
    linked_list<linked_list<item>*> C;
    linked_list<item> U;

    vector<linked_node<item>*> centers;
    // Per-cluster counts of persistent / vanishing points (see paper).
    vector<int> n_persistent, n_vanishing;

    guess(int k, double gamma): k(k), gamma(gamma){
        centers.assign(k, NULL);
        n_persistent.assign(k, 0);
        n_vanishing.assign(k, 0);
    }

    // Bumps the persistent/vanishing counter of cluster i for a member
    // node, comparing its deletion time against the cluster's center.
    void register_membership(int cluster_id, linked_node<item>* node){
        if(node->value.tdel > centers[cluster_id]->value.tdel)
            n_persistent[cluster_id]++;
        else
            n_vanishing[cluster_id]++;
    }

    // Forms a new cluster at index l out of the given points: the point
    // with the latest deletion time becomes the center, points within
    // 2*gamma join the cluster, the rest go back to U. Advances l.
    void grow_cluster_from(vector<linked_node<item>*>& nodes){
        int center_idx = 0;
        for(int i = 1; i < (int)nodes.size(); i++){
            if(nodes[i]->value.tdel > nodes[center_idx]->value.tdel)
                center_idx = i;
        }

        C.append(new linked_node<linked_list<item>*>(new linked_list<item>));
        centers[C.size-1] = nodes[center_idx];
        nodes[center_idx]->value.is_center = 1;

        for(int i = 0; i < (int)nodes.size(); i++){
            if(i != center_idx)nodes[i]->value.is_center = 0;
            if(dist(nodes[i]->value, centers[C.size-1]->value) <= 2*gamma){
                C.end->value->append(nodes[i]);
                nodes[i]->value.cluster = C.end->value;
                register_membership(C.size-1, nodes[i]);
            }else{
                nodes[i]->value.cluster = &U;
                U.append(nodes[i]);
            }
        }

    }

    void Reclustering(){
        int n_vanishing_below = U.size;
        int n_persistent_below = 0;
        int recluster_from = k;

        for(int i = C.size-1; i >= 0; i--){
            n_vanishing_below += n_vanishing[i];
            n_persistent_below += n_persistent[i];
            if(n_persistent_below > n_vanishing_below)
                recluster_from = i;
        }

        if(recluster_from == k){
            return;
        }

        for(int i = C.size-1; i >= recluster_from; i--){
            U = concat(&U, C.end->value);
            auto stale = C.end;
            C.del(stale);
            delete stale->value;   // free the inner linked_list<item>
            delete stale;          // free the outer wrapper node
            n_persistent[i] = n_vanishing[i] = 0;
            centers[i] = NULL;
        }

        while(C.size < k && U.size){
            auto nodes = U.iter();
            U = linked_list<item>();
            grow_cluster_from(nodes);
        }
    }

    linked_node<item>* Insert(int id, vector<double> coords, int tdel) {
        auto node = new linked_node<item>({id,NULL,0,tdel,coords});

        auto it = C.start;
        for (int i = 0; i < C.size; i++, it = it->next){
            if(dist(node->value, centers[i]->value) <= 2*gamma) {
                it->value->append(node);
                node->value.cluster = it->value;
                register_membership(i, node);
                Reclustering();
                return node;
            }
        }

        if(C.size < k){
            node->value.is_center = 1;
            centers[C.size] = node;
            n_vanishing[C.size] = 1;
            C.append(new linked_node<linked_list<item>*>(new linked_list<item>));
            C.end->value->append(node);
            node->value.cluster = C.end->value;
        }else{
            U.append(node);
            node->value.cluster = &U;
        }

        Reclustering();
        return node;
    }

    void Delete(linked_node<item>* node) {
        auto cluster = node->value.cluster;
        if(cluster == &U){
            U.del(node);
            delete node;
            Reclustering();
            return;
        }
        
        bool is_center = node->value.is_center;
        cluster->del(node);

        if(is_center){
            auto cluster_node = C.start;
            int pos = 0;
            while(cluster_node->value != cluster){
                cluster_node = cluster_node->next;
                pos++;
            }

            // The deleted point was a center: try to re-assign its
            // remaining points to clusters of higher index.
            auto nodes = cluster->iter();
            for(auto& member : nodes){
                auto it = cluster_node->next;
                int i = pos + 1;
                while(i < C.size){
                    if(dist(member->value, centers[i]->value) <= 2*gamma){
                        member->value.cluster = it->value;
                        it->value->append(member);
                        register_membership(i, member);
                        break;
                    }
                    it = it->next;
                    i++;
                }
                if(i == C.size){
                    if(C.size == k){
                        member->value.cluster = &U;
                        U.append(member);
                    }else{
                        centers[C.size] = member;
                        n_vanishing[C.size] = 1;
                        member->value.is_center = 1;
                        C.append(new linked_node<linked_list<item>*>(new linked_list<item>));
                        C.end->value->append(member);
                        member->value.cluster = C.end->value;
                    }
                }
            }

            // Shift higher-index clusters down to keep indices contiguous.
            C.del(cluster_node);
            delete cluster_node->value;  // free the inner linked_list<item>
            delete cluster_node;         // free the outer wrapper node
            for(int i = pos; i < C.size; i++){
                centers[i] = centers[i+1];
                n_vanishing[i] = n_vanishing[i+1];
                n_persistent[i] = n_persistent[i+1];
            }

            centers[C.size] = NULL;
            n_vanishing[C.size] = n_persistent[C.size] = 0;

            // If U is non-empty, promote its latest-deletion point to a
            // new center and build a cluster around it.
            if(U.size){
                auto nodes = U.iter();
                U = linked_list<item>();
                grow_cluster_from(nodes);
            }
        }

        delete node;
    }

    bool feasible(){
        return U.size == 0;
    }
};

struct point{
    int id;
    vector<double> coords;
    int tdel;
};

priority_queue<pair<int, vector<linked_node<item>*>>, vector<pair<int, vector<linked_node<item>*>>>, greater<pair<int, vector<linked_node<item>*>>>> Q;

void Update(point pt, int t, vector<guess>& guesses){
    while(!Q.empty() && Q.top().first < t){
        for(int i = 0; i < (int) guesses.size(); i++){
            guesses[i].Delete(Q.top().second[i]);
        }
        Q.pop();
    }
    if(pt.coords.size()){
        pair<int, vector<linked_node<item>*>> pq_point;
        pq_point.first = pt.tdel;
        for(auto& guess: guesses){
            pq_point.second.push_back(guess.Insert(pt.id, pt.coords, pt.tdel));
        }
        Q.push(pq_point);
    }
}

// Prints the centers of the lowest-gamma feasible guess (U empty).
// Pads with the last center so exactly k ids are printed.
void print_solution(vector<guess>& guesses, int k){
    for(auto &guess : guesses){
        if(guess.feasible()){
            for(int i = 0; i < guess.C.size; i++)
                cout << guess.centers[i]->value.id << " ";
            for(int i = guess.C.size; i < k; i++)
                cout << guess.centers[guess.C.size-1]->value.id << " ";
            cout << "\n";
            return;
        }
    }
}

int main(int argc, char *argv[]){

    if(argc != 3){
        cout << "Usage: ./ours2eps K eps\n";
        return 0;
    }

    int k = atoi(argv[1]);
    double eps = atof(argv[2]);

    vector<double> Gamma = generate_guesses(eps);
    vector<guess> guesses;
    for(auto gamma: Gamma){
        guesses.push_back(guess(k,gamma));
    }

    // Streaming input: only the current operation lives in memory.
    int n, d;
    read_header(n, d);
    (void)n; (void)d;

    Benchmarking bench;
    operation op;
    vector<double> coords;
    while(read_op(op, coords)){
        if(op.f == Insert){
            bench.n_saved_points += guesses.size();
            bench.start();
            Update({op.id, coords, op.tdel}, op.t, guesses);
            bench.stop_update();
        }else if(op.f == Query){
            bench.start();
            Update({-1, vector<double>(), -1}, op.t, guesses);
            print_solution(guesses, k);
            bench.stop_query();
        }else {
            bench.n_saved_points -= guesses.size();
            bench.start();
            bench.stop_update();
        }
        bench.max_saved_points = max(bench.max_saved_points, bench.n_saved_points);
        // Delete operations are intentionally ignored: this algorithm
        // schedules deletions internally via the priority queue, using
        // the announced tdel of each Insert.
    }

    bench.report("ours2eps");

}