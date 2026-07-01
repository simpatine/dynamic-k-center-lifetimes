#include "shared_functions.h"
#include<random>
#include<unordered_map>
using namespace std;

mt19937 rng(42);

struct item{
    int id;
    linked_list<item>* cluster;
    bool is_center, is_persistent;
    vector<double> coords;
};

double dist(item &a, item &b){
    return dist(a.coords, b.coords);
}

struct guess{
    int k;
    double gamma;

    // C is the list of clusters D_i from the paper, held as a linked list
    // so clusters can be spliced out without index shuffling. centers[i]
    // is the center c_i of the i-th cluster of C, stored as a node pointer
    // so its coordinates are reachable directly. Points that fit nowhere
    // sit in the unclustered list U.
    linked_list<linked_list<item>*> C;
    linked_list<item> U;

    // Maps a point id to its node, so Delete can find a point in O(1).
    unordered_map<int, linked_node<item>*> node_by_id;

    vector<linked_node<item>*> centers;
    // Per-cluster counts of persistent / vanishing points (see paper).
    // A center is vanishing; a point placed into a cluster by
    // grow_cluster_from is vanishing; every other point is persistent.
    vector<int> n_persistent, n_vanishing;

    guess(int k, double gamma): k(k), gamma(gamma){
        centers.assign(k, NULL);
        n_persistent.assign(k, 0);
        n_vanishing.assign(k, 0);
    }

    // Forms a new cluster at the end of C out of the given points: a
    // randomly chosen point becomes the center, points within 2*gamma join
    // the cluster, the rest go back to U. Every point that joins the new
    // cluster (center included) is counted as vanishing.
    void grow_cluster_from(vector<linked_node<item>*>& nodes){
        int center_idx = rng()%nodes.size();

        C.append(new linked_node<linked_list<item>*>(new linked_list<item>));
        centers[C.size-1] = nodes[center_idx];
        nodes[center_idx]->value.is_center = 1;

        for(int i = 0; i < (int)nodes.size(); i++){
            nodes[i]->value.is_persistent = 0;
            if(i != center_idx)nodes[i]->value.is_center = 0;
            if(dist(nodes[i]->value, centers[C.size-1]->value) <= 2*gamma){
                C.end->value->append(nodes[i]);
                nodes[i]->value.cluster = C.end->value;
                n_vanishing[C.size-1]++;
            }else{
                U.append(nodes[i]);
                nodes[i]->value.cluster = &U;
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

    linked_node<item>* Insert(int id, vector<double> coords) {
        auto node = new linked_node<item>({id,NULL,0,0,coords});
        node_by_id[id] = node;

        auto it = C.start;
        for (int i = 0; i < C.size; i++, it = it->next){
            if(dist(node->value, centers[i]->value) <= 2*gamma) {
                it->value->append(node);
                node->value.cluster = it->value;
                node->value.is_persistent = 1;
                n_persistent[i]++;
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

    void Delete(int id) {
        linked_node<item>* node = node_by_id[id];
        node_by_id.erase(id);

        auto cluster = node->value.cluster;
        if(cluster == &U){
            U.del(node);
            delete node;
            Reclustering();
            return;
        }

        bool is_center = node->value.is_center;
        bool is_persistent = node->value.is_persistent;
        
        auto cluster_node = C.start;
        int cluster_idx = 0;
        while(cluster_node && cluster_node->value != cluster){
            cluster_node = cluster_node->next;
            cluster_idx++;
        }
        
        cluster->del(node);

        if(!is_center && is_persistent && cluster_idx < C.size){
            n_persistent[cluster_idx]--;
        }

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
                        member->value.is_persistent = 1;
                        n_persistent[i]++;
                        break;
                    }
                    it = it->next;
                    i++;
                }
                if(i == C.size){
                    if(C.size == k){
                        member->value.cluster = &U;
                        member->value.is_persistent = 0;
                        U.append(member);
                    }else{
                        centers[C.size] = member;
                        n_vanishing[C.size] = 1;
                        member->value.is_center = 1;
                        member->value.is_persistent = 0;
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

            // If U is non-empty, build a new cluster around a random point.
            if(C.size < k && U.size){
                auto nodes = U.iter();
                U = linked_list<item>();
                grow_cluster_from(nodes);
            }
        }

        delete node;
        Reclustering();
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

// Prints the centers of the lowest-gamma feasible guess (U empty).
// Pads with the last center so exactly k ids are printed.
void print_solution(vector<guess>& guesses, int k){
    for(auto &guess : guesses){
        if(guess.feasible()){
            for(int i = 0; i < guess.C.size; i++)
                cout << guess.centers[i]->value.id << " ";
            for(int i = guess.C.size; i < k && guess.C.size > 0; i++)
                cout << guess.centers[guess.C.size-1]->value.id << " ";
            cout << "\n";
            return;
        }
    }
}

int main(int argc, char *argv[]){

    if(argc != 3){
        cout << "Usage: ./Ours2epsRandom K eps\n";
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
            for(auto &guess: guesses){
                guess.Insert(op.id, coords);
            }
            bench.stop_update();
        }else if(op.f == Delete){
            bench.n_saved_points -= guesses.size();
            bench.start();
            for(auto &guess: guesses){
                guess.Delete(op.id);
            }
            bench.stop_update();
        }else{
            bench.start();
            print_solution(guesses, k);
            bench.stop_query();
        }
        bench.max_saved_points = max(bench.max_saved_points, bench.n_saved_points);
    }

    bench.report("ours2epsrandom");

}