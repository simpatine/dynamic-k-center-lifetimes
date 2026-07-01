#include "shared_functions.h"
using namespace std;

#define tdel_rep(a) (a->value.rep->value.tdel)

struct item{
    int id;
    int tdel;
    vector<double> coords;
};

double dist(item &a, item &b){
    return dist(a.coords, b.coords);
}

double dist(item &a, vector<item> &B){
    if(B.empty()) return numeric_limits<double>::infinity(); 
    double d_min = dist(a, B[0]);
    for(unsigned i = 1; i < B.size(); i++){
        d_min = min(d_min, dist(a, B[i]));
    }
    return d_min;
}

struct attractor{
    int id;
    int tdel;
    vector<double> coords;
    linked_node<item>* rep;
};

double dist(attractor &a, item &b){
    return dist(a.coords, b.coords);
}

struct guess {
    int k;
    double gamma;
    int n_saved_points;

    linked_list<attractor> A;
    linked_list<item> R;

    guess(int k, double gamma): k(k), gamma(gamma), n_saved_points(0){}

    void remove_expired_reps(int t){
        for(auto node: R.iter()){
            if(node->value.tdel <= t){
                n_saved_points -= 1;
                R.del(node);
                delete node;
            }
        }
    }
    
    void remove_expired_attractors(int t){
        for(auto node: A.iter()){
            if(node->value.tdel <= t){
                n_saved_points -= 1;
                node->value.rep = NULL;
                A.del(node);
                delete node;
            }
        }
    }

    void Cleanup(){
        if(A.size == k+2){
            linked_node<attractor>* a=NULL;
            for(auto a_node: A.iter()){
                if (a == NULL || a_node->value.tdel < a->value.tdel){
                    a = a_node;
                }
            }
            n_saved_points -= 1;
            a->value.rep = NULL;
            A.del(a);
            delete a;
        }
        if(A.size == k+1){
            int t_min = A.start->value.tdel;
            for(auto a_node: A.iter()){
                if(t_min > a_node->value.tdel){
                    t_min = a_node->value.tdel;
                }
            }
            remove_expired_reps(t_min-1);
        }
    }

    void Insert(int id, vector<double> coords, int tdel, int t) {
        
        remove_expired_attractors(t);
        remove_expired_reps(t);

        linked_node<attractor>* a=NULL;
        for(auto a_node: A.iter()){
            if((a == NULL || tdel_rep(a_node) < tdel_rep(a)) && dist(coords, a_node->value.coords) <= 2*gamma){
                a = a_node;
            }
        }

        if(a == NULL){
            n_saved_points += 2;
            auto a_node = new linked_node<attractor>({id, tdel, coords, NULL});
            auto r_node = new linked_node<item>({id, tdel, coords});
            a_node->value.rep = r_node;
            A.append(a_node);
            R.append(r_node);
            Cleanup();
        }else if(tdel_rep(a) < tdel){
            R.del(a->value.rep);
            delete a->value.rep;
            auto r_node = new linked_node<item>({id, tdel, coords});
            a->value.rep = r_node;
            R.append(r_node);
        }
       
    }

    bool feasible(){
        return A.size <= k;
    }

    vector<item> generate_solution(){
        vector<item> C;
        for(auto r_node: R.iter()){
            if(C.empty() || dist(r_node->value, C) > 2*gamma){
                C.push_back(r_node->value);
            }
            if(C.size() > k)
                return C;
        }
        return C;
    }
};

// Prints the centers of the lowest-gamma feasible guess.
// Pads with the last center so exactly k ids are printed.
void print_solution(vector<guess>& guesses, int k, int t){
    for(auto &guess: guesses){
        guess.remove_expired_attractors(t);
        guess.remove_expired_reps(t);
    }
    for(auto &guess: guesses){
        if(guess.feasible()){
            auto C = guess.generate_solution();
            if(C.size() > k)continue;

            for(unsigned i = C.size(); i < k; i++)
                cout << C[0].id << " ";
            for(unsigned i = 0; i < C.size(); i++)
                cout << C[i].id << " ";
            cout << "\n";
            return;
        }
    }
}

int main(int argc, char *argv[]){

    if(argc != 3){
        cout << "Usage: ./ours6eps K eps\n";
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
            bench.start();
            for(auto &guess: guesses){
                guess.Insert(op.id, coords, op.tdel, op.t);
            }
            bench.stop_update();
        }else if(op.f == Query){
            bench.start();
            print_solution(guesses, k, op.t);
            bench.stop_query();
        }
        int tot_saved_points = 0;
        for(auto &guess: guesses){
            tot_saved_points += guess.n_saved_points;
        }
        bench.max_saved_points = max(bench.max_saved_points, tot_saved_points);
    }

    bench.report("ours6eps");
}