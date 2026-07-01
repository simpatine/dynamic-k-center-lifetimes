#include "shared_functions.h"
#include<unordered_map>
using namespace std;

int k;
unordered_map<int,vector<double>> points;

void InsertGonzales(int id, vector<double> coords){
    points[id] = coords;
}

void DeleteGonzales(int id){
    points.erase(id);
}

void print_solution(){
    vector<int> centers, all;
    for(auto& pt: points){
        all.push_back(pt.first);
    }
    while(all.size() && centers.size() < k){
        int pos = 0;
        double max_dis = 0;
        for(int i=0; i < (int)all.size(); i++){
            double min_dis = DMAX;
            for(int j: centers){
                min_dis = min(min_dis, dist(points[all[i]], points[j]));
            }
            if(min_dis > max_dis){
                max_dis = min_dis;
                pos = i;
            }
        }
        centers.push_back(all[pos]);
        all.erase(all.begin() + pos);
    }

    while(centers.size() < k){
        centers.push_back(centers.back());
    }

    for(auto c: centers){
        cout << c << " ";
    }
    cout << "\n";
}

int main(int argc, char *argv[]){
    /*
    if(argc != 2){
        cout << "Usage: ./Gonzales K\n";
        return 0;
    }*/

    k = atoi(argv[1]);

    // Streaming input: only the current operation lives in memory.
    int n, d;
    read_header(n, d);
    (void)n; (void)d;

    Benchmarking bench;
    operation op;
    vector<double> coords;
    while(read_op(op, coords)){
        if(op.f == OpType::Insert){
            bench.start();
            InsertGonzales(op.id, coords);
            bench.stop_update();    
        }else if(op.f == OpType::Delete){
            bench.start();
            DeleteGonzales(op.id);
            bench.stop_update();            
        }else{
            bench.start();
            print_solution();
            bench.stop_query();
        }
    }

    bench.report("gonzales");
}